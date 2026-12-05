"""
CSC3034 Computational Intelligence - Assignment 2
Component: End-to-End Steering Angle Prediction on KITTI Vision Benchmark
Models: Zero/Mean Baseline, Feedforward MLP Baseline, and NVIDIA DAVE-2 Style CNN
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

# Allow seamless execution under NVIDIA Isaac Sim's python.bat / python.sh on Windows/Linux
_ISAAC_ROOT = Path(os.environ.get("ISAAC_SIM_PATH", r"D:\isaac-sim"))
_ISAAC_ML_BUNDLE = _ISAAC_ROOT / "extsDeprecated" / "omni.isaac.ml_archive" / "pip_prebundle"
try:
    _IN_ISAAC_PYTHON = Path(sys.executable).resolve().is_relative_to(_ISAAC_ROOT.resolve())
except Exception:
    _IN_ISAAC_PYTHON = False
if _IN_ISAAC_PYTHON and _ISAAC_ML_BUNDLE.exists() and str(_ISAAC_ML_BUNDLE) not in sys.path:
    sys.path.insert(0, str(_ISAAC_ML_BUNDLE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# ==========================================
# 1. Configuration & Reproducibility
# ==========================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

IMG_HEIGHT = 66
IMG_WIDTH = 200
MLP_HEIGHT = 33
MLP_WIDTH = 100
BATCH_SIZE = 32
CNN_LR = 3e-4
MLP_LR = 3e-4
MAX_EPOCHS = 60
PATIENCE = 10
WHEELBASE_M = 2.70  # VW Passat station wagon benchmark vehicle in KITTI


def parse_kitti_oxts(oxts_file_path: str) -> tuple[float, float, float]:
    """
    Extracts forward velocity vf (col 8) and yaw angular rate wz (col 19)
    from KITTI OXTS telemetry and computes approximate steering angle:
        theta = arctan(wheelbase * wz / vf)
    """
    with open(oxts_file_path, "r", encoding="utf-8") as f:
        vals = f.readline().strip().split()
    vf = float(vals[8])
    wz = float(vals[19])
    if abs(vf) > 0.5:
        steering = math.atan((WHEELBASE_M * wz) / vf)
    else:
        steering = 0.0
    steering = float(np.clip(steering, -1.0, 1.0))
    return steering, vf, wz


def load_kitti_records(kitti_dir: str = "kitti_data") -> list[dict]:
    """Loads paired KITTI RGB camera frames (image_02) and OXTS telemetry."""
    records = []
    drive_dirs = sorted(glob.glob(os.path.join(kitti_dir, "*", "*_sync")))
    for drive_dir in drive_dirs:
        drive_name = os.path.basename(drive_dir)
        img_dir = os.path.join(drive_dir, "image_02", "data")
        oxts_dir = os.path.join(drive_dir, "oxts", "data")
        img_files = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        oxts_files = sorted(glob.glob(os.path.join(oxts_dir, "*.txt")))
        if not img_files or len(img_files) != len(oxts_files):
            continue
        for img_p, oxts_p in zip(img_files, oxts_files):
            angle, vf, wz = parse_kitti_oxts(oxts_p)
            records.append({
                "drive": drive_name,
                "image_path": img_p,
                "steering_angle": angle,
                "vf": vf,
                "wz": wz,
            })
    if not records:
        raise FileNotFoundError(
            f"No KITTI sequences found in '{kitti_dir}'. Run 'python download_kitti.py' first."
        )
    return records


def stratified_split(records: list[dict], train_ratio=0.70, val_ratio=0.15):
    """Splits records 70/15/15 stratified across steering-angle quantile bins."""
    angles = np.array([r["steering_angle"] for r in records])
    bins = np.quantile(angles, np.linspace(0.0, 1.0, 6))
    bins = np.unique(bins)
    bucket_ids = np.digitize(angles, bins[1:-1]) if len(bins) > 2 else np.zeros(len(angles), dtype=int)

    rng = np.random.default_rng(SEED)
    train_idx, val_idx, test_idx = [], [], []
    for b in np.unique(bucket_ids):
        idxs = np.where(bucket_ids == b)[0]
        rng.shuffle(idxs)
        n_total = len(idxs)
        n_train = max(1, int(round(n_total * train_ratio)))
        n_val = max(1, int(round(n_total * val_ratio))) if n_total >= 3 else 0
        if n_total >= 2 and n_train + n_val >= n_total:
            n_val = max(0, n_total - n_train - 1)
        train_idx.extend(idxs[:n_train].tolist())
        val_idx.extend(idxs[n_train : n_train + n_val].tolist())
        test_idx.extend(idxs[n_train + n_val :].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    # Keep test records sorted chronologically by (drive, image_path) for clean trajectory plotting
    test_idx.sort(key=lambda i: (records[i]["drive"], records[i]["image_path"]))
    return (
        [records[i] for i in train_idx],
        [records[i] for i in val_idx],
        [records[i] for i in test_idx],
    )


def temporal_block_split(records: list[dict], train_ratio=0.70, val_ratio=0.15):
    """Splits each KITTI drive into contiguous chronological train/val/test blocks to prevent temporal leakage."""
    by_drive: dict[str, list[dict]] = {}
    for r in records:
        by_drive.setdefault(r["drive"], []).append(r)

    train_recs, val_recs, test_recs = [], [], []
    for drive in sorted(by_drive):
        drive_recs = sorted(by_drive[drive], key=lambda r: r["image_path"])
        n = len(drive_recs)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
        if n >= 2 and n_train + n_val >= n:
            n_val = max(0, n - n_train - 1)
        train_recs.extend(drive_recs[:n_train])
        val_recs.extend(drive_recs[n_train : n_train + n_val])
        test_recs.extend(drive_recs[n_train + n_val :])
    return train_recs, val_recs, test_recs


def crop_and_resize_roi(img: Image.Image, width: int, height: int) -> Image.Image:
    """Crops upper sky (35%) and lower hood (10%), then resizes to target dims."""
    w, h = img.size
    cropped = img.crop((0, int(h * 0.35), w, int(h * 0.90)))
    return cropped.resize((width, height), Image.Resampling.BILINEAR)


class KittiRoadDataset(Dataset):
    """PyTorch Dataset for KITTI road ROI steering regression with RAM pre-caching."""

    def __init__(
        self,
        records: list[dict],
        height: int = IMG_HEIGHT,
        width: int = IMG_WIDTH,
        augment: bool = False,
    ):
        self.samples = []
        for rec in records:
            with Image.open(rec["image_path"]) as img:
                roi = crop_and_resize_roi(img.convert("RGB"), width, height)
            self.samples.append((np.asarray(roi, dtype=np.uint8), float(rec["steering_angle"])))
        self.augment = augment
        self.rng = np.random.default_rng(SEED)

    def __len__(self) -> int:
        # Horizontal-flip doubling during training balances left and right turns
        return len(self.samples) * 2 if self.augment else len(self.samples)

    def __getitem__(self, idx: int):
        flip = False
        if self.augment:
            flip = idx >= len(self.samples)
            img_u8, angle = self.samples[idx % len(self.samples)]
        else:
            img_u8, angle = self.samples[idx]

        # Mirror image horizontally and negate steering angle to balance left/right turn distribution
        if flip:
            img_u8 = np.ascontiguousarray(img_u8[:, ::-1, :])
            angle = -angle

        # Normalize RGB pixels from [0, 255] to [-1.0, +1.0] for zero-centered CNN inputs
        arr = (img_u8.astype(np.float32) / 127.5) - 1.0
        if self.augment:
            # Mild photometric jitter simulates shadow/glare shifts across Karlsruhe urban drives
            brightness = float(self.rng.uniform(0.88, 1.12))
            arr = np.clip((arr + 1.0) * brightness - 1.0, -1.0, 1.0)

        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        target = torch.tensor([angle], dtype=torch.float32)
        return tensor, target


# ==========================================
# 2. Model Architectures (CNN & MLP Baseline)
# ==========================================
class NvidiaEndToEndCNN(nn.Module):
    """NVIDIA DAVE-2-inspired 9-layer Feedforward Convolutional Neural Network."""

    def __init__(self):
        super().__init__()
        # 5-layer convolutional feature extractor: (3, 66, 200) -> (64, 1, 18) = 1,152 features
        self.conv_layers = nn.Sequential(
            # Strided 5x5 convolutions replace max-pooling to preserve sub-pixel lane edge geometry
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.BatchNorm2d(24),
            nn.ELU(),

            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.BatchNorm2d(36),
            nn.ELU(),

            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.BatchNorm2d(48),
            nn.ELU(),

            # 3x3 refinement layers with spatial dropout to resist overfitting to roadside clutter
            nn.Conv2d(48, 64, kernel_size=3, stride=1),
            nn.BatchNorm2d(64),
            nn.Dropout2d(0.1),
            nn.ELU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.BatchNorm2d(64),
            nn.Dropout2d(0.1),
            nn.ELU(),
        )
        # 4-layer regression head mapping 1,152 spatial features to a scalar steering angle (rad)
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 1 * 18, 100),
            nn.ELU(),
            nn.Dropout(0.15),
            nn.Linear(100, 50),
            nn.ELU(),
            nn.Linear(50, 10),
            nn.ELU(),
            nn.Linear(10, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = x.reshape(x.size(0), -1)
        return self.fc_layers(x)


class BaselineMLP(nn.Module):
    """2-hidden-layer Feedforward MLP benchmark operating on flattened 33x100 RGB pixels."""

    def __init__(self, in_features: int = 3 * MLP_HEIGHT * MLP_WIDTH):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ==========================================
# 3. Training & Evaluation Utilities
# ==========================================
def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    diff = y_true - y_pred
    mse = float(np.mean(diff ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(diff)))
    max_err = float(np.max(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"mse": mse, "rmse": rmse, "mae": mae, "max_error": max_err, "r2": r2}


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    lr: float,
    ckpt_path: str,
    name: str,
) -> dict[str, list[float]]:
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    history = {"train_mse": [], "val_mse": [], "train_mae": [], "val_mae": []}
    best_val = float("inf")
    wait = 0

    print(f"\n[TRAIN] Starting {name} on {device}...")
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tr_sq, tr_abs, tr_n = 0.0, 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            bs = x.size(0)
            tr_sq += loss.item() * bs
            tr_abs += torch.sum(torch.abs(pred - y)).item()
            tr_n += bs

        model.eval()
        va_sq, va_abs, va_n = 0.0, 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss = criterion(pred, y)
                bs = x.size(0)
                va_sq += loss.item() * bs
                va_abs += torch.sum(torch.abs(pred - y)).item()
                va_n += bs

        tr_mse, tr_mae = tr_sq / tr_n, tr_abs / tr_n
        va_mse, va_mae = va_sq / va_n, va_abs / va_n
        history["train_mse"].append(tr_mse)
        history["val_mse"].append(va_mse)
        history["train_mae"].append(tr_mae)
        history["val_mae"].append(va_mae)

        scheduler.step(va_mse)

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"  Epoch [{epoch:02d}/{MAX_EPOCHS:02d}] "
                f"Train MSE={tr_mse:.5f} MAE={tr_mae:.5f} | "
                f"Val MSE={va_mse:.5f} MAE={va_mae:.5f}"
            )

        if va_mse < best_val - 1e-8:
            best_val = va_mse
            wait = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  [EARLY STOP] {name} stopped at epoch {epoch} (best Val MSE={best_val:.5f})")
                break

    return history


def evaluate_model(model: nn.Module, test_loader: DataLoader, device: torch.device):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        # Warm up CUDA kernels before timing
        if device.type == "cuda":
            for x, _ in test_loader:
                _ = model(x.to(device))
                torch.cuda.synchronize()
                break
        t0 = time.perf_counter()
        for x, y in test_loader:
            x = x.to(device)
            pred = model(x)
            y_pred.extend(pred.cpu().numpy().flatten().tolist())
            y_true.extend(y.numpy().flatten().tolist())
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    metrics = compute_regression_metrics(y_true_arr, y_pred_arr)
    metrics["latency_ms_per_frame"] = elapsed_ms / max(1, len(y_true_arr))
    return y_true_arr, y_pred_arr, metrics


def _load_state_dict_safe(ckpt_path: str, device: torch.device):
    try:
        return torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(ckpt_path, map_location=device)


# ==========================================
# 4. Visualization Suite
# ==========================================
def plot_dataset_eda(records: list[dict], out_dir: Path):
    angles = np.array([r["steering_angle"] for r in records])
    vfs = np.array([r["vf"] for r in records])
    wzs = np.array([r["wz"] for r in records])

    fig = plt.figure(figsize=(14, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0], hspace=0.35, wspace=0.25)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(angles, bins=25, color="#1f77b4", edgecolor="white", alpha=0.88)
    ax1.axvline(np.mean(angles), color="#d62728", linestyle="--", label=f"Mean={np.mean(angles):+.3f} rad")
    ax1.set_title("KITTI Ground-Truth Steering Angle Distribution", fontweight="bold")
    ax1.set_xlabel("Steering Angle (rad)")
    ax1.set_ylabel("Frame Count")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2 = fig.add_subplot(gs[0, 1])
    sc = ax2.scatter(vfs, wzs, c=angles, cmap="coolwarm", s=22, alpha=0.8)
    fig.colorbar(sc, ax=ax2, label="Steering Angle (rad)")
    ax2.set_title("OXTS Vehicle Velocity vs. Yaw Rate", fontweight="bold")
    ax2.set_xlabel("Forward Velocity vf (m/s)")
    ax2.set_ylabel("Yaw Angular Rate wz (rad/s)")
    ax2.grid(alpha=0.3)

    # Show original vs cropped ROI for a sample frame
    sample = records[len(records) // 2]
    raw_img = Image.open(sample["image_path"]).convert("RGB")
    roi_img = crop_and_resize_roi(raw_img, IMG_WIDTH, IMG_HEIGHT)

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.imshow(raw_img)
    w, h = raw_img.size
    ax3.axhline(h * 0.35, color="#00ff88", linestyle="--", linewidth=1.8)
    ax3.axhline(h * 0.90, color="#00ff88", linestyle="--", linewidth=1.8)
    ax3.set_title(f"Original KITTI Frame ({w}x{h}) with ROI Crop Bounds", fontweight="bold")
    ax3.axis("off")

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.imshow(roi_img)
    ax4.set_title(
        f"Preprocessed CNN Input (200x66) | Steering={sample['steering_angle']:+.3f} rad",
        fontweight="bold",
    )
    ax4.axis("off")

    fig.savefig(out_dir / "dataset_eda.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(cnn_hist: dict, mlp_hist: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(cnn_hist["train_mse"], label="CNN Train MSE", color="#1f77b4", linewidth=2)
    axes[0].plot(cnn_hist["val_mse"], label="CNN Val MSE", color="#ff7f0e", linewidth=2)
    axes[0].plot(mlp_hist["val_mse"], label="MLP Val MSE (Benchmark)", color="#7f7f7f", linestyle="--")
    axes[0].set_title("Mean Squared Error (MSE) Convergence", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss (rad^2)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(cnn_hist["train_mae"], label="CNN Train MAE", color="#2ca02c", linewidth=2)
    axes[1].plot(cnn_hist["val_mae"], label="CNN Val MAE", color="#d62728", linewidth=2)
    axes[1].plot(mlp_hist["val_mae"], label="MLP Val MAE (Benchmark)", color="#7f7f7f", linestyle="--")
    axes[1].set_title("Mean Absolute Error (MAE) Convergence", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MAE (rad)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_benchmarks_and_predictions(
    summary: dict, y_true: np.ndarray, y_pred_cnn: np.ndarray, y_pred_mlp: np.ndarray, out_dir: Path
):
    # 1. Benchmark comparison bar chart
    models = ["Mean Baseline", "Feedforward MLP", "DAVE-2 CNN (Ours)"]
    rmses = [summary["mean_baseline"]["rmse"], summary["mlp_baseline"]["rmse"], summary["dave2_cnn"]["rmse"]]
    maes = [summary["mean_baseline"]["mae"], summary["mlp_baseline"]["mae"], summary["dave2_cnn"]["mae"]]
    r2s = [summary["mean_baseline"]["r2"], summary["mlp_baseline"]["r2"], summary["dave2_cnn"]["r2"]]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    colors = ["#8c8c8c", "#ff9800", "#1f77b4"]

    for ax, vals, title, ylabel in [
        (axes[0], rmses, "Test RMSE (Lower is Better)", "RMSE (rad)"),
        (axes[1], maes, "Test MAE (Lower is Better)", "MAE (rad)"),
        (axes[2], r2s, "R^2 Score (Higher is Better)", "Coefficient of Determination"),
    ]:
        bars = ax.bar(models, vals, color=colors, edgecolor="black", alpha=0.88)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", rotation=12)
        for bar, v in zip(bars, vals):
            v_disp = 0.0 if abs(v) < 5e-5 else v
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{v_disp:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out_dir / "benchmark_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Trajectory, Parity, and Error Distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    n_show = min(60, len(y_true))
    axes[0].plot(y_true[:n_show], label="Ground Truth (OXTS)", color="black", linewidth=2, marker="o", markersize=3)
    axes[0].plot(y_pred_cnn[:n_show], label="DAVE-2 CNN", color="#1f77b4", linestyle="--", linewidth=1.8)
    axes[0].plot(y_pred_mlp[:n_show], label="MLP Baseline", color="#ff9800", linestyle=":", linewidth=1.5)
    axes[0].set_title("Test Set Steering Angle Tracking", fontweight="bold")
    axes[0].set_xlabel("Test Frame Index")
    axes[0].set_ylabel("Steering Angle (rad)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].scatter(y_true, y_pred_cnn, alpha=0.75, color="#1f77b4", edgecolor="white", s=35)
    lims = [min(y_true.min(), y_pred_cnn.min()) - 0.05, max(y_true.max(), y_pred_cnn.max()) + 0.05]
    axes[1].plot(lims, lims, "r--", linewidth=1.5, label="Ideal Fit (y = x)")
    axes[1].set_xlim(lims)
    axes[1].set_ylim(lims)
    axes[1].set_title(f"Parity Plot (CNN R^2 = {summary['dave2_cnn']['r2']:.4f})", fontweight="bold")
    axes[1].set_xlabel("Ground Truth Steering (rad)")
    axes[1].set_ylabel("Predicted Steering (rad)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    residuals = y_pred_cnn - y_true
    axes[2].hist(residuals, bins=20, color="#2ca02c", edgecolor="white", alpha=0.85)
    axes[2].axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    axes[2].set_title("CNN Prediction Residual Distribution", fontweight="bold")
    axes[2].set_xlabel("Prediction Error (rad)")
    axes[2].set_ylabel("Count")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "steering_predictions.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==========================================
# 5. Main Pipeline
# ==========================================
def main():
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train and benchmark KITTI steering models.")
    parser.add_argument("--kitti-dir", default=str(repo_root / "kitti_data"), help="Path to extracted KITTI data.")
    parser.add_argument("--out-dir", default=str(repo_root / "assignment2_kitti_outputs"), help="Output folder.")
    parser.add_argument(
        "--split-mode",
        choices=["frame", "block"],
        default="frame",
        help="Dataset split strategy: 'frame' (stratified quantile split) or 'block' (chronological per-drive blocks).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Compute device: {device}")

    records = load_kitti_records(args.kitti_dir)
    drives_count = len({r["drive"] for r in records})
    angles = np.array([r["steering_angle"] for r in records])
    vfs = np.array([r["vf"] for r in records])
    wzs = np.array([r["wz"] for r in records])

    print(f"[DATA] Loaded {len(records)} real KITTI frames across {drives_count} drives.")
    print(
        f"[DATA] Steering rad: min={angles.min():+.4f}, max={angles.max():+.4f}, "
        f"mean={angles.mean():+.4f}, std={angles.std():.4f}"
    )
    print(f"[DATA] Speed vf (m/s): mean={vfs.mean():.2f}, max={vfs.max():.2f}")

    if args.split_mode == "block":
        train_recs, val_recs, test_recs = temporal_block_split(records, 0.70, 0.15)
    else:
        train_recs, val_recs, test_recs = stratified_split(records, 0.70, 0.15)
    print(
        f"[SPLIT] mode={args.split_mode} | Train={len(train_recs)} "
        f"(x2 aug={len(train_recs)*2}), Val={len(val_recs)}, Test={len(test_recs)}"
    )

    plot_dataset_eda(records, out_dir)

    # DataLoaders for DAVE-2 CNN (66x200)
    cnn_train_loader = DataLoader(KittiRoadDataset(train_recs, IMG_HEIGHT, IMG_WIDTH, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    cnn_val_loader = DataLoader(KittiRoadDataset(val_recs, IMG_HEIGHT, IMG_WIDTH, augment=False), batch_size=BATCH_SIZE, shuffle=False)
    cnn_test_loader = DataLoader(KittiRoadDataset(test_recs, IMG_HEIGHT, IMG_WIDTH, augment=False), batch_size=BATCH_SIZE, shuffle=False)

    # DataLoaders for MLP Baseline (33x100)
    mlp_train_loader = DataLoader(KittiRoadDataset(train_recs, MLP_HEIGHT, MLP_WIDTH, augment=True), batch_size=BATCH_SIZE, shuffle=True)
    mlp_val_loader = DataLoader(KittiRoadDataset(val_recs, MLP_HEIGHT, MLP_WIDTH, augment=False), batch_size=BATCH_SIZE, shuffle=False)
    mlp_test_loader = DataLoader(KittiRoadDataset(test_recs, MLP_HEIGHT, MLP_WIDTH, augment=False), batch_size=BATCH_SIZE, shuffle=False)

    # 1. Train & Evaluate DAVE-2 CNN
    cnn_model = NvidiaEndToEndCNN().to(device)
    cnn_ckpt = str(out_dir / "kitti_cnn_steering.pth")
    cnn_hist = train_model(cnn_model, cnn_train_loader, cnn_val_loader, device, CNN_LR, cnn_ckpt, "NVIDIA DAVE-2 CNN")
    cnn_model.load_state_dict(_load_state_dict_safe(cnn_ckpt, device))
    y_true, y_pred_cnn, cnn_metrics = evaluate_model(cnn_model, cnn_test_loader, device)

    # 2. Train & Evaluate Feedforward MLP Baseline
    mlp_model = BaselineMLP().to(device)
    mlp_ckpt = str(out_dir / "kitti_mlp_baseline.pth")
    mlp_hist = train_model(mlp_model, mlp_train_loader, mlp_val_loader, device, MLP_LR, mlp_ckpt, "Feedforward MLP Baseline")
    mlp_model.load_state_dict(_load_state_dict_safe(mlp_ckpt, device))
    _, y_pred_mlp, mlp_metrics = evaluate_model(mlp_model, mlp_test_loader, device)

    # 3. Evaluate Mean Baseline
    train_mean = float(np.mean([r["steering_angle"] for r in train_recs]))
    y_pred_mean = np.full_like(y_true, train_mean)
    mean_metrics = compute_regression_metrics(y_true, y_pred_mean)

    # Export portable NumPy weights (.npz) for lightweight inference in Isaac Sim
    cnn_cpu = cnn_model.cpu().eval()
    npz_path = str(out_dir / "kitti_cnn_weights.npz")
    state_np = {k: v.detach().cpu().numpy() for k, v in cnn_cpu.state_dict().items()}
    np.savez(npz_path, **state_np)
    print(f"[EXPORT] Saved portable NumPy weights to {npz_path}")

    # Export ONNX model for deployment / Isaac Sim compatibility
    dummy = torch.randn(1, 3, IMG_HEIGHT, IMG_WIDTH)
    onnx_path = str(out_dir / "kitti_cnn_steering.onnx")
    try:
        torch.onnx.export(
            cnn_cpu,
            dummy,
            onnx_path,
            input_names=["road_camera_frame"],
            output_names=["steering_angle"],
            dynamic_axes={"road_camera_frame": {0: "batch_size"}, "steering_angle": {0: "batch_size"}},
            dynamo=False,
        )
        print(f"[EXPORT] Saved ONNX model to {onnx_path}")
    except Exception as exc:
        print(f"[WARN] ONNX export skipped ({exc}); PyTorch weights saved at {cnn_ckpt}")

    summary = {
        "dataset": {
            "total_frames": len(records),
            "drives": sorted({r["drive"] for r in records}),
            "train_frames": len(train_recs),
            "val_frames": len(val_recs),
            "test_frames": len(test_recs),
            "steering_min": float(angles.min()),
            "steering_max": float(angles.max()),
            "steering_mean": float(angles.mean()),
            "steering_std": float(angles.std()),
            "vf_mean": float(vfs.mean()),
            "vf_max": float(vfs.max()),
            "wz_std": float(wzs.std()),
        },
        "training": {
            "cnn_epochs_run": len(cnn_hist["train_mse"]),
            "mlp_epochs_run": len(mlp_hist["train_mse"]),
            "device": str(device),
            "cnn_params": int(sum(p.numel() for p in cnn_model.parameters())),
            "mlp_params": int(sum(p.numel() for p in mlp_model.parameters())),
        },
        "mean_baseline": mean_metrics,
        "mlp_baseline": mlp_metrics,
        "dave2_cnn": cnn_metrics,
    }

    with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plot_training_curves(cnn_hist, mlp_hist, out_dir)
    plot_benchmarks_and_predictions(summary, y_true, y_pred_cnn, y_pred_mlp, out_dir)

    print("\n" + "=" * 72)
    print(f"{'Model':<24} | {'MSE':>9} | {'RMSE':>9} | {'MAE':>9} | {'R^2':>8}")
    print("-" * 72)
    for label, m in [
        ("Mean Baseline", mean_metrics),
        ("Feedforward MLP", mlp_metrics),
        ("DAVE-2 CNN (Ours)", cnn_metrics),
    ]:
        print(f"{label:<24} | {m['mse']:9.5f} | {m['rmse']:9.5f} | {m['mae']:9.5f} | {m['r2']:8.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
