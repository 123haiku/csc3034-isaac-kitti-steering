"""Sanity and mathematical parity tests for CSC3034 Assignment 2."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cnn_numpy_inference import NumpyDave2CNN
from generate_hybrid_diagrams import mamdani_authority, membership_authority


def test_mamdani_authority_bounds_and_monotonicity():
    w_univ = np.linspace(0.0, 1.0, 101)
    w_mfs = membership_authority(w_univ)

    w_crit_hi = mamdani_authority(0.10, 14.0, w_univ, w_mfs)
    w_caut_hi = mamdani_authority(0.45, 13.6, w_univ, w_mfs)
    w_safe_lo = mamdani_authority(1.80, 2.67, w_univ, w_mfs)

    assert 0.0 <= w_crit_hi <= 1.0
    assert 0.0 <= w_caut_hi <= 1.0
    assert 0.0 <= w_safe_lo <= 1.0
    assert w_crit_hi < w_caut_hi < w_safe_lo
    assert abs(w_safe_lo - 0.8733333333) < 1e-4
    assert abs(w_caut_hi - 0.1634340659) < 1e-4


def test_numpy_cnn_validation_and_inference():
    npz_path = REPO_ROOT / "assignment2_kitti_outputs" / "kitti_cnn_weights.npz"
    assert npz_path.exists(), f"Missing trained weights: {npz_path}"

    model = NumpyDave2CNN(str(npz_path))
    x = np.random.default_rng(42).uniform(-1.0, 1.0, size=(1, 3, 66, 200)).astype(np.float32)
    y = model.predict(x)
    assert isinstance(y, float) and np.isfinite(y)

    try:
        model.predict(np.zeros((1, 3, 33, 100), dtype=np.float32))
        raise AssertionError("Expected ValueError for wrong input shape")
    except ValueError:
        pass


def test_numpy_pytorch_parity_if_torch_available():
    try:
        from train_kitti_steering import NvidiaEndToEndCNN, _load_state_dict_safe
        import torch
    except (ImportError, OSError):
        print("[SKIP] PyTorch not available in current interpreter; skipping parity check.")
        return

    pth_path = REPO_ROOT / "assignment2_kitti_outputs" / "kitti_cnn_steering.pth"
    npz_path = REPO_ROOT / "assignment2_kitti_outputs" / "kitti_cnn_weights.npz"
    assert pth_path.exists() and npz_path.exists()

    torch_model = NvidiaEndToEndCNN().eval()
    torch_model.load_state_dict(_load_state_dict_safe(str(pth_path), torch.device("cpu")))
    np_model = NumpyDave2CNN(str(npz_path))

    rng = np.random.default_rng(123)
    max_diff = 0.0
    for _ in range(5):
        x = rng.uniform(-1.0, 1.0, size=(1, 3, 66, 200)).astype(np.float32)
        with torch.no_grad():
            y_torch = float(torch_model(torch.from_numpy(x)).item())
        y_np = np_model.predict(x)
        max_diff = max(max_diff, abs(y_torch - y_np))

    assert max_diff < 1e-5, f"PyTorch/NumPy parity exceeded tolerance: {max_diff}"
    print(f"[OK] PyTorch vs NumpyDave2CNN max abs diff = {max_diff:.3e}")


def test_parse_kitti_oxts_and_temporal_block_split():
    try:
        from train_kitti_steering import parse_kitti_oxts, temporal_block_split
    except (ImportError, OSError):
        print("[SKIP] PyTorch/train_kitti_steering unavailable; skipping split test.")
        return

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        vals = ["0.0"] * 30
        vals[8] = "10.0"   # vf = 10 m/s
        vals[19] = "0.1"   # wz = 0.1 rad/s
        f.write(" ".join(vals) + "\n")
        tmp_path = f.name
    try:
        angle, vf, wz = parse_kitti_oxts(tmp_path)
        assert abs(vf - 10.0) < 1e-9
        assert abs(wz - 0.1) < 1e-9
        assert abs(angle - np.arctan(2.70 * 0.1 / 10.0)) < 1e-9
    finally:
        os.remove(tmp_path)

    # Check chronological non-overlapping split
    recs = [{"drive": "d1", "image_path": f"{i:04d}.png", "steering_angle": 0.0} for i in range(20)]
    tr, va, te = temporal_block_split(recs, 0.70, 0.15)
    assert len(tr) + len(va) + len(te) == 20
    assert tr[-1]["image_path"] < va[0]["image_path"] < te[0]["image_path"]


if __name__ == "__main__":
    test_mamdani_authority_bounds_and_monotonicity()
    test_numpy_cnn_validation_and_inference()
    test_numpy_pytorch_parity_if_torch_available()
    test_parse_kitti_oxts_and_temporal_block_split()
    print("[PASS] All sanity tests passed.")
