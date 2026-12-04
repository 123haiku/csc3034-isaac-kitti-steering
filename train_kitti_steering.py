"""
CSC3034 Computational Intelligence - Assignment 2
Component: End-to-End Steering Angle Prediction on KITTI Vision Benchmark
Architecture: NVIDIA DAVE-2 Style Convolutional Neural Network (CNN)
"""

import os
import glob
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==========================================
# 1. Configuration & Directories
# ==========================================
OUTPUT_DIR = "assignment2_kitti_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Image dimensions matching NVIDIA Dave-2 specification
IMG_HEIGHT = 66
IMG_WIDTH = 200
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
MAX_EPOCHS = 40
PATIENCE = 6

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Running on compute device: {device}")

# ==========================================
# 2. Dataset Loader with Synthetic Generator Fallback
# ==========================================
def parse_kitti_oxts_to_steering(oxts_file_path):
    """
    Extracts yaw rate (column 19) and forward velocity (column 8)
    from KITTI OXTS text format to approximate steering angle.
    steering_angle ~ arctan(wheelbase * yaw_rate / velocity)
    """
    with open(oxts_file_path, 'r') as f:
        line = f.readline().strip().split()
        vx = float(line[8])
        yaw_rate = float(line[19])
        wheelbase = 2.7  # meters (VW Passat benchmark vehicle)
        if abs(vx) > 0.5:
            steering_angle = math.atan((wheelbase * yaw_rate) / vx)
        else:
            steering_angle = 0.0
        # Clamp steering angle to [-1.0, 1.0]
        return np.clip(steering_angle, -1.0, 1.0)

def prepare_kitti_dataframe(kitti_raw_dir="kitti_data"):
    """
    Pairs image paths (image_02/data/*.png) with corresponding oxts (*.txt)
    """
    records = []
    image_paths = sorted(glob.glob(os.path.join(kitti_raw_dir, "**/image_02/data/*.png"), recursive=True))
    oxts_paths = sorted(glob.glob(os.path.join(kitti_raw_dir, "**/oxts/data/*.txt"), recursive=True))

    if len(image_paths) > 0 and len(image_paths) == len(oxts_paths):
        print(f"[INFO] Found {len(image_paths)} real KITTI frames.")
        for img_p, oxts_p in zip(image_paths, oxts_paths):
            angle = parse_kitti_oxts_to_steering(oxts_p)
            records.append({"image_path": img_p, "steering_angle": angle})
        return pd.DataFrame(records)
    
    print("[INFO] Real KITTI directory not populated. Generating local benchmark sample frames...")
    synth_dir = os.path.join(OUTPUT_DIR, "sample_kitti_frames")
    os.makedirs(synth_dir, exist_ok=True)
    
    for i in range(300):
        # Generate simulated road texture with curving lane lines
        canvas = np.zeros((120, 320, 3), dtype=np.uint8)
        canvas[40:, :] = [70, 70, 70]  # Asphalt
        lane_offset = int(math.sin(i / 15.0) * 40)
        # Left and right painted lines
        canvas[40:, max(0, 100 + lane_offset):max(0, 106 + lane_offset)] = [255, 255, 255]
        canvas[40:, min(319, 220 + lane_offset):min(319, 226 + lane_offset)] = [255, 255, 0]
        
        target_angle = float(math.sin(i / 15.0) * 0.45)
        f_name = os.path.join(synth_dir, f"frame_{i:04d}.png")
        Image.fromarray(canvas).save(f_name)
        records.append({"image_path": f_name, "steering_angle": target_angle})
        
    return pd.DataFrame(records)

df = prepare_kitti_dataframe()

train_df, temp_df = train_test_split(df, test_size=0.30, random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42)

print(f"[INFO] Dataset splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

class KittiRoadDataset(Dataset):
    def __init__(self, dataframe, height=IMG_HEIGHT, width=IMG_WIDTH):
        self.df = dataframe.reset_index(drop=True)
        self.height = height
        self.width = width

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.df.loc[idx, "image_path"]
        angle = self.df.loc[idx, "steering_angle"]

        img = Image.open(img_path).convert("RGB")
        # Crop upper 35% (sky/trees) and bottom 10% (vehicle hood)
        w, h = img.size
        img = img.crop((0, int(h * 0.35), w, int(h * 0.90)))
        img = img.resize((self.width, self.height), Image.Resampling.BILINEAR)

        # Normalize to [-1.0, 1.0]
        img_arr = (np.array(img, dtype=np.float32) / 127.5) - 1.0
        # Transpose to Channel-First (C, H, W)
        img_tensor = torch.tensor(img_arr).permute(2, 0, 1)
        angle_tensor = torch.tensor(angle, dtype=torch.float32).unsqueeze(0)

        return img_tensor, angle_tensor

train_loader = DataLoader(KittiRoadDataset(train_df), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(KittiRoadDataset(val_df), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(KittiRoadDataset(test_df), batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 3. NVIDIA DAVE-2 Style CNN Model
# ==========================================
class NvidiaEndToEndCNN(nn.Module):
    def __init__(self):
        super(NvidiaEndToEndCNN, self).__init__()
        # Convolutional Feature Extraction Block
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.BatchNorm2d(24),
            nn.ELU(),

            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.BatchNorm2d(36),
            nn.ELU(),

            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.BatchNorm2d(48),
            nn.ELU(),

            nn.Conv2d(48, 64, kernel_size=3, stride=1),
            nn.Dropout2d(0.2),
            nn.ELU(),

            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.Dropout2d(0.2),
            nn.ELU()
        )
        
        # Dense Fully Connected Regressor
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 1 * 18, 100),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(100, 50),
            nn.ELU(),
            nn.Linear(50, 10),
            nn.ELU(),
            nn.Linear(10, 1)  # Predicted continuous steering command
        )

    def forward(self, x):
        features = self.conv_layers(x)
        features = features.reshape(features.size(0), -1)
        steering = self.fc_layers(features)
        return steering

model = NvidiaEndToEndCNN().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

# ==========================================
# 4. Model Training with Early Stopping
# ==========================================
history = {"train_loss": [], "val_loss": []}
best_val_loss = float("inf")
patience_counter = 0

print("\n[INFO] Starting Convolutional Neural Network Training...")
for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    running_train_loss = 0.0
    for imgs, angles in train_loader:
        imgs, angles = imgs.to(device), angles.to(device)
        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, angles)
        loss.backward()
        optimizer.step()
        running_train_loss += loss.item() * imgs.size(0)

    train_loss = running_train_loss / len(train_loader.dataset)

    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for imgs, angles in val_loader:
            imgs, angles = imgs.to(device), angles.to(device)
            preds = model(imgs)
            loss = criterion(preds, angles)
            running_val_loss += loss.item() * imgs.size(0)

    val_loss = running_val_loss / len(val_loader.dataset)
    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch [{epoch:02d}/{MAX_EPOCHS:02d}] - Train MSE: {train_loss:.5f} | Val MSE: {val_loss:.5f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "kitti_cnn_steering.pth"))
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"[INFO] Early stopping triggered at epoch {epoch}. Lowest Val MSE: {best_val_loss:.5f}")
            break

# ==========================================
# 5. Model Evaluation and Performance Metrics
# ==========================================
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "kitti_cnn_steering.pth")))
model.eval()

y_true, y_pred = [], []
with torch.no_grad():
    for imgs, angles in test_loader:
        imgs = imgs.to(device)
        preds = model(imgs)
        y_pred.extend(preds.cpu().numpy().flatten())
        y_true.extend(angles.numpy().flatten())

y_true, y_pred = np.array(y_true), np.array(y_pred)
test_mse = mean_squared_error(y_true, y_pred)
test_mae = mean_absolute_error(y_true, y_pred)
test_r2 = r2_score(y_true, y_pred)

print("\n" + "="*50)
print(f"Test Set Evaluation Metrics:")
print(f"Mean Squared Error (MSE):  {test_mse:.6f}")
print(f"Mean Absolute Error (MAE): {test_mae:.6f}")
print(f"R-squared (R2 Score):      {test_r2:.4f}")
print("="*50)

# ==========================================
# 6. Report Visualization Artifacts
# ==========================================
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history["train_loss"], label="Train Loss (MSE)", color="royalblue")
plt.plot(history["val_loss"], label="Val Loss (MSE)", color="darkorange")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss Curve")
plt.grid(True)
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(y_true[:50], label="Ground Truth Angle", marker='o', color="black", linestyle="-")
plt.plot(y_pred[:50], label="CNN Predicted Angle", marker='x', color="crimson", linestyle="--")
plt.xlabel("Test Sample Index")
plt.ylabel("Normalized Steering Angle")
plt.title("Steering Trajectory Comparison")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "kitti_performance_curves.png"), dpi=300)
plt.close()

# ONNX Model Export for Isaac Sim / TensorRT
dummy_tensor = torch.randn(1, 3, IMG_HEIGHT, IMG_WIDTH, device=device)
torch.onnx.export(
    model, dummy_tensor, os.path.join(OUTPUT_DIR, "kitti_cnn_steering.onnx"),
    input_names=["road_camera_frame"], output_names=["steering_angle"],
    dynamic_axes={"road_camera_frame": {0: "batch_size"}, "steering_angle": {0: "batch_size"}}
)
print(f"[SUCCESS] Model, graphs, and ONNX weights saved in '{OUTPUT_DIR}/'.")
