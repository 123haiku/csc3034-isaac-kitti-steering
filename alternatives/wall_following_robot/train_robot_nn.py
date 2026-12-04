"""
CSC3034 Computational Intelligence - Assignment 2
Component: Neural Network Training and Evaluation Pipeline
Dataset: UCI Wall-Following Robot Navigation Dataset (24 sensor readings)
Target: Robot Steering Action Classification (4 classes)
"""

import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ==========================================
# 1. Dataset Acquisition and Preprocessing
# ==========================================
DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00194/sensor_readings_24.data"
DATA_FILE = "sensor_readings_24.data"
OUTPUT_DIR = "assignment2_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

if not os.path.exists(DATA_FILE):
    print(f"Downloading dataset from {DATASET_URL}...")
    urllib.request.urlretrieve(DATASET_URL, DATA_FILE)
    print("Download completed.")

feature_cols = [f"US_{i+1}" for i in range(24)]
columns = feature_cols + ["Action"]

df = pd.read_csv(DATA_FILE, header=None, names=columns)
print(f"Dataset shape: {df.shape}")
print(df.head())

X = df[feature_cols].values
y = df["Action"].values

# Encode target actions
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
class_names = list(label_encoder.classes_)
num_classes = len(class_names)
print(f"Classes ({num_classes}): {class_names}")

# Data split: 70% Train, 15% Validation, 15% Test
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y_encoded, test_size=0.30, random_state=42, stratify=y_encoded
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
)

# Standardize inputs using training statistics
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Convert to PyTorch Tensors
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.long)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.long)

train_dataset = TensorDataset(X_train_t, y_train_t)
val_dataset = TensorDataset(X_val_t, y_val_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

BATCH_SIZE = 64
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 2. Neural Network Architecture Definition
# ==========================================
class RobotNavigationMLP(nn.Module):
    """
    Feedforward Neural Network (Multilayer Perceptron)
    Input: 24 ultrasonic sensor distance readings
    Hidden: 3 Dense layers (128 -> 64 -> 32) with BatchNorm and Dropout
    Output: 4 class logits for steering command
    """
    def __init__(self, input_dim=24, num_classes=4, dropout_rate=0.2):
        super(RobotNavigationMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.net(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executing on device: {device}")

model = RobotNavigationMLP(input_dim=24, num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

# ==========================================
# 3. Training Loop with Early Stopping
# ==========================================
MAX_EPOCHS = 100
PATIENCE = 12

best_val_loss = float("inf")
patience_counter = 0
history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

for epoch in range(1, MAX_EPOCHS + 1):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_x.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == batch_y).sum().item()
        total += batch_y.size(0)

    train_loss = running_loss / total
    train_acc = correct / total

    # Validation phase
    model.eval()
    val_loss_sum, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            val_loss_sum += loss.item() * batch_x.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == batch_y).sum().item()
            val_total += batch_y.size(0)

    val_loss = val_loss_sum / val_total
    val_acc = val_correct / val_total

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_acc"].append(train_acc)
    history["val_acc"].append(val_acc)

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch [{epoch:03d}/{MAX_EPOCHS:03d}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

    # Early stopping check
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_robot_mlp.pth"))
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            print(f"Early stopping triggered at epoch {epoch}. Best Val Loss: {best_val_loss:.4f}")
            break

# ==========================================
# 4. Evaluation on Test Dataset
# ==========================================
model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, "best_robot_mlp.pth")))
model.eval()

y_preds, y_trues = [], []
with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        outputs = model(batch_x)
        _, preds = torch.max(outputs, 1)
        y_preds.extend(preds.cpu().numpy())
        y_trues.extend(batch_y.numpy())

test_acc = accuracy_score(y_trues, y_preds)
print("\n" + "="*50)
print(f"Test Accuracy: {test_acc * 100:.2f}%")
print("="*50)
print("\nClassification Report:\n", classification_report(y_trues, y_preds, target_names=class_names))

# ==========================================
# 5. Visualizations for Assignment Report
# ==========================================
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history["train_loss"], label="Train Loss", color="royalblue")
plt.plot(history["val_loss"], label="Validation Loss", color="darkorange")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")
plt.title("Training and Validation Loss Curve")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history["train_acc"], label="Train Accuracy", color="royalblue")
plt.plot(history["val_acc"], label="Validation Accuracy", color="darkorange")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "loss_accuracy_curves.png"), dpi=300)
plt.close()

# Confusion Matrix Plot
cm = confusion_matrix(y_trues, y_preds)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Steering Action")
plt.ylabel("Ground Truth Action")
plt.title(f"Test Set Confusion Matrix (Accuracy: {test_acc*100:.2f}%)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
plt.close()

# Save scaler and label mapping for Isaac Sim standalone inference
np.save(os.path.join(OUTPUT_DIR, "scaler_mean.npy"), scaler.mean_)
np.save(os.path.join(OUTPUT_DIR, "scaler_scale.npy"), scaler.scale_)
with open(os.path.join(OUTPUT_DIR, "classes.txt"), "w") as f:
    for c in class_names:
        f.write(f"{c}\n")

# Export to ONNX for Isaac Sim / TensorRT compatibility
dummy_input = torch.randn(1, 24, device=device)
torch.onnx.export(
    model, dummy_input, os.path.join(OUTPUT_DIR, "robot_navigation_model.onnx"),
    input_names=["sensor_inputs_24"], output_names=["action_logits"],
    dynamic_axes={"sensor_inputs_24": {0: "batch_size"}, "action_logits": {0: "batch_size"}}
)
print(f"Artifacts successfully exported to directory '{OUTPUT_DIR}/'.")
