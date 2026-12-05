# CSC3034 Computational Intelligence — Assignment 2

**End-to-End Autonomous Vehicle Steering Angle Prediction on the KITTI Vision Benchmark in NVIDIA Isaac Sim with Hybrid Neuro-Fuzzy Supervision**

## Overview

This repository contains the complete implementation, benchmark evaluation, NVIDIA Isaac Sim 6.2.0 simulation, and final report for **CSC3034 Computational Intelligence — Assignment 2 (2026 September Semester)**.

- **Real-World Dataset:** 583 synchronized frames across 6 **KITTI Raw Data** urban driving drives (`2011_09_26_drive_0001_sync`, `0002`, `0005`, `0013`, `0048`, `0052`), pairing front RGB frames (`image_02`) with OXTS GPS/IMU telemetry (`v_f`, `ω_z`) via `download_kitti.py`.
- **Neural Network:** 9-layer NVIDIA DAVE-2-inspired Convolutional Neural Network (`252,691` parameters; 5 `Conv2d` + `BatchNorm2d` + `ELU` layers and 4 `Linear` layers) predicting continuous steering angle `θ` from `66 × 200` cropped road ROI frames.
- **Simulation Platform (Compulsory):** **NVIDIA Isaac Sim 6.2.0** standalone Python API (`isaac_sim_car_controller.py`) driving a `WheeledRobot` along a procedural OpenUSD curved urban road track using live `320 × 480` RTX `CameraSensor` inference via `NumpyDave2CNN`.
- **Hybrid Intelligent System (Live + Report):** **Mamdani Neuro-Fuzzy Supervisory Controller** blending DAVE-2 CNN predictions with curb-distance and vehicle-speed safety rules (`generate_hybrid_diagrams.py` & `isaac_sim_car_controller.py`).

## Benchmark Results (Held-Out KITTI Test Set, `N = 87`)

| Model | Parameters | Epochs | Test MSE (`rad²`) | Test RMSE (`rad`) | Test MAE (`rad`) | Test `R²` | Latency (`ms/frame`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Mean Baseline | 1 | — | 0.00271 | 0.05204 | 0.02792 | 0.0000 | — |
| Feedforward MLP (`33×100`) | 2,551,681 | 28 | 0.00055 | 0.02356 | 0.01628 | 0.7951 | 0.06 |
| **DAVE-2 CNN (`66×200`, Ours)** | **252,691** | **43** | **0.00017** | **0.01311** | **0.00865** | **0.9365** | **0.41** |

*(Default `--split-mode frame` reproduces the published checkpoints above; under chronological per-drive `--split-mode block` (`409/88/86` frames), DAVE-2 CNN achieves `MSE = 0.00081` / `RMSE = 0.02848 rad` / `MAE = 0.02165 rad`, still cutting MSE by 33.2% vs. the MLP `0.00121`.)*

![Dataset EDA](assignment2_kitti_outputs/dataset_eda.png)
![Benchmark Comparison](assignment2_kitti_outputs/benchmark_comparison.png)
![NVIDIA Isaac Sim Urban Road Overview](assignment2_kitti_outputs/isaac_sim_overview.png)
![NVIDIA Isaac Sim Telemetry](assignment2_kitti_outputs/isaac_sim_telemetry.png)
![Hybrid Neuro-Fuzzy Supervisor](assignment2_kitti_outputs/hybrid_neuro_fuzzy_system.png)

## Project Structure

```text
.
├── download_kitti.py                # Downloads & extracts 6 real KITTI raw drives (583 frames)
├── train_kitti_steering.py          # Trains DAVE-2 CNN + MLP benchmark, exports weights & plots
├── cnn_numpy_inference.py           # Portable NumPy CNN runner (4.47e-08 parity with PyTorch)
├── isaac_sim_car_controller.py      # NVIDIA Isaac Sim 6.2.0 closed-loop RTX camera controller
├── generate_hybrid_diagrams.py      # Generates Mamdani fuzzy membership & arbitration surface plots
├── export_report_docx.py            # Exports docs/assignment2_report.md to formatted Word (.docx)
├── docs/
│   ├── assignment2_report.md        # Complete 10-section technical report
│   └── CSC3034_Assignment2_Report.docx  # Submission-ready Word report (6 pages, <10 limit)
├── assignment2_kitti_outputs/       # Trained CNN weights (.pth/.npz), metrics JSON, CSV & 300-DPI plots
├── tests/
│   └── test_sanity.py               # Sanity & PyTorch-vs-NumPy inference parity checks
├── alternatives/
│   └── wall_following_robot/        # Archived earlier UCI 24-sensor prototype
├── requirements.txt
└── .gitignore
```

## Reproduction Commands

### 1. Download Real KITTI Sequences (583 frames)
```powershell
python download_kitti.py --out kitti_data
```

### 2. Train & Benchmark DAVE-2 CNN and Feedforward MLP
Using NVIDIA Isaac Sim's bundled Python (includes PyTorch CUDA) or a standard PyTorch environment (`pip install -r requirements.txt`):
```powershell
YOUR_PATH_TO_ISAAC_SIM\python.bat train_kitti_steering.py --kitti-dir kitti_data --out-dir assignment2_kitti_outputs
```

### 3. Generate Hybrid Neuro-Fuzzy Diagrams
```powershell
YOUR_PATH_TO_ISAAC_SIM\python.bat generate_hybrid_diagrams.py --out-dir assignment2_kitti_outputs
```

### 4. Run Closed-Loop Simulation in NVIDIA Isaac Sim 6.2.0
```powershell
YOUR_PATH_TO_ISAAC_SIM\python.bat isaac_sim_car_controller.py --steps 1800
```
*(Runs the full `30.0 s` course (`max 1800` steps) with default `--mode hybrid` (DAVE-2 CNN + live Mamdani Fuzzy Supervisor), `--speed 0.60` m/s, `--infer-interval 3` (`20 Hz` CNN inference under `60 Hz` physics stepping), `--steer-gain 2.5`, and automatic GUI chase camera (`--no-follow-cam` to disable). Add `--out-dir test_run` to keep report plots untouched, `--mode cnn` for pure-CNN ablation, or `--headless` for batch capture.)*

### 5. Export Formatted Word Report (`.docx`)
```powershell
python export_report_docx.py
```
