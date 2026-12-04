# CSC3034 Computational Intelligence — Assignment 2

**End-to-End Autonomous Vehicle Steering Angle Prediction using the KITTI Vision Benchmark & NVIDIA Isaac Sim**

## Overview

This repository contains the neural network training pipeline, NVIDIA Isaac Sim vehicle controller, and report documentation for **CSC3034 Assignment 2 (2026 September Semester)**.

- **Dataset:** [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/) (front-facing RGB frames + OXTS GPS/IMU telemetry, with synthetic road-frame fallback for standalone testing).
- **Neural Network:** 9-layer NVIDIA DAVE-2-inspired Convolutional Neural Network (5 `Conv2d` layers + 4 `Linear` layers) predicting continuous steering angles from `66x200` cropped RGB road frames.
- **Simulation Platform:** NVIDIA Isaac Sim standalone Python API (`isaac_sim_car_controller.py`) streaming a virtual front camera into the trained CNN to drive a wheeled vehicle chassis.
- **Proposed Hybrid Intelligent System (Report):** **Adaptive Neuro-Fuzzy Inference System (ANFIS) / Mamdani Fuzzy Supervisor** that constrains erratic CNN steering predictions using curb-distance and vehicle-speed safety rules.

## Project Structure

```text
.
├── train_kitti_steering.py        # PyTorch CNN training, evaluation, ONNX export & plots
├── isaac_sim_car_controller.py    # NVIDIA Isaac Sim closed-loop camera-to-steering controller
├── docs/
│   └── assignment2_report.md      # Assignment report covering all 10 rubric sections (<10 pages)
├── alternatives/
│   └── wall_following_robot/      # Earlier prototype scripts (UCI 24-sensor MLP + Isaac Sim)
├── requirements.txt
└── .gitignore
```

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train & Evaluate the CNN
Place extracted KITTI raw sequences under `kitti_data/` (or run directly to test with the built-in synthetic road generator):
```bash
python train_kitti_steering.py
```
Outputs (`.pth`, `.onnx`, and `kitti_performance_curves.png`) are saved to `assignment2_kitti_outputs/`.

### 3. Run in NVIDIA Isaac Sim
Execute via Isaac Sim's bundled Python launcher:
```powershell
# Windows (from Isaac Sim install directory)
.\python.bat path\to\isaac_sim_car_controller.py
```
```bash
# Linux (from Isaac Sim install directory)
./python.sh path/to/isaac_sim_car_controller.py
```
