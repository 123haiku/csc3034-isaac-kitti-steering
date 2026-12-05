# End-to-End Autonomous Vehicle Steering Angle Prediction Using a Convolutional Neural Network on the KITTI Benchmark in NVIDIA Isaac Sim with Hybrid Neuro-Fuzzy Supervision

**Course**: CSC3034 Computational Intelligence — Assignment 2 (2026 September Semester)  
**Institution**: Sunway University | School of Engineering and Technology  
**Group Members**: Yeoh Choon Hern (23100795) · Pang Wei Sheng (24035115) · Roshan A/L Sivakumar (23028285) · Dinesswar A/L Sathasivam (23096910)  
**Repository**: https://github.com/123haiku/csc3034-isaac-kitti-steering  

---

## 1. Source of the Dataset

The real-world dataset used in this project is the **KITTI Vision Benchmark Suite** (Karlsruhe Institute of Technology and Toyota Technological Institute at Chicago, available at https://www.cvlibs.net/datasets/kitti/). Specifically, six synchronized, rectified **KITTI Raw Data** urban and residential driving sequences captured in Karlsruhe, Germany were retrieved via `download_kitti.py`: `2011_09_26_drive_0001_sync` (108 frames), `0002_sync` (77 frames), `0005_sync` (154 frames), `0013_sync` (144 frames), `0048_sync` (22 frames), and `0052_sync` (78 frames), yielding **583 synchronized frames** across diverse straightaways, curved streets, and urban intersections.

---

## 2. Description of the Dataset & Preprocessing

Each sample pairs a front-facing color stereo camera frame (`image_02/data/*.png`, native `1242 × 375` RGB) with synchronized **OXTS RT 3003** GPS/IMU telemetry (`oxts/data/*.txt`, sampled at 10 Hz). From the OXTS schema (`dataformat.txt`), forward velocity `v_f` (column 8, mean `7.68 m/s`, max `13.59 m/s`) and yaw angular rate `ω_z` (column 19, `std = 0.0867 rad/s`) are extracted. Using the kinematic bicycle model with the KITTI VW Passat wheelbase `L = 2.70 m`, the ground-truth steering angle `θ` (in radians) is computed as:

`θ = clip(arctan((L · ω_z) / v_f), -1.0, +1.0)` when `|v_f| > 0.5 m/s`, else `0.0`.

Across all 583 frames, `θ` spans `[-0.1636, +0.1168] rad` (`-9.37°` to `+6.69°`) with `mean = +0.0009 rad` and `std = 0.0519 rad`. Preprocessing applies a vertical Region-of-Interest (ROI) crop retaining rows `35%–90%` (removing sky, buildings above the horizon, and the vehicle hood), bilinearly resizes to `200 × 66 × 3`, and scales RGB pixels to `[-1.0, +1.0]`. During training, horizontal-flip augmentation doubles the training set (`408 → 816` samples) while negating `θ → -θ` to balance left and right turns, accompanied by random brightness jitter (`[0.88, 1.12]`).

![Figure 1: KITTI Exploratory Data Analysis, OXTS Kinematics, and ROI Crop](../assignment2_kitti_outputs/dataset_eda.png)

---

## 3. Purpose of Applying a Neural Network

Classical autonomous lane-keeping systems rely on hand-crafted multi-stage perception pipelines (HSV color thresholding, Canny edge detection, Hough line transforms, and polynomial curve fitting). These brittle pipelines degrade under cast building shadows, faded pavement markings, and glare common in real urban streets such as KITTI. Applying an end-to-end **Convolutional Neural Network (CNN)** learns a direct mapping `f(I) → θ̂` from raw road ROI pixels to continuous steering commands without manual feature engineering, enabling real-time visual servoing inside **NVIDIA Isaac Sim 6.2.0**.

---

## 4. Neural Network Architecture

The implemented model is a **9-layer Feedforward Convolutional Neural Network** inspired by the NVIDIA DAVE-2 autonomous driving architecture (`252,691` trainable parameters total).

| Block / Layer | Output Tensor Shape | Kernel / Units / Stride | Activation & Regularization | Parameters |
| :--- | :--- | :--- | :--- | :--- |
| Input ROI Tensor | `3 × 66 × 200` | RGB normalized `[-1, 1]` | — | 0 |
| Conv2D-1 + BN | `24 × 31 × 98` | `5 × 5`, stride `2` | `BatchNorm2d`, `ELU` | 1,872 |
| Conv2D-2 + BN | `36 × 14 × 47` | `5 × 5`, stride `2` | `BatchNorm2d`, `ELU` | 21,708 |
| Conv2D-3 + BN | `48 × 5 × 22` | `5 × 5`, stride `2` | `BatchNorm2d`, `ELU` | 43,344 |
| Conv2D-4 + BN | `64 × 3 × 20` | `3 × 3`, stride `1` | `BatchNorm2d`, `Dropout2d(0.1)`, `ELU` | 27,840 |
| Conv2D-5 + BN | `64 × 1 × 18` | `3 × 3`, stride `1` | `BatchNorm2d`, `Dropout2d(0.1)`, `ELU` | 37,056 |
| Flatten | `1,152` | Vector reshape | — | 0 |
| Dense FC-1 | `100` | Fully connected | `ELU`, `Dropout(0.15)` | 115,300 |
| Dense FC-2 | `50` | Fully connected | `ELU` | 5,050 |
| Dense FC-3 | `10` | Fully connected | `ELU` | 510 |
| Output Linear | `1` | Continuous steering `θ̂` (rad) | Linear regression | 11 |

---

## 5. Justification of Architectural Choices

- **Feedforward CNN vs. Recurrent / Flat MLP**: Single-frame spatial geometry (curb angles, vanishing horizon, lane edges) drives instantaneous steering prediction, while a 2D convolutional hierarchy retains spatial locality with **10× fewer parameters** (`252,691`) than the `BaselineMLP` benchmark (`2,551,681` parameters).
- **Strided Convolutions (`5×5`, stride `2`)**: Replaces fixed max-pooling with learnable spatial downsampling so sub-pixel lane edge positions are preserved.
- **Receptive Field Progression (`5×5 → 3×3`)**: Early `5×5` layers extract broad road contours and shadows; deeper `3×3` layers refine curb corners and lane paint geometry.
- **ELU Activation**: Smoothly saturates negative activations (`exp(x) - 1`), preventing dying ReLU units and stabilizing regression gradients around near-zero straight-road targets.
- **BatchNorm2d & Spatial Dropout**: Batch normalization normalizes lighting variation across different Karlsruhe streets; `Dropout2d(0.1)` and `Dropout(0.15)` prevent overfitting to static roadside objects (parked cars or buildings).

---

## 6. Training Implementation & NVIDIA Isaac Sim Integration

- **Data Splitting**: Stratified 70% / 15% / 15% frame-level split across five steering-angle quantile bins (**408** training frames / **816** augmented, **88** validation, **87** testing), keeping straight and sharp-turn frames balanced across partitions (with an optional `--split-mode block` flag in `train_kitti_steering.py` for chronological per-drive block evaluation).
- **Optimization & Stopping Criteria**: Trained on **NVIDIA GeForce RTX 4060 (CUDA)** with `MSELoss`, `AdamW` (`lr = 3×10⁻⁴`, `weight_decay = 10⁻⁴`), `batch_size = 32`, `ReduceLROnPlateau` (`factor = 0.5`, `patience = 4`), and early stopping (`patience = 10`, `min_delta = 10⁻⁸`) up to 60 max epochs. The DAVE-2 CNN converged at **epoch 43** (best validation MSE `0.00022`); the 2-hidden-layer `BaselineMLP` benchmark (`33×100` downsampled ROI input, `256 → 64 → 1`) stopped at **epoch 28** (best validation MSE `0.00028`).
- **NVIDIA Isaac Sim 6.2.0 Deployment (`isaac_sim_car_controller.py`)**: Trained weights were exported to `kitti_cnn_weights.npz` and executed via `NumpyDave2CNN` (verified mathematically equivalent to PyTorch within `4.47 × 10⁻⁸`, single-frame CPU latency `3.53 ms/frame` / `~283 FPS`), avoiding a duplicate CUDA runtime alongside Isaac Sim's RTX Hydra renderer. Inside Isaac Sim 6.2.0, an articulated `WheeledRobot` (`DifferentialController`, wheel velocity limit unlocked from `12.56 rad/s` to `40.0 rad/s`, spawned tangent to the road at `+0.24498 rad`) synced with a multi-part autonomous sedan model (cylindrical tires with alloy rims, bumpers, tinted cabin, headlights/taillights, and roof LiDAR turret) drives at `0.60 m/s` along a `24.0 m` procedural OpenUSD S-curve urban course (`x ∈ [-1.2, 22.8] m`, `road_end_x = 23.0 m`, `0.90 m` lane width, sidewalks, concrete curbs, rounded trees, streetlamps, buildings, start stripe, and overhead finish gantry at `x = 17.0 m`). An onboard `320×480` RTX `CameraSensor` streams live RGB frames into the CNN every 3 physics steps (`20 Hz` inference under `60 Hz` physics stepping) over the `1,800`-step (`30.0 s`) course (`--mode hybrid` default via `scikit-fuzzy`, with analytical road-centerline geometry supplying curb clearance and safety fallback steering, `--mode cnn` for pure-CNN ablation, and automatic GUI chase camera tracking).

---

## 7. Results Discussion and Evaluation

### 7.1 Quantitative Benchmark Comparison (Held-Out KITTI Test Set, `N = 87`)

| Model | Parameters | Epochs | Test MSE (`rad²`) | Test RMSE (`rad`) | Test MAE (`rad`) | Max Error (`rad`) | Test `R²` | Latency (`ms/frame`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Mean Baseline | 1 | — | 0.00271 | 0.05204 | 0.02792 | 0.16336 | 0.0000 | — |
| Feedforward MLP (`33×100`) | 2,551,681 | 28 | 0.00055 | 0.02356 | 0.01628 | 0.07964 | 0.7951 | 0.06 |
| **DAVE-2 CNN (`66×200`, Ours)** | **252,691** | **43** | **0.00017** | **0.01311** | **0.00865** | **0.05048** | **0.9365** | **0.41** |

*Note: `BaselineMLP` (2 hidden layers, `256 → 64 → 1`) uses a downsampled `33×100` ROI (`9,900` flattened inputs) to bound dense-layer parameter growth, contributing to its lower batched GPU latency alongside its lower spatial resolution; live single-frame CPU `NumpyDave2CNN` inference runs at `3.53 ms/frame` (`~283 FPS`). Under chronological per-drive block splitting (`--split-mode block`, `409/88/86` frames), DAVE-2 CNN still reduces test MSE by **33.2%** vs. the MLP (`MSE = 0.00081`, `RMSE = 0.02848 rad`, `MAE = 0.02165 rad` vs. MLP `MSE = 0.00121`, `RMSE = 0.03483 rad`, `MAE = 0.02631 rad`; Mean Baseline `MSE = 0.00057`, `RMSE = 0.02384 rad` on the low-variance tail straightaways).*

![Figure 2: Training & Validation MSE and MAE Convergence Curves](../assignment2_kitti_outputs/training_curves.png)

![Figure 3: Benchmark Comparison Across Mean Baseline, MLP, and DAVE-2 CNN](../assignment2_kitti_outputs/benchmark_comparison.png)

![Figure 4: Test Set Steering Trajectory Tracking, Parity Fit (R² = 0.9365), and Residual Histogram](../assignment2_kitti_outputs/steering_predictions.png)

### 7.2 Closed-Loop NVIDIA Isaac Sim 6.2.0 Driving Evaluation

Inside the `1,800`-step (`30.0 s`) Isaac Sim urban road course (`--mode hybrid`, `speed = 0.60 m/s`, `20 Hz` CNN inference), the vehicle traversed `16.5263 m` of path distance across more than a full sinusoidal S-curve cycle (`final_x = 16.1262 m`, `final_y = +0.5271 m`, `yaw = +0.2485 rad` / `+14.24°`, mean speed `0.5509 m/s`), remaining strictly inside the `±0.45 m` drivable road bounds with zero curb impacts (`lat_err ∈ [-0.2065, +0.1852] m`, `max_abs_lat_err = 0.2065 m`, `max_step_yaw_jump = 0.00898 rad`, CNN steering `[-0.06155, +0.04621] rad`, mean `-0.00340 rad`, Mamdani `w_CNN ∈ [0.6123, 0.8733]` with mean `0.8584`, wheel velocities `19.40–20.60 rad/s`). Because raw CNN steering magnitudes (`~0.030 rad/s` weighted mean) are smaller than the analytical lane-centering PD fallback (`~0.050 rad/s` weighted mean), the safety supervisor still provides `62.3%` of effective steering actuation around tight curves even while `w_CNN` averages `0.8584`. By contrast, unconstrained `--mode cnn` ablation (`w_CNN = 1.0`) drifted off-center along the first curve, impacted and straddled the left curb (`lat_err = +0.4921 m`, `final_x = 3.9344 m`, `path_dist = 4.1004 m`), and stalled to a mean speed of `0.1367 m/s`, confirming the necessity of live Mamdani supervision.

![Figure 5: NVIDIA Isaac Sim Front Dashcam View (Left) and Elevated Chase View of Autonomous Sedan (Right)](../assignment2_kitti_outputs/isaac_sim_overview.png)

![Figure 6: Closed-Loop Isaac Sim Vehicle Trajectory and Hybrid Neuro-Fuzzy / Wheel Actuation Telemetry](../assignment2_kitti_outputs/isaac_sim_telemetry.png)

### 7.3 Model Strengths, Weaknesses, and Insights

- **Strengths**: The DAVE-2 CNN achieves **`R² = 0.9365`** and **`MAE = 0.00865 rad` (`0.50°`)**, cutting RMSE by **44.3%** vs. the 10× larger Feedforward MLP (`0.02356 rad`) and **74.8%** vs. the Mean Baseline (`0.05204 rad`), while running in `0.41 ms/frame` (>2,400 FPS throughput). In Isaac Sim over 1,800 steps (`30.0 s`), the hybrid controller keeps lateral error within `0.2065 m` across `16.53 m` of curved urban road with zero curb impacts.
- **Weaknesses**: First, because the primary `70/15/15` split samples frames across 10 Hz KITTI video drives, adjacent-frame visual correlation inflates offline `R²` relative to unseen road segments—confirmed by our `--split-mode block` evaluation (`RMSE = 0.02848 rad`, `MAE = 0.02165 rad`, `R² = -0.6389` on the low-variance tail straightaways, still outperforming the MLP's `RMSE = 0.03483 rad` and `R² = -1.4518`). Second, residual errors up to `0.05048 rad` (`2.89°`) occur on abrupt city turns and sharp building-shadow edges. Third, in pure `--mode cnn` Isaac Sim ablation, the sim-to-real visual domain gap (synthetic OpenUSD asphalt vs. textured Karlsruhe pavement) induced steering bias that pushed the vehicle onto the left curb (`lat_err = +0.4921 m`, stalling at `x = 3.9344 m`). Because a pure CNN is a black box with no hard physical bounds, unconstrained operation fails over extended horizons.

---

## 8. Selected Hybrid Intelligent System

**Mamdani Neuro-Fuzzy Supervisory Controller** combining the trained **DAVE-2 CNN** with a fixed, interpretable **Mamdani Fuzzy Logic Safety Supervisor**.

---

## 9. Purpose of the Hybrid Modification

A pure end-to-end CNN lacks explicit physical state awareness and safety guarantees:
1. **Mitigating Sim-to-Real & Lighting Drift**: Under synthetic textures, cast shadows, or faded markings, unconstrained CNN predictions can temporarily bias steering toward a curb (as observed around the curve apices at `t ≈ 8.0 s` and `t ≈ 18.5 s` in Isaac Sim, and throughout the unconstrained pure-CNN ablation).
2. **Deterministic Safety Bounds & Interpretability**: Fuzzy logic encodes human defensive driving heuristics (`Critical` curb clearance, `High` speed) in transparent linguistic rules that smoothly attenuate or override hazardous CNN steering commands before lane departure occurs.

---

## 10. Application of the Hybrid Neuro-Fuzzy System on the Dataset

In the hybrid architecture, visual frames feed the **DAVE-2 CNN** (`θ_CNN`), while lateral curb distance `d_curb ∈ [0.0, 2.0] m` (from LiDAR on a physical vehicle, or analytical road-centerline geometry in Isaac Sim) and vehicle speed `v ∈ [0.0, 15.0] m/s` (from OXTS `v_f` or scaled Isaac Sim odometry) enter a **Mamdani Fuzzy Supervisor** (`generate_hybrid_diagrams.py` using `scikit-fuzzy`):

- **Fuzzy Inputs**: `curb_distance` (`Critical` trap `[0, 0, 0.25, 0.55]`, `Caution` tri `[0.35, 0.80, 1.25]`, `Safe` trap `[1.00, 1.35, 2.0, 2.0]`) and `vehicle_speed` (`Low` trap `[0, 0, 3, 6]`, `Moderate` tri `[4, 7.5, 11]`, `High` trap `[9, 12, 15, 15]`).
- **Fuzzy Output (`w_CNN ∈ [0, 1]`)**: `Override` (`[0, 0.10, 0.35]`), `Blend` (`[0.25, 0.55, 0.80]`), and `Full Trust` (`[0.70, 0.92, 1.0]`), defuzzified via centroid into `w_CNN`.
- **Rule Base & Arbitration Law**: Seven Mamdani rules govern supervisory handoff between the CNN and safety fallback:

| Rule ID | IF Lateral Curb Distance | AND Vehicle Speed | THEN CNN Authority `w_CNN` | Behavioral Effect |
| :--- | :--- | :--- | :--- | :--- |
| R1 | `Critical` (`< 0.55 m`) | Any | `Override` | Immediate curb-repulsion override |
| R2 | `Caution` (`0.35–1.25 m`) | `High` (`> 9.0 m/s`) | `Override` | High-speed lateral safety clamp |
| R3 | `Caution` (`0.35–1.25 m`) | `Moderate` (`4.0–11.0 m/s`) | `Blend` | Smooth proportional lane centering |
| R4 | `Caution` (`0.35–1.25 m`) | `Low` (`< 6.0 m/s`) | `Blend` | Mild corrective steering blend |
| R5 | `Safe` (`> 1.00 m`) | `High` (`> 9.0 m/s`) | `Blend` | Jitter damping at highway velocity |
| R6 | `Safe` (`> 1.00 m`) | `Moderate` (`4.0–11.0 m/s`) | `Full Trust` | High-authority DAVE-2 CNN control (`w_CNN ≈ 0.87`) |
| R7 | `Safe` (`> 1.00 m`) | `Low` (`< 6.0 m/s`) | `Full Trust` | High-authority DAVE-2 CNN control (`w_CNN ≈ 0.87`) |

Final yaw-rate command is arbitrated live in `isaac_sim_car_controller.py` (`--mode hybrid`) as `ω_final = w_CNN · ω_CNN + (1 − w_CNN) · ω_safe` (where `ω_CNN = clip(2.5 · θ_CNN, -0.50, +0.50)` and lane-normalized clearance and speed map onto the fuzzy universes while analytical lane-geometry PD control `ω_safe` steers back toward lane center). On full-scale KITTI urban turns (`v_f ≈ 13.6 m/s`) near tight curbs (`d_curb ≈ 0.45 m`), Rules R1/R2 reduce `w_CNN` to `0.1634` (reaching the `0.15` floor at `d_curb ≤ 0.25 m`); at the `1,800`-step Isaac Sim cruise speed (`v_sim = 0.60 m/s`, mapped to `v_full = 2.67 m/s` within the `Low` speed plateau), Rules R4 and R7 govern live arbitration—holding `w_CNN ≥ 0.87` on centered straightaways (`1,620` steps, including `1,524` steps at exact peak `0.8733`) and smoothly reducing `w_CNN` below `0.87` down to `0.6123` (`180` steps, overall mean `0.8584`) around curve apices—bounding lateral error within `0.2065 m` (`±0.45 m` lane bounds) and eliminating the pure-CNN left-curb collision (`x = 3.93 m`).

![Figure 7: Mamdani Neuro-Fuzzy Membership Functions and Supervisory Authority Surface](../assignment2_kitti_outputs/hybrid_neuro_fuzzy_system.png)
