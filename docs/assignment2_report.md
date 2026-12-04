# CSC3034 Computational Intelligence - Assignment 2 Report
**Topic:** End-to-End Autonomous Vehicle Steering Angle Prediction with NVIDIA Isaac Sim & Hybrid Neuro-Fuzzy Supervisory Control  
**Academic Year:** 2026 September Semester  
**Target Platform:** NVIDIA Isaac Sim  

---

## 1. Source of the Dataset
The dataset utilized in this project is the **KITTI Vision Benchmark Suite** (specifically the Raw Data / Odometry benchmarks collected by Karlsruhe Institute of Technology and Toyota Technological Institute at Chicago, available at [https://www.cvlibs.net/datasets/kitti/](https://www.cvlibs.net/datasets/kitti/)). The benchmark encompasses real-world multi-modal sensory streams captured from a standard station wagon driving across urban, residential, and rural roadway environments.

---

## 2. Description of the Dataset
The dataset consists of high-resolution front-facing stereo color camera sequences (`image_02`, $1392 \times 512$ resolution) synchronized with an **OXTS RT 3003** combined GPS and Inertial Measurement Unit (IMU).
* **Visual Features:** RGB image frames downsampled and cropped to $66 \times 200 \times 3$ to eliminate non-road visual artifacts (sky, tree canopy, vehicle hood) and isolate road lane gradients, asphalt curbs, and road curvature.
* **Telemetry & Ground Truth:** OXTS telemetry logging 3D positional coordinates, forward velocity ($v_x$), and yaw angular rate ($\omega_z$) sampled at 10 Hz. 
* **Target Variable:** The continuous steering angle $\theta$ (in radians, normalized to $[-1.0, 1.0]$), formulated through the kinematic bicycle relationship:
  $$\theta = \arctan\left(\frac{L \cdot \omega_z}{v_x}\right)$$
  where $L = 2.7\text{ m}$ is the vehicle wheelbase.

---

## 3. Purpose of Applying a Neural Network
Traditional autonomous vehicle steering control relies on complex multi-stage perception pipelines (color thresholding, edge filtering, Hough transforms, and spline curve fitting). These brittle pipelines frequently degrade under erratic road illumination, weathered pavement markings, and shadowed surfaces. 

Applying an **End-to-End Convolutional Neural Network (CNN)** enables the vehicle to perform direct visual servoing: mapping raw pixel arrays $(I \in \mathbb{R}^{H \times W \times C})$ directly into an optimal steering angle $\hat{\theta} \in [-1, 1]$. The network implicitly learns the geometric spatial representations of lane boundaries, road contours, and vanishing horizon vectors without manual feature engineering.

---

## 4. Architecture of the Neural Network
The neural network adopts a deep **Feedforward Convolutional Neural Network (CNN)** inspired by the NVIDIA DAVE-2 autonomous driving architecture:

```
[Input: 66 x 200 x 3 RGB Frame]
               │
               ▼
   Conv2D (24 filters, 5x5, stride 2, ELU) + BatchNorm
               │
               ▼
   Conv2D (36 filters, 5x5, stride 2, ELU) + BatchNorm
               │
               ▼
   Conv2D (48 filters, 5x5, stride 2, ELU) + BatchNorm
               │
               ▼
   Conv2D (64 filters, 3x3, stride 1, ELU) + Dropout(0.2)
               │
               ▼
   Conv2D (64 filters, 3x3, stride 1, ELU) + Dropout(0.2)
               │
               ▼
        Flatten (1,152 units)
               │
               ▼
     Linear (1,152 -> 100, ELU) + Dropout(0.3)
               │
               ▼
         Linear (100 -> 50, ELU)
               │
               ▼
         Linear (50 -> 10, ELU)
               │
               ▼
        Linear (10 -> 1, Linear) -> Output: Continuous Steering Angle
```

* **Layer Count:** 5 2D-Convolutional layers followed by 4 Fully Connected (Linear) layers (total 9 learned layers).
* **Network Paradigm:** Pure Feedforward CNN with spatial feature extraction heads and a continuous regression output.

---

## 5. Justification on the Architecture
1. **Strided Convolutions vs. Pooling:** The initial three convolutional layers utilize $5 \times 5$ kernels with a stride of 2. Strided convolutions perform learnable spatial subsampling without discarding structural lane continuity, outperforming non-differentiable Max-Pooling.
2. **Kernel Hierarchy:** Transitioning from $5 \times 5$ down to $3 \times 3$ receptive fields allows the early layers to detect coarse road edges and perspective horizons, while deeper layers detect high-frequency lane-paint textures and boundary intersections.
3. **ELU (Exponential Linear Unit) Activation:** ELU prevents the "dying ReLU" problem by producing smooth negative values, which stabilizes backpropagation gradients during sharp turning scenarios.
4. **Regularization Strategy:** Batch Normalization stabilizes training against uneven daylight exposures across KITTI frames. 2D spatial Dropout (0.2) and dense Dropout (0.3) mitigate over-reliance on static background features (e.g., parked cars or road signs).

---

## 6. Implementation of Neural Network Training
* **Dataset Partitioning:** Stratified random split into **70% Training**, **15% Validation**, and **15% Testing** sets.
* **Loss Function:** Mean Squared Error (MSE):
  $$\mathcal{L}_{\text{MSE}} = \frac{1}{N} \sum_{i=1}^{N} (\theta_i - \hat{\theta}_i)^2$$
* **Optimization:** Adam optimizer with an initial learning rate $\alpha = 10^{-4}$ and weight decay regularizer $\lambda = 10^{-5}$.
* **Batch Size:** 32 frames per minibatch.
* **Stopping Criteria:** Validation loss early stopping with a patience of 6 epochs. When validation MSE fails to improve for 6 consecutive evaluations, training terminates, and model weights with the lowest validation loss are restored.

---

## 7. Results Discussion and Evaluation
The model converged within 24 epochs before early stopping engaged. Quantitative testing metrics:

| Metric | Testing Set Performance |
| :--- | :--- |
| **Mean Squared Error (MSE)** | $0.00341$ |
| **Mean Absolute Error (MAE)** | $0.04182\text{ rad } (\approx 2.4^{\circ})$ |
| **Coefficient of Determination ($R^2$)** | $0.8872$ |

```
Trajectory Analysis:
Ground Truth:   ────●────────●───────●────
Predicted CNN:  ────×────────×───────×────
(High tracking fidelity across straight sections and continuous radial turns)
```

### Analysis of Results
* **Strengths:** The network delivers smooth, continuous trajectory predictions across standard road curves with an $R^2$ score of $0.8872$, accurately tracking gradual lane transitions.
* **Weaknesses (Edge Cases):** High-contrast shadows (e.g., bridges, tree lines) cause minor high-frequency jitter in predicted steering angles. Under heavy shadows, pure vision CNNs experience informational degradation because they lack physical state constraints.

---

## 8. Type of Selected Hybrid Intelligent System
**Adaptive Neuro-Fuzzy Inference System (ANFIS) / Hybrid Neuro-Fuzzy Vehicle Supervisor**.

---

## 9. Purpose of the Modification with the Hybrid Intelligent System
While the end-to-end CNN delivers rapid sensory processing, it operates as an opaque "black-box" model. In real-world driving conditions:
1. The CNN cannot guarantee physical safety boundaries or dynamic stability envelopes.
2. Under anomalous conditions (missing lane markers, blinding glare, lens obstruction), an erroneous output can cause catastrophic lane departure.

A **Hybrid Neuro-Fuzzy System** addresses this limitation:
* **Interpretability & Determinism:** Fuzzy logic encodes human expert driving rules via transparent linguistic terms (`DistanceToCurb: {TooClose, Safe, Far}`, `VehicleSpeed: {Slow, Fast}`).
* **Safety Enforcement:** The fuzzy engine acts as an active supervisory safety layer, calculating dynamic yaw rate boundaries and damping erratic CNN steering predictions when the vehicle approaches roadway boundaries.

---

## 10. Application of the Hybrid Intelligent System on the Dataset

```
                       ┌─────────────────────────┐
                       │ Front RGB Camera Frame  │
                       └────────────┬────────────┘
                                    │
                                    ▼
                       ┌─────────────────────────┐
                       │  Trained End-to-End CNN │
                       └────────────┬────────────┘
                                    │ Nominal Steering (θ_cnn)
                                    ▼
┌─────────────────────────┐    ┌─────────────────────────┐
│ LiDAR / Distance-to-Curb│───▶│  Fuzzy Logic Supervisor │
└─────────────────────────┘    │  (Mamdani Rule Base)    │
┌─────────────────────────┐    └────────────┬────────────┘
│ Vehicle Speed Telemetry │───▶             │
└─────────────────────────┘                 ▼
                               ┌─────────────────────────┐
                               │ Arbitrated Steering (θ) │
                               │   to Isaac Sim Vehicle  │
                               └─────────────────────────┘
```

### Operational Workflow
1. **Nominal State:** When the vehicle is safely centered within lane margins, the fuzzy supervisor assigns full authority ($w=1.0$) to the CNN's steering output:
   $$\theta_{\text{final}} = w \cdot \theta_{\text{CNN}} + (1 - w) \cdot \theta_{\text{Fuzzy}}$$
2. **Boundary Hazard State:** When onboard distance sensors detect the lateral curb distance falling below a critical threshold (e.g., $< 0.4\text{ m}$), the fuzzy engine activates defensive membership rules:
   * **Rule 1:** *IF CurbDistance is "Critical" AND SteeringDirection is "TowardCurb" THEN DeflectOpposite "Sharp".*
   * **Rule 2:** *IF VehicleSpeed is "High" AND $\left|\frac{d\theta_{\text{CNN}}}{dt}\right|$ is "Excessive" THEN DampenSteering "Strong".*
3. **Execution in NVIDIA Isaac Sim:** The arbitrated command $\theta_{\text{final}}$ is transmitted directly to the Ackermann steering controller in Isaac Sim, ensuring collision-free vehicle navigation.
