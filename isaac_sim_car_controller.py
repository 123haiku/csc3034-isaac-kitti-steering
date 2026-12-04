"""
CSC3034 Computational Intelligence - Assignment 2
Component: NVIDIA Isaac Sim Autonomous Vehicle Controller
Platform: NVIDIA Isaac Sim Standalone Python API
Task: Camera Viewport Capture -> Neural Network Inference -> Ackermann Wheel Steering
"""

import os
import sys
import numpy as np

# Run this using Isaac Sim's bundled Python interpreter:
# Windows: .\python.bat isaac_sim_car_controller.py
# Linux:   ./python.sh isaac_sim_car_controller.py

try:
    from isaacsim import SimulationApp
    CONFIG = {"renderer": "RayTracedLighting", "headless": False}
    simulation_app = SimulationApp(CONFIG)
except ImportError:
    print("[INFO] Isaac Sim SimulationApp module not detected in system Python.")
    print("Execute this script using the Isaac Sim Python launcher.")
    simulation_app = None

import torch
import torch.nn as nn
from PIL import Image

class NvidiaEndToEndCNN(nn.Module):
    def __init__(self):
        super(NvidiaEndToEndCNN, self).__init__()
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
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 1 * 18, 100),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(100, 50),
            nn.ELU(),
            nn.Linear(50, 10),
            nn.ELU(),
            nn.Linear(10, 1)
        )

    def forward(self, x):
        features = self.conv_layers(x)
        features = features.reshape(features.size(0), -1)
        return self.fc_layers(features)

def preprocess_viewport_frame(raw_rgba_array, height=66, width=200):
    """
    Crops upper sky and vehicle hood, resizes to 66x200, and normalizes to [-1, 1]
    """
    rgb = raw_rgba_array[:, :, :3]
    h, w, _ = rgb.shape
    cropped = rgb[int(h * 0.35):int(h * 0.90), :, :]
    img = Image.fromarray(cropped).resize((width, height), Image.Resampling.BILINEAR)
    norm_arr = (np.array(img, dtype=np.float32) / 127.5) - 1.0
    tensor = torch.tensor(norm_arr).permute(2, 0, 1).unsqueeze(0)
    return tensor

def run_autonomous_navigation():
    if simulation_app is None:
        return

    import omni
    from omni.isaac.core import World
    from omni.isaac.sensor import Camera
    from omni.isaac.wheeled_robots.robots import WheeledRobot
    from omni.isaac.wheeled_robots.controllers.ackermann_controller import AckermannController
    from omni.isaac.core.utils.nucleus import get_assets_root_path

    # Initialize World
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # Load Trained PyTorch Model
    model_path = os.path.join("assignment2_kitti_outputs", "kitti_cnn_steering.pth")
    model = NvidiaEndToEndCNN()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        print(f"[SUCCESS] Loaded trained CNN model weights from {model_path}")
    else:
        print("[WARNING] Weights file not found. Running with baseline initial weights.")
    model.eval()

    # Spawn Vehicle Asset
    assets_root = get_assets_root_path()
    car_usd = assets_root + "/Isaac/Robots/Carter/carter_v1.usd"
    
    vehicle = world.scene.add(
        WheeledRobot(
            prim_path="/World/AutonomousVehicle",
            name="kitti_agent",
            wheel_dof_names=["left_wheel", "right_wheel"],
            create_robot=True,
            usd_path=car_usd,
            position=np.array([0.0, 0.0, 0.2]),
        )
    )

    # Attach Front Bumper Camera
    camera = Camera(
        prim_path="/World/AutonomousVehicle/FrontCamera",
        name="front_camera",
        frequency=30,
        resolution=(320, 240),
        position=np.array([0.4, 0.0, 0.4]),
        orientation=np.array([1.0, 0.0, 0.0, 0.0])
    )
    camera.initialize()

    world.reset()
    target_forward_speed = 3.0  # m/s (~11 km/h)
    
    print("[INFO] Starting closed-loop visual inference driving loop...")
    step = 0
    while simulation_app.is_running() and step < 1200:
        world.step(render=True)
        if world.is_playing():
            # Grab live RGB viewport from vehicle camera
            rgba_frame = camera.get_rgba()
            if rgba_frame is not None and rgba_frame.size > 0:
                input_tensor = preprocess_viewport_frame(rgba_frame)
                with torch.no_grad():
                    predicted_steering = model(input_tensor).item()

                # Clamp steering angle [-0.6 rad, 0.6 rad]
                steering_angle_rad = np.clip(predicted_steering, -0.6, 0.6)

                # Command differential drive approximation of Ackermann steering
                wheel_radius = 0.12
                wheel_base = 0.53
                v_left = (target_forward_speed - (steering_angle_rad * wheel_base / 2.0)) / wheel_radius
                v_right = (target_forward_speed + (steering_angle_rad * wheel_base / 2.0)) / wheel_radius

                vehicle.set_joint_velocities(np.array([v_left, v_right]))

                if step % 60 == 0:
                    print(f"Step [{step:04d}] Steering Angle: {steering_angle_rad:+.4f} rad | Speed: {target_forward_speed:.1f} m/s")
            step += 1

    simulation_app.close()

if __name__ == "__main__":
    run_autonomous_navigation()
