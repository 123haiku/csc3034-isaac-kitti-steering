"""
CSC3034 Computational Intelligence - Assignment 2
Component: Isaac Sim Mobile Robot Controller with Trained Neural Network
Platform: NVIDIA Isaac Sim (Python Standalone API)
"""

import sys
import os
import numpy as np

# Note: Run this script with Isaac Sim's Python environment:
# ./python.sh isaac_sim_robot_controller.py (Linux) or .\python.bat isaac_sim_robot_controller.py (Windows)

try:
    from isaacsim import SimulationApp
    CONFIG = {"renderer": "RayTracedLighting", "headless": False}
    simulation_app = SimulationApp(CONFIG)
except ImportError:
    print("[INFO] Isaac Sim SimulationApp module not detected in system Python.")
    print("Run this using Isaac Sim python.bat / python.sh environment.")
    simulation_app = None

import torch
import torch.nn as nn

class RobotNavigationMLP(nn.Module):
    def __init__(self, input_dim=24, num_classes=4):
        super(RobotNavigationMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        return self.net(x)

def run_simulation():
    if simulation_app is None:
        return

    import omni
    from omni.isaac.core import World
    from omni.isaac.wheeled_robots.robots import WheeledRobot
    from omni.isaac.wheeled_robots.controllers.differential_controller import DifferentialController
    from omni.isaac.core.utils.nucleus import get_assets_root_path

    # Load trained weights and scaler
    weights_path = os.path.join("assignment2_outputs", "best_robot_mlp.pth")
    scaler_mean_path = os.path.join("assignment2_outputs", "scaler_mean.npy")
    scaler_scale_path = os.path.join("assignment2_outputs", "scaler_scale.npy")

    model = RobotNavigationMLP(input_dim=24, num_classes=4)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()

    scaler_mean = np.load(scaler_mean_path)
    scaler_scale = np.load(scaler_scale_path)

    # Initialize World
    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # Load Carter / Turtlebot Wheeled Robot asset
    assets_root = get_assets_root_path()
    robot_asset_path = assets_root + "/Isaac/Robots/Carter/carter_v1.usd"
    
    robot = world.scene.add(
        WheeledRobot(
            prim_path="/World/Carter",
            name="carter_robot",
            wheel_dof_names=["left_wheel", "right_wheel"],
            create_robot=True,
            usd_path=robot_asset_path,
            position=np.array([0.0, 0.0, 0.2]),
        )
    )

    controller = DifferentialController(name="diff_controller", wheel_radius=0.12, wheel_base=0.53)
    world.reset()

    # Action velocity mappings (linear_speed, angular_speed)
    ACTION_MAP = {
        0: (0.5, 0.0),    # Move-Forward
        1: (0.3, -0.4),   # Slight-Right-Turn
        2: (0.1, -0.9),   # Sharp-Right-Turn
        3: (0.3, 0.4),    # Slight-Left-Turn
    }

    print("Running Isaac Sim simulation loop driven by Neural Network...")
    step_count = 0
    while simulation_app.is_running() and step_count < 1000:
        world.step(render=True)
        if world.is_playing():
            # In live run, replace with simulated sensor readings from Isaac Sim ultrasonic/lidar prim
            simulated_sensor_raw = np.random.uniform(0.5, 2.5, size=(1, 24))
            
            # Normalize with trained scaler
            norm_input = (simulated_sensor_raw - scaler_mean) / scaler_scale
            tensor_in = torch.tensor(norm_input, dtype=torch.float32)

            with torch.no_grad():
                logits = model(tensor_in)
                pred_action = torch.argmax(logits, dim=1).item()

            linear_v, angular_v = ACTION_MAP.get(pred_action, (0.0, 0.0))
            wheel_actions = controller.forward(command=[linear_v, angular_v])
            robot.apply_wheel_actions(wheel_actions)
            step_count += 1

    simulation_app.close()

if __name__ == "__main__":
    run_simulation()
