"""
CSC3034 Computational Intelligence - Assignment 2
Component: NVIDIA Isaac Sim 6.2.0 Autonomous Vehicle Closed-Loop Controller
Platform: NVIDIA Isaac Sim Standalone Python API + RTX Camera + Trained DAVE-2 CNN
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path

from isaacsim import SimulationApp

REPO_ROOT = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description="NVIDIA Isaac Sim Autonomous Vehicle CNN Controller")
parser.add_argument("--headless", action="store_true", help="Run Isaac Sim without GUI window")
parser.add_argument("--steps", type=int, default=1800, help="Number of simulation steps to run (max 1800)")
parser.add_argument("--speed", type=float, default=0.60, help="Forward vehicle speed in m/s")
parser.add_argument("--infer-interval", type=int, default=3, help="Run CNN inference every N physics steps")
parser.add_argument("--steer-gain", type=float, default=2.5, help="Angular velocity gain on CNN steering prediction")
parser.add_argument("--mode", choices=["hybrid", "cnn"], default="hybrid", help="Controller mode: hybrid (DAVE-2 CNN + Mamdani Fuzzy Supervisor) or cnn (pure DAVE-2 CNN)")
parser.add_argument("--no-follow-cam", action="store_true", help="Disable automatic chase camera tracking in GUI viewport")
parser.add_argument("--weights-npz", default=str(REPO_ROOT / "assignment2_kitti_outputs" / "kitti_cnn_weights.npz"), help="Portable CNN weights (.npz)")
parser.add_argument("--out-dir", default=str(REPO_ROOT / "assignment2_kitti_outputs"), help="Directory for captures & telemetry")
args, _ = parser.parse_known_args()

# SimulationApp must be instantiated before importing any omni.* / pxr / isaacsim.* modules
simulation_app = SimulationApp({
    "headless": args.headless,
    "width": 640,
    "height": 360,
    "renderer": "RaytracedLighting",
    "anti_aliasing": 0,
    "multi_gpu": False,
    "max_gpu_count": 1,
    "limit_cpu_threads": 4,
    "extra_args": ["--/rtx/hydra/mdlMaterialWarmup=false"],
})

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import omni
import omni.usd
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation as SciPyRotation

from isaacsim.core.experimental.objects import DomeLight
from isaacsim.core.experimental.utils import app as app_utils
from isaacsim.core.experimental.utils import stage as stage_utils
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.robot.experimental.wheeled_robots.controllers import DifferentialController
from isaacsim.robot.experimental.wheeled_robots.robots import WheeledRobot
from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera
from isaacsim.storage.native import get_assets_root_path

from cnn_numpy_inference import NumpyDave2CNN
from generate_hybrid_diagrams import mamdani_authority, membership_authority


def preprocess_frame(rgba_np: np.ndarray, width: int = 200, height: int = 66) -> np.ndarray:
    """Crops sky and hood region and normalizes RGB frame to [-1, 1] NCHW tensor."""
    rgb = rgba_np[:, :, :3].astype(np.uint8)
    h, _, _ = rgb.shape
    cropped = rgb[int(h * 0.35) : int(h * 0.90), :, :]
    pil_img = Image.fromarray(cropped).resize((width, height), Image.Resampling.BILINEAR)
    arr = (np.asarray(pil_img, dtype=np.float32) / 127.5) - 1.0
    return np.transpose(arr, (2, 0, 1))[None, ...]


# ==========================================
# Procedural OpenUSD Urban Road Builder
# ==========================================
def create_material(stage, path: str, color: tuple[float, float, float], roughness: float = 0.7):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def road_center_y(x: float) -> float:
    return 0.55 * math.sin(x / 2.2)


def road_heading_rad(x: float) -> float:
    return math.atan((0.55 / 2.2) * math.cos(x / 2.2))


def add_box(
    stage,
    prim_path: str,
    size: tuple[float, float, float],
    pos: tuple[float, float, float],
    yaw_deg: float,
    mat,
    collision: bool = False,
):
    cube = UsdGeom.Cube.Define(stage, prim_path)
    cube.GetSizeAttr().Set(1.0)
    xform = UsdGeom.Xformable(cube.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
    xform.AddRotateZOp().Set(yaw_deg)
    xform.AddScaleOp().Set(Gf.Vec3f(*size))
    UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def add_cylinder(
    stage,
    prim_path: str,
    radius: float,
    height: float,
    pos: tuple[float, float, float],
    axis: str = "Z",
    yaw_deg: float = 0.0,
    mat=None,
    collision: bool = False,
):
    cyl = UsdGeom.Cylinder.Define(stage, prim_path)
    cyl.GetRadiusAttr().Set(float(radius))
    cyl.GetHeightAttr().Set(float(height))
    cyl.GetAxisAttr().Set(axis)
    xform = UsdGeom.Xformable(cyl.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if abs(yaw_deg) > 1e-6:
        xform.AddRotateZOp().Set(yaw_deg)
    if mat is not None:
        UsdShade.MaterialBindingAPI(cyl.GetPrim()).Bind(mat)
    if collision:
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim())
    return cyl


def add_sphere(stage, prim_path: str, radius: float, pos: tuple[float, float, float], mat=None):
    sph = UsdGeom.Sphere.Define(stage, prim_path)
    sph.GetRadiusAttr().Set(float(radius))
    xform = UsdGeom.Xformable(sph.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if mat is not None:
        UsdShade.MaterialBindingAPI(sph.GetPrim()).Bind(mat)
    return sph


def build_urban_road_scene(stage, road_end_x: float = 21.5):
    """Builds a smooth 1800-step curved urban course with sidewalks, lamps, rounded trees, and start/finish gantry."""
    UsdGeom.Xform.Define(stage, "/World/Environment")
    UsdGeom.Xform.Define(stage, "/World/Materials")

    mat_grass = create_material(stage, "/World/Materials/Grass", (0.16, 0.31, 0.15), 0.9)
    mat_asphalt = create_material(stage, "/World/Materials/Asphalt", (0.11, 0.11, 0.13), 0.85)
    mat_white = create_material(stage, "/World/Materials/WhiteLine", (0.94, 0.94, 0.94), 0.5)
    mat_yellow = create_material(stage, "/World/Materials/YellowLine", (0.95, 0.78, 0.12), 0.5)
    mat_curb = create_material(stage, "/World/Materials/Curb", (0.58, 0.58, 0.62), 0.8)
    mat_sidewalk = create_material(stage, "/World/Materials/Sidewalk", (0.68, 0.69, 0.71), 0.85)
    mat_bldg_a = create_material(stage, "/World/Materials/Building", (0.60, 0.62, 0.66), 0.7)
    mat_bldg_b = create_material(stage, "/World/Materials/BuildingB", (0.52, 0.56, 0.62), 0.7)
    mat_bldg_c = create_material(stage, "/World/Materials/BuildingC", (0.67, 0.64, 0.60), 0.7)
    bldg_mats = [mat_bldg_a, mat_bldg_b, mat_bldg_c]
    mat_trunk = create_material(stage, "/World/Materials/Trunk", (0.34, 0.22, 0.14), 0.9)
    mat_leaf = create_material(stage, "/World/Materials/Leaf", (0.13, 0.45, 0.17), 0.8)
    mat_pole = create_material(stage, "/World/Materials/Pole", (0.24, 0.26, 0.30), 0.5)
    mat_lamp = create_material(stage, "/World/Materials/Lamp", (1.0, 0.95, 0.78), 0.2)
    mat_gantry = create_material(stage, "/World/Materials/Gantry", (0.92, 0.38, 0.08), 0.4)

    # Thin visual grass verge above grid at z=0 (no collision so Jetbot rolls on default_environment.usd)
    verge_len = road_end_x + 16.0
    verge_cx = (road_end_x - 2.0) * 0.5
    add_box(stage, "/World/Environment/VisualVerge", (verge_len, 20.0, 0.0008), (verge_cx, 0.0, 0.0004), 0.0, mat_grass, collision=False)

    road_w = 0.90
    seg_len = 0.36
    xs = np.arange(-1.2, road_end_x, 0.30)
    for idx, x in enumerate(xs):
        y = road_center_y(float(x))
        yaw_rad = road_heading_rad(float(x))
        yaw_deg = math.degrees(yaw_rad)
        nx, ny = -math.sin(yaw_rad), math.cos(yaw_rad)

        # Thin visual road surface flush above ground plane (no collision step for 3cm wheels)
        add_box(stage, f"/World/Environment/Road_{idx:03d}", (seg_len, road_w, 0.0014), (float(x), y, 0.0015), yaw_deg, mat_asphalt, collision=False)

        edge_off = road_w * 0.44
        add_box(
            stage,
            f"/World/Environment/LineL_{idx:03d}",
            (seg_len, 0.026, 0.0016),
            (float(x) + nx * edge_off, y + ny * edge_off, 0.0028),
            yaw_deg,
            mat_white,
            collision=False,
        )
        add_box(
            stage,
            f"/World/Environment/LineR_{idx:03d}",
            (seg_len, 0.026, 0.0016),
            (float(x) - nx * edge_off, y - ny * edge_off, 0.0028),
            yaw_deg,
            mat_white,
            collision=False,
        )

        if idx % 2 == 0:
            add_box(
                stage,
                f"/World/Environment/Center_{idx:03d}",
                (0.20, 0.025, 0.0018),
                (float(x), y, 0.0030),
                yaw_deg,
                mat_yellow,
                collision=False,
            )

        # Concrete outer curbs with physics collision + pedestrian sidewalks outside curbs
        curb_off = road_w * 0.54
        add_box(
            stage,
            f"/World/Environment/CurbL_{idx:03d}",
            (seg_len, 0.04, 0.035),
            (float(x) + nx * curb_off, y + ny * curb_off, 0.0175),
            yaw_deg,
            mat_curb,
            collision=True,
        )
        add_box(
            stage,
            f"/World/Environment/CurbR_{idx:03d}",
            (seg_len, 0.04, 0.035),
            (float(x) - nx * curb_off, y - ny * curb_off, 0.0175),
            yaw_deg,
            mat_curb,
            collision=True,
        )

        sw_off = road_w * 0.5 + 0.20
        add_box(
            stage,
            f"/World/Environment/SidewalkL_{idx:03d}",
            (seg_len, 0.32, 0.008),
            (float(x) + nx * sw_off, y + ny * sw_off, 0.004),
            yaw_deg,
            mat_sidewalk,
            collision=False,
        )
        add_box(
            stage,
            f"/World/Environment/SidewalkR_{idx:03d}",
            (seg_len, 0.32, 0.008),
            (float(x) - nx * sw_off, y - ny * sw_off, 0.004),
            yaw_deg,
            mat_sidewalk,
            collision=False,
        )

        # Alternating urban buildings along both sidewalks
        if idx % 5 == 2:
            b_off = road_w * 0.5 + 1.10
            b_h = 0.85 + 0.25 * (idx % 3)
            b_mat_l = bldg_mats[idx % len(bldg_mats)]
            b_mat_r = bldg_mats[(idx + 1) % len(bldg_mats)]
            add_box(
                stage,
                f"/World/Environment/BldgL_{idx:03d}",
                (0.72, 0.58, b_h),
                (float(x) + nx * b_off, y + ny * b_off, b_h * 0.5),
                yaw_deg,
                b_mat_l,
                collision=False,
            )
            add_box(
                stage,
                f"/World/Environment/BldgR_{idx:03d}",
                (0.72, 0.58, b_h),
                (float(x) - nx * b_off, y - ny * b_off, b_h * 0.5),
                yaw_deg,
                b_mat_r,
                collision=False,
            )

        # Rounded cylinder+sphere roadside trees
        if idx % 4 == 1:
            t_off = road_w * 0.5 + 0.62
            for side, sign in [("L", 1.0), ("R", -1.0)]:
                tx, ty = float(x) + sign * nx * t_off, y + sign * ny * t_off
                add_cylinder(stage, f"/World/Environment/TreeTrunk{side}_{idx:03d}", 0.032, 0.34, (tx, ty, 0.17), axis="Z", mat=mat_trunk)
                add_sphere(stage, f"/World/Environment/TreeTop{side}_{idx:03d}", 0.19, (tx, ty, 0.46), mat=mat_leaf)

        # Roadside streetlamps with overhanging warm LED heads
        if idx % 6 == 3:
            l_off = road_w * 0.5 + 0.38
            side, sign = ("L", 1.0) if (idx // 6) % 2 == 0 else ("R", -1.0)
            lx, ly = float(x) + sign * nx * l_off, y + sign * ny * l_off
            ax, ay = float(x) + sign * nx * (l_off - 0.10), y + sign * ny * (l_off - 0.10)
            bx, by = float(x) + sign * nx * (l_off - 0.16), y + sign * ny * (l_off - 0.16)
            add_cylinder(stage, f"/World/Environment/LampPole{side}_{idx:03d}", 0.014, 0.62, (lx, ly, 0.31), axis="Z", mat=mat_pole)
            add_box(stage, f"/World/Environment/LampArm{side}_{idx:03d}", (0.020, 0.20, 0.018), (ax, ay, 0.61), yaw_deg, mat_pole, collision=False)
            add_box(stage, f"/World/Environment/LampBulb{side}_{idx:03d}", (0.045, 0.070, 0.016), (bx, by, 0.595), yaw_deg, mat_lamp, collision=False)

    # Start line stripe at x = 0.0
    sy = road_center_y(0.0)
    syaw_deg = math.degrees(road_heading_rad(0.0))
    add_box(stage, "/World/Environment/StartLine", (0.10, road_w * 0.86, 0.0020), (0.0, sy, 0.0032), syaw_deg, mat_white, collision=False)

    # Overhead Finish Gantry and Finish Line scaled to the course extent (default x = 17.0 m)
    fx = min(17.0, road_end_x - 2.0)
    fy = road_center_y(fx)
    fyaw = road_heading_rad(fx)
    fyaw_deg = math.degrees(fyaw)
    fnx, fny = -math.sin(fyaw), math.cos(fyaw)
    g_off = road_w * 0.5 + 0.42
    add_box(stage, "/World/Environment/FinishLine", (0.12, road_w * 0.86, 0.0020), (fx, fy, 0.0032), fyaw_deg, mat_white, collision=False)
    add_cylinder(stage, "/World/Environment/FinishPillarL", 0.025, 0.68, (fx + fnx * g_off, fy + fny * g_off, 0.34), axis="Z", mat=mat_pole)
    add_cylinder(stage, "/World/Environment/FinishPillarR", 0.025, 0.68, (fx - fnx * g_off, fy - fny * g_off, 0.34), axis="Z", mat=mat_pole)
    add_box(stage, "/World/Environment/FinishGantryBeam", (0.10, road_w + 0.92, 0.09), (fx, fy, 0.68), fyaw_deg, mat_gantry, collision=False)

    dome = DomeLight("/World/DomeLight")
    dome.set_intensities(950)
    sun = UsdLux.DistantLight.Define(stage, "/World/SunLight")
    sun.CreateIntensityAttr(2400.0)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 25.0, 20.0))


def build_visual_vehicle(stage):
    """Creates a detailed multi-part autonomous test sedan USD model synced to physics pose."""
    root = UsdGeom.Xform.Define(stage, "/World/VisualVehicle")
    xform = UsdGeom.Xformable(root.GetPrim())
    translate_op = xform.AddTranslateOp()
    rotate_op = xform.AddRotateZOp()

    mat_body = create_material(stage, "/World/Materials/CarBody", (0.08, 0.38, 0.86), 0.25)
    mat_bumper = create_material(stage, "/World/Materials/CarBumper", (0.16, 0.18, 0.22), 0.6)
    mat_cabin = create_material(stage, "/World/Materials/CarCabin", (0.08, 0.12, 0.18), 0.15)
    mat_wheel = create_material(stage, "/World/Materials/CarWheel", (0.06, 0.06, 0.07), 0.85)
    mat_rim = create_material(stage, "/World/Materials/CarRim", (0.76, 0.78, 0.82), 0.3)
    mat_sensor = create_material(stage, "/World/Materials/CarSensor", (0.95, 0.45, 0.10), 0.35)
    mat_headlight = create_material(stage, "/World/Materials/CarHeadlight", (1.0, 0.98, 0.86), 0.15)
    mat_taillight = create_material(stage, "/World/Materials/CarTaillight", (0.90, 0.10, 0.10), 0.2)

    # Lower body, bumpers, tinted greenhouse cabin, roof panel
    add_box(stage, "/World/VisualVehicle/ChassisBody", (0.30, 0.155, 0.044), (0.0, 0.0, 0.044), 0.0, mat_body, collision=False)
    add_box(stage, "/World/VisualVehicle/BumperFront", (0.024, 0.158, 0.026), (0.152, 0.0, 0.032), 0.0, mat_bumper, collision=False)
    add_box(stage, "/World/VisualVehicle/BumperRear", (0.024, 0.158, 0.026), (-0.152, 0.0, 0.032), 0.0, mat_bumper, collision=False)
    add_box(stage, "/World/VisualVehicle/Cabin", (0.15, 0.132, 0.044), (-0.015, 0.0, 0.086), 0.0, mat_cabin, collision=False)
    add_box(stage, "/World/VisualVehicle/RoofPanel", (0.11, 0.126, 0.010), (-0.020, 0.0, 0.110), 0.0, mat_body, collision=False)

    # Headlights & taillights
    for side, sy in [("L", 0.052), ("R", -0.052)]:
        add_box(stage, f"/World/VisualVehicle/Headlight{side}", (0.012, 0.026, 0.014), (0.156, sy, 0.048), 0.0, mat_headlight, collision=False)
        add_box(stage, f"/World/VisualVehicle/Taillight{side}", (0.012, 0.028, 0.014), (-0.156, sy, 0.048), 0.0, mat_taillight, collision=False)

    # Roof sensor mount bar, LiDAR turret, and dashcam pod
    add_box(stage, "/World/VisualVehicle/SensorBar", (0.030, 0.080, 0.010), (0.010, 0.0, 0.118), 0.0, mat_bumper, collision=False)
    add_cylinder(stage, "/World/VisualVehicle/LidarTurret", 0.026, 0.024, (0.010, 0.0, 0.134), axis="Z", mat=mat_sensor)
    add_box(stage, "/World/VisualVehicle/DashcamPod", (0.020, 0.055, 0.014), (0.055, 0.0, 0.114), 0.0, mat_bumper, collision=False)

    # 4 round cylindrical tires + metallic alloy rims along local Y axle
    for w_name, wx, wy in [
        ("WheelFL", 0.092, 0.082),
        ("WheelFR", 0.092, -0.082),
        ("WheelRL", -0.092, 0.082),
        ("WheelRR", -0.092, -0.082),
    ]:
        add_cylinder(stage, f"/World/VisualVehicle/{w_name}", 0.032, 0.024, (wx, wy, 0.032), axis="Y", mat=mat_wheel)
        add_cylinder(stage, f"/World/VisualVehicle/{w_name}Rim", 0.018, 0.026, (wx, wy, 0.032), axis="Y", mat=mat_rim)

    return translate_op, rotate_op


def find_chassis_prim(stage, root_path: str = "/World/AutonomousVehicle"):
    """Finds the non-spinning chassis prim under the articulated vehicle root."""
    root_prim = stage.GetPrimAtPath(root_path)
    if root_prim and root_prim.IsValid():
        for prim in Usd.PrimRange(root_prim):
            if "chassis" in prim.GetName().lower():
                return prim
    return root_prim


def get_chassis_pose(xform_cache: UsdGeom.XformCache, chassis_prim) -> tuple[float, float, float, float]:
    """Extracts translation and invariant horizontal heading yaw from the axle Y-axis."""
    mat = xform_cache.GetLocalToWorldTransform(chassis_prim)
    trans = mat.ExtractTranslation()
    # Jetbot chassis local +Y is the wheel-axle lateral axis, invariant to forward pitch rotation
    lat = mat.TransformDir(Gf.Vec3d(0.0, 1.0, 0.0))
    fwd = Gf.Cross(lat, Gf.Vec3d(0.0, 0.0, 1.0)).GetNormalized()
    yaw = math.atan2(float(fwd[1]), float(fwd[0]))
    return float(trans[0]), float(trans[1]), float(trans[2]), yaw


def look_at_quat_wxyz(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    """Computes exact wxyz USD camera-to-world quaternion looking from eye toward target (+Z up)."""
    f = np.array([target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]], dtype=np.float64)
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    u /= np.linalg.norm(u)
    q_xyzw = SciPyRotation.from_matrix(np.column_stack([r, u, -f])).as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float32)


def main():
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_utils.set_stage_up_axis("Z")
    stage_utils.set_stage_units(meters_per_unit=1.0)

    assets_root = get_assets_root_path()
    if assets_root is None:
        raise RuntimeError("Isaac Sim assets root path not available.")

    # Load default physics ground environment first for clean wheel traction
    stage_utils.add_reference_to_stage(
        usd_path=assets_root + "/Isaac/Environments/Grid/default_environment.usd",
        path="/World/ground",
    )

    stage = omni.usd.get_context().get_stage()
    run_steps = min(max(1, int(args.steps)), 1800)
    if int(args.steps) > 1800:
        print(f"[INFO] Clamping --steps {args.steps} to max course limit 1800.", flush=True)
    road_end_x = float(max(21.5, math.ceil((run_steps / 60.0) * float(args.speed) + 4.5)))
    build_urban_road_scene(stage, road_end_x=road_end_x)
    car_trans_op, car_rot_op = build_visual_vehicle(stage)

    init_yaw = road_heading_rad(0.0)
    init_quat_wxyz = [math.cos(init_yaw * 0.5), 0.0, 0.0, math.sin(init_yaw * 0.5)]
    robot_usd = assets_root + "/Isaac/Robots_Multiphysics/NVIDIA/Jetbot/jetbot.usda"
    vehicle = WheeledRobot(
        paths="/World/AutonomousVehicle",
        wheel_dof_names=["left_wheel_joint", "right_wheel_joint"],
        usd_path=robot_usd,
        positions=[0.0, road_center_y(0.0), 0.05],
        orientations=init_quat_wxyz,
    )
    controller = DifferentialController(wheel_radius=0.03, wheel_base=0.1125)

    # Wide-angle dashcam mounted cleanly in front of the sedan bumper
    cam_init_eye = (0.18 * math.cos(init_yaw), road_center_y(0.0) + 0.18 * math.sin(init_yaw), 0.135)
    cam_init_tgt = (1.8 * math.cos(init_yaw), road_center_y(0.0) + 1.8 * math.sin(init_yaw), 0.04)
    cam_tick_rate = 60.0 / max(1, int(args.infer_interval))
    front_cam = RtxCamera(
        "/World/FrontBumperCamera",
        tick_rate=cam_tick_rate,
        translations=np.array(cam_init_eye, dtype=np.float32),
        orientations=look_at_quat_wxyz(cam_init_eye, cam_init_tgt),
    )
    front_cam.camera.set_apertures(horizontal_apertures=20.955, vertical_apertures=13.97)
    front_cam.camera.set_focal_lengths(12.0)
    front_cam.camera.set_clipping_ranges(0.03, 200.0)
    front_sensor = CameraSensor(front_cam, resolution=(320, 480), annotators=["rgb"])

    if not os.path.exists(args.weights_npz):
        raise FileNotFoundError(f"Missing weights file: {args.weights_npz}")
    cnn_model = NumpyDave2CNN(args.weights_npz)
    print(f"[INFO] Loaded trained KITTI CNN weights from {args.weights_npz}", flush=True)

    SimulationManager.setup_simulation(dt=1.0 / 60.0, device="cpu")
    physics_scene = SimulationManager.get_physics_scenes()[0]
    physics_scene.set_enabled_gpu_dynamics(False)

    app_utils.play()
    app_utils.update_app(steps=12)
    vehicle.set_dof_max_velocities([40.0, 40.0])

    chassis_prim = find_chassis_prim(stage, "/World/AutonomousVehicle")
    print(f"[INFO] Tracking chassis prim: {chassis_prim.GetPath()}", flush=True)
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

    w_univ = np.linspace(0.0, 1.0, 101)
    w_mfs = membership_authority(w_univ)
    road_half_w = 0.45
    geom_scale = 2.0 / road_half_w  # Maps 0.45 m Jetbot half-lane -> 2.0 m full-scale urban half-lane

    viewport_mgr = None
    viewport_warned = False
    if not args.headless and not args.no_follow_cam:
        try:
            from isaacsim.core.rendering_manager import ViewportManager

            viewport_mgr = ViewportManager
        except Exception as exc:
            print(f"[WARN] GUI chase camera unavailable ({exc}); continuing without viewport tracking.", flush=True)
            viewport_mgr = None

    telemetry_rows = []
    saved_front = False
    forward_speed = float(args.speed)
    pred_steering = 0.0

    print(
        f"[INFO] Running NVIDIA Isaac Sim closed-loop driving simulation "
        f"(mode={args.mode}, steps={run_steps}, speed={forward_speed:.2f} m/s, infer_interval={args.infer_interval}, road_end_x={road_end_x:.1f} m)...",
        flush=True,
    )
    for step in range(run_steps):
        xform_cache.Clear()
        vx, vy, vz, yaw = get_chassis_pose(xform_cache, chassis_prim)
        car_trans_op.Set(Gf.Vec3d(vx, vy, 0.0))
        car_rot_op.Set(math.degrees(yaw))

        eye_pt = (vx + 0.18 * math.cos(yaw), vy + 0.18 * math.sin(yaw), max(0.135, vz + 0.098))
        tgt_pt = (vx + 1.8 * math.cos(yaw), vy + 1.8 * math.sin(yaw), 0.04)
        front_cam.set_world_poses(
            positions=np.array(eye_pt, dtype=np.float32),
            orientations=look_at_quat_wxyz(eye_pt, tgt_pt),
        )

        if viewport_mgr is not None and step % 2 == 0:
            try:
                vp_cam = viewport_mgr.get_camera()
                if vp_cam is not None:
                    viewport_mgr.set_camera_view(
                        vp_cam,
                        eye=[vx - 1.15 * math.cos(yaw), vy - 1.15 * math.sin(yaw), 0.52],
                        target=[vx + 0.70 * math.cos(yaw), vy + 0.70 * math.sin(yaw), 0.08],
                    )
            except Exception as exc:
                if not viewport_warned:
                    print(f"[WARN] Chase camera update skipped ({exc}).", flush=True)
                    viewport_warned = True

        simulation_app.update()

        if step % max(1, args.infer_interval) == 0:
            rgb_data, _ = front_sensor.get_data("rgb")
            if rgb_data is not None:
                rgb_np = rgb_data.numpy()
                inp = preprocess_frame(rgb_np)
                pred_steering = cnn_model.predict(inp)
                if step >= 45 and not saved_front:
                    Image.fromarray(rgb_np[:, :, :3].astype(np.uint8)).save(out_dir / "isaac_sim_front_camera.png")
                    saved_front = True

        # Compute signed cross-track error (m) and wrapped heading error (rad) against road centerline
        road_yaw = road_heading_rad(vx)
        lat_err = (vy - road_center_y(vx)) * math.cos(road_yaw)
        yaw_err = math.atan2(math.sin(road_yaw - yaw), math.cos(road_yaw - yaw))
        # Convert DAVE-2 CNN steering angle prediction (rad) into bounded yaw-rate command (rad/s)
        omega_cnn = float(np.clip(pred_steering * float(args.steer_gain), -0.50, 0.50))

        if args.mode == "hybrid":
            # Map scaled Jetbot curb clearance and cruise speed onto the full-scale Mamdani fuzzy universes
            curb_clearance_sim = max(0.0, road_half_w - abs(lat_err))
            d_full = float(np.clip(curb_clearance_sim * geom_scale, 0.0, 2.0))
            v_full = float(np.clip(forward_speed * geom_scale, 0.0, 15.0))
            w_cnn = mamdani_authority(d_full, v_full, w_univ, w_mfs)
            # Analytical PD lane-centering fallback blended smoothly via Mamdani authority weight w_CNN
            omega_safe = float(np.clip(2.2 * yaw_err - 4.0 * lat_err, -1.2, 1.2))
            steering_cmd = float(np.clip(w_cnn * omega_cnn + (1.0 - w_cnn) * omega_safe, -1.2, 1.2))
        else:
            # Pure-CNN ablation mode (no fuzzy safety supervision)
            w_cnn = 1.0
            steering_cmd = omega_cnn

        wheel_cmds = controller.forward([forward_speed, steering_cmd])
        vehicle.apply_wheel_actions(wheel_cmds)

        raw_w = wheel_cmds.joint_velocities if hasattr(wheel_cmds, "joint_velocities") else wheel_cmds
        w_vals = raw_w.numpy().flatten() if hasattr(raw_w, "numpy") else np.asarray(raw_w).flatten()
        telemetry_rows.append({
            "step": step,
            "time_s": step / 60.0,
            "pos_x": vx,
            "pos_y": vy,
            "road_center_y": road_center_y(vx),
            "lat_err_m": lat_err,
            "yaw_rad": yaw,
            "cnn_raw_steering_rad": pred_steering,
            "fuzzy_w_cnn": w_cnn,
            "applied_angular_cmd": steering_cmd,
            "wheel_left_rad_s": float(w_vals[0]),
            "wheel_right_rad_s": float(w_vals[1]),
        })

        if step % 60 == 0:
            print(
                f"  Step [{step:04d}/{run_steps:04d}] Pos=({vx:+.3f}, {vy:+.3f}) Yaw={yaw:+.3f} rad | "
                f"Lat={lat_err:+.3f}m w_CNN={w_cnn:.2f} | CNN={pred_steering:+.5f} rad | Wheels=({w_vals[0]:.2f}, {w_vals[1]:.2f})",
                flush=True,
            )

    vehicle.apply_wheel_actions(controller.forward([0.0, 0.0]))

    # Capture elevated chase overview screenshot showing autonomous sedan on the road
    xform_cache.Clear()
    vx, vy, _, yaw = get_chassis_pose(xform_cache, chassis_prim)
    car_trans_op.Set(Gf.Vec3d(vx, vy, 0.0))
    car_rot_op.Set(math.degrees(yaw))
    ov_eye = (
        vx - 0.95 * math.cos(yaw) - 0.24 * math.sin(yaw),
        vy - 0.95 * math.sin(yaw) + 0.24 * math.cos(yaw),
        0.46,
    )
    ov_tgt = (vx + 0.18 * math.cos(yaw), vy + 0.18 * math.sin(yaw), 0.05)
    front_cam.set_world_poses(
        positions=np.array(ov_eye, dtype=np.float32),
        orientations=look_at_quat_wxyz(ov_eye, ov_tgt),
    )
    for _ in range(15):
        simulation_app.update()
    ov_data, _ = front_sensor.get_data("rgb")
    if ov_data is not None:
        Image.fromarray(ov_data.numpy()[:, :, :3].astype(np.uint8)).save(out_dir / "isaac_sim_overview.png")

    app_utils.stop()

    csv_path = out_dir / "isaac_sim_telemetry.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(telemetry_rows[0].keys()))
        writer.writeheader()
        writer.writerows(telemetry_rows)

    times = [r["time_s"] for r in telemetry_rows]
    xs = [r["pos_x"] for r in telemetry_rows]
    ys = [r["pos_y"] for r in telemetry_rows]
    steers = [r["cnn_raw_steering_rad"] for r in telemetry_rows]
    w_cnns = [r["fuzzy_w_cnn"] for r in telemetry_rows]
    applied_cmds = [r["applied_angular_cmd"] for r in telemetry_rows]
    wl = [r["wheel_left_rad_s"] for r in telemetry_rows]
    wr = [r["wheel_right_rad_s"] for r in telemetry_rows]

    # Compute road centerline and ±0.45 m lane edges across traversed x range
    x_min, x_max = min(xs) - 0.1, max(xs) + 0.2
    road_xs = np.linspace(x_min, x_max, 120)
    center_ys = [road_center_y(float(rx)) for rx in road_xs]
    left_edge_x, left_edge_y, right_edge_x, right_edge_y = [], [], [], []
    for rx, ry in zip(road_xs, center_ys):
        h = road_heading_rad(float(rx))
        nx, ny = -math.sin(h), math.cos(h)
        left_edge_x.append(rx + 0.45 * nx)
        left_edge_y.append(ry + 0.45 * ny)
        right_edge_x.append(rx - 0.45 * nx)
        right_edge_y.append(ry - 0.45 * ny)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(left_edge_x, left_edge_y, color="#7f7f7f", linestyle="-", linewidth=1.2, label="Road Edges (±0.45 m)")
    axes[0].plot(right_edge_x, right_edge_y, color="#7f7f7f", linestyle="-", linewidth=1.2)
    axes[0].plot(road_xs, center_ys, "k--", label="Road Centerline", linewidth=1.6)
    axes[0].plot(xs, ys, color="#1f77b4", label="Vehicle Trajectory (Isaac Sim)", linewidth=2.4)
    axes[0].set_title("Isaac Sim Autonomous Vehicle Trajectory", fontweight="bold")
    axes[0].set_xlabel("World X Position (m)")
    axes[0].set_ylabel("World Y Position (m)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(times, steers, color="#d62728", label="CNN Raw Steering (rad)", linewidth=1.5)
    axes[1].plot(times, applied_cmds, color="#1f77b4", linestyle="--", label="Applied Yaw Cmd (rad/s)", linewidth=1.4, alpha=0.85)
    axes[1].set_xlabel("Simulation Time (s)")
    axes[1].set_ylabel("Steering / Angular Cmd", color="#1f77b4")
    axes[1].grid(alpha=0.3)
    if args.mode == "hybrid":
        ax_w = axes[1].twinx()
        ax_w.plot(times, w_cnns, color="#2ca02c", linewidth=1.8, label="Fuzzy Weight w_CNN")
        ax_w.set_ylabel("Mamdani Authority w_CNN", color="#2ca02c")
        ax_w.set_ylim(0.0, 1.05)
        l1, lb1 = axes[1].get_legend_handles_labels()
        l2, lb2 = ax_w.get_legend_handles_labels()
        axes[1].legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=7.5)
        axes[1].set_title("CNN Steering & Live Mamdani Arbitration", fontweight="bold")
    else:
        axes[1].legend(loc="lower right", fontsize=8)
        axes[1].set_title("Pure CNN Steering & Yaw Command", fontweight="bold")

    axes[2].plot(times, wl, color="#2ca02c", linestyle="-", label="Left Wheel (rad/s)", linewidth=1.5)
    axes[2].plot(times, wr, color="#9467bd", linestyle="--", label="Right Wheel (rad/s)", linewidth=1.5)
    axes[2].set_title("Differential Wheel Actuation", fontweight="bold")
    axes[2].set_xlabel("Simulation Time (s)")
    axes[2].set_ylabel("Wheel Velocity (rad/s)")
    axes[2].grid(alpha=0.3)
    axes[2].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "isaac_sim_telemetry.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SUCCESS] Isaac Sim telemetry & screenshots saved to {out_dir}", flush=True)

    simulation_app.close()


if __name__ == "__main__":
    main()
