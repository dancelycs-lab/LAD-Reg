#!/usr/bin/env python3
"""Generate the industrial mobile-robot RTX-LiDAR sequence."""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", default="outputs/isaac_sim/capture")
args = parser.parse_args()
OUT = Path(args.output).expanduser().resolve()
SCANS = OUT / "frames"
OUT.mkdir(parents=True, exist_ok=True)
SCANS.mkdir(exist_ok=True)

from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "width": 1280,
        "height": 720,
        "renderer": "RaytracedLighting",
    }
)

import cv2
import numpy as np
import omni.kit.commands
import omni.kit.viewport.utility
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from pxr import Gf, UsdGeom, UsdLux

stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
stage.SetMetadata("metersPerUnit", 1.0)

COL = {
    "floor": (0.055, 0.065, 0.082),
    "wall": (0.20, 0.24, 0.30),
    "steel": (0.16, 0.23, 0.32),
    "orange": (0.95, 0.31, 0.06),
    "blue": (0.02, 0.38, 0.92),
    "cyan": (0.00, 0.85, 0.95),
    "yellow": (1.0, 0.70, 0.04),
    "white": (0.82, 0.88, 0.94),
    "crate": (0.48, 0.24, 0.08),
    "green": (0.05, 0.62, 0.35),
}


def cube(path, pos, scale, color):
    p = UsdGeom.Cube.Define(stage, path)
    p.CreateSizeAttr(1.0)
    p.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    p.AddScaleOp().Set(Gf.Vec3d(*map(float, scale)))
    p.CreateDisplayColorAttr([color])
    return p


def cylinder(path, pos, radius, height, color, rot=(90, 0, 0)):
    p = UsdGeom.Cylinder.Define(stage, path)
    p.CreateRadiusAttr(radius)
    p.CreateHeightAttr(height)
    p.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    p.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot)))
    p.CreateDisplayColorAttr([color])
    return p


# A 66 m route containing rich, parallel-plane, and sparse geometry.
cube("/World/Floor", (18, 0, -0.10), (72, 24, 0.20), COL["floor"])
cube("/World/WallNorth", (18, 12, 3), (72, 0.25, 6), COL["wall"])
cube("/World/WallSouth", (18, -12, 3), (72, 0.25, 6), COL["wall"])
for x in np.arange(-16, 54, 4):
    cube(
        f"/World/Lane/L{int(x+20)}", (x, -1.55, 0.025), (2.0, 0.08, 0.05), COL["white"]
    )
    cube(f"/World/Lane/R{int(x+20)}", (x, 1.55, 0.025), (2.0, 0.08, 0.05), COL["white"])

# Structured warehouse, x < 6 m: asymmetric racks, crates, columns, and cross walls.
for i, x in enumerate(np.arange(-14, 6, 2.8)):
    for side in (-1, 1):
        sn = "m" if side < 0 else "p"
        y = side * (4.1 + 0.45 * (i % 2))
        cube(
            f"/World/Rich/R{i}_{sn}/PostA",
            (x - 0.85, y, 1.6),
            (0.12, 0.12, 3.2),
            COL["orange"],
        )
        cube(
            f"/World/Rich/R{i}_{sn}/PostB",
            (x + 0.85, y, 1.6),
            (0.12, 0.12, 3.2),
            COL["orange"],
        )
        for j, z in enumerate((0.55, 1.55, 2.55)):
            cube(
                f"/World/Rich/R{i}_{sn}/Shelf{j}",
                (x, y, z),
                (2.0, 1.15, 0.10),
                COL["steel"],
            )
        cube(
            f"/World/Rich/R{i}_{sn}/Crate",
            (x + 0.28 * (-1) ** i, y - 0.08 * side, 1.0),
            (1.05, 0.8, 0.75),
            COL["crate"],
        )
for i, (x, y) in enumerate(((-10, 7.0), (-4, -7.1), (2, 7.4))):
    cylinder(f"/World/Rich/Column{i}", (x, y, 2.0), 0.42, 4.0, COL["green"], (0, 0, 0))

# Long corridor, 6 <= x < 35 m: floor plus two long parallel walls.
for side in (-1, 1):
    sn = "m" if side < 0 else "p"
    y = side * 3.25
    cube(f"/World/Corridor/Wall{sn}", (20.5, y, 1.6), (29.0, 0.18, 3.2), COL["wall"])
    # Low-contrast sparse seam markers retain realism without removing degeneracy.
    for j, x in enumerate((8.0, 16.0, 25.0, 33.0)):
        cube(
            f"/World/Corridor/Seam{j}_{sn}",
            (x, y - side * 0.11, 1.5),
            (0.08, 0.035, 2.5),
            COL["cyan"],
        )

# Sparse open zone, x >= 35 m.
for i, (x, y) in enumerate(((36, 6.8), (43, -6.5), (50, 7.2))):
    cylinder(
        f"/World/Sparse/Pillar{i}", (x, y, 2.0), 0.40, 4.0, COL["green"], (0, 0, 0)
    )
for i, (x, y) in enumerate(((38, 2.8), (45, -3.0), (52, 2.5))):
    cube(f"/World/Sparse/Barrier{i}", (x, y, 0.45), (1.2, 0.24, 0.9), COL["orange"])

# Vehicle body. The LiDAR is mounted 1.8 m above the vehicle frame.
rover = UsdGeom.Xform.Define(stage, "/World/Rover")
move = rover.AddTranslateOp()
yaw_op = rover.AddRotateZOp()
cube("/World/Rover/Body", (0, 0, 0.55), (1.8, 1.15, 0.45), COL["blue"])
cube("/World/Rover/Deck", (0, 0, 0.93), (1.15, 0.85, 0.18), COL["steel"])
for i, (x, y) in enumerate(
    ((-0.65, -0.72), (-0.65, 0.72), (0.65, -0.72), (0.65, 0.72))
):
    cylinder(
        f"/World/Rover/Wheel{i}",
        (x, y, 0.38),
        0.30,
        0.28,
        (0.025, 0.028, 0.035),
    )
cylinder("/World/Rover/Mast", (0, 0, 1.38), 0.055, 0.72, COL["white"], (0, 0, 0))

sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(2600)
sun.CreateAngleAttr(0.55)
sun.AddRotateXYZOp().Set(Gf.Vec3f(38, -28, -30))
dome = UsdLux.DomeLight.Define(stage, "/World/Ambient")
dome.CreateIntensityAttr(520)
dome.CreateColorAttr((0.48, 0.60, 0.82))
for i, x in enumerate((-10, 2, 14, 26, 38, 50)):
    light = UsdLux.RectLight.Define(stage, f"/World/Lights/L{i}")
    light.CreateIntensityAttr(8500)
    light.CreateWidthAttr(5)
    light.CreateHeightAttr(1.0)
    light.AddTranslateOp().Set(Gf.Vec3d(float(x), 0, 5.5))


def trajectory_pose(k, n=45):
    a = k / (n - 1)
    x = -13.0 + 66.0 * a
    y = 0.36 * math.sin(2 * math.pi * a)
    if 0.28 < a < 0.74:
        y += 0.10 * math.sin(8 * math.pi * a)
    curve_slope = 0.36 * 2 * math.pi * math.cos(2 * math.pi * a)
    if 0.28 < a < 0.74:
        curve_slope += 0.10 * 8 * math.pi * math.cos(8 * math.pi * a)
    dydx = curve_slope / 66.0
    return x, y, math.degrees(math.atan(dydx))


def pose_matrix(x, y, yaw_deg):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, y, 1.8]
    return T


ok, sensor = omni.kit.commands.execute(
    "IsaacSensorCreateRtxLidar",
    path="/World/RTXLiDAR",
    parent=None,
    translation=Gf.Vec3d(0.0, 0.0, 1.8),
    orientation=Gf.Quatd(1.0, 0.0, 0.0, 0.0),
    config="OS1",
    variant="OS1_REV6_32ch10hz1024res",
    **{"omni:sensor:Core:outputFrameOfReference": "WORLD"},
)
if not ok:
    raise RuntimeError("Failed to create RTX LiDAR")
sensor_translate = sensor.GetAttribute("xformOp:translate")
sensor_orient = sensor.GetAttribute("xformOp:orient")
if not sensor_translate.IsValid() or not sensor_orient.IsValid():
    raise RuntimeError("RTX LiDAR does not expose expected xform operations")
render_product = rep.create.render_product(
    sensor.GetPath(),
    [32, 32],
    name="IndustrialRTXLiDAR",
    render_vars=["GenericModelOutput", "RtxSensorMetadata"],
)
annotator = rep.AnnotatorRegistry.get_annotator("IsaacCreateRTXLidarScanBuffer")
annotator.initialize(outputDistance=True, outputAzimuth=True, outputElevation=True)
annotator.attach([render_product.path])
timeline = omni.timeline.get_timeline_interface()
timeline.play()

# Sensor acquisition begins after scene acceleration structures and the RTX
# measurement stream have reached a steady state.
warmup_counts = []
for _ in range(100):
    app.update()
    packet = annotator.get_data()
    if packet and "data" in packet:
        warmup_counts.append(int(packet["data"].shape[0]))
        if sum(c > 5000 for c in warmup_counts) >= 2:
            break
if sum(c > 5000 for c in warmup_counts) < 2:
    raise RuntimeError(f"RTX LiDAR warmup failed; observed counts={warmup_counts}")

rng = np.random.default_rng(20260923)
pose_rows = []
scan_counts = []
for k in range(45):
    x, y, yaw = trajectory_pose(k)
    move.Set(Gf.Vec3d(x, y, 0))
    yaw_op.Set(yaw)
    sensor_translate.Set(Gf.Vec3d(x, y, 1.8))
    half_yaw = math.radians(yaw) / 2
    sensor_orient.Set(Gf.Quatd(math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)))
    full_scans = []
    # Use the second complete revolution after each pose update to avoid transition samples.
    for _ in range(40):
        app.update()
        packet = annotator.get_data()
        if packet and "data" in packet and packet["data"].shape[0] > 5000:
            full_scans.append(np.asarray(packet["data"], dtype=np.float64).copy())
            if len(full_scans) == 2:
                break
    if len(full_scans) < 2:
        raise RuntimeError(f"Frame {k}: only {len(full_scans)} full LiDAR scans")
    world = full_scans[-1]
    T = pose_matrix(x, y, yaw)
    local = (world - T[:3, 3]) @ T[:3, :3]
    ranges = np.linalg.norm(local, axis=1)
    local = local[(ranges >= 1.0) & (ranges <= 50.0)]
    # Radial measurement noise follows the 1-cm protocol standard deviation.
    ranges = np.linalg.norm(local, axis=1)
    local += (local / np.maximum(ranges[:, None], 1e-9)) * rng.normal(
        0.0, 0.01, (len(local), 1)
    )
    np.savez_compressed(SCANS / f"{k:06d}.npz", xyz=local.astype(np.float32))
    qz = math.sin(math.radians(yaw) / 2)
    qw = math.cos(math.radians(yaw) / 2)
    pose_rows.append((k, k / 10.0, x, y, 0.0, 0.0, 0.0, qz, qw))
    scan_counts.append(int(len(local)))
    print(f"scan {k:02d}/44: {len(local):5d} points at x={x:6.2f} m", flush=True)

timeline.stop()
with (OUT / "poses.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(("frame", "time_s", "x", "y", "z", "qx", "qy", "qz", "qw"))
    writer.writerows(pose_rows)

stage.GetRootLayer().Export(str(OUT / "industrial_rtx_lidar_scene.usda"))

# Capture unobstructed scene views without application panels.
viewport = omni.kit.viewport.utility.get_active_viewport()
for name, k, eye_offset, look_offset in (
    ("warehouse", 8, (-8.5, -11.0, 6.2), (5.0, 0.0, 1.0)),
    ("corridor", 25, (-8.0, -9.0, 5.2), (6.0, 0.0, 1.0)),
    ("sparse", 39, (-9.0, -12.0, 6.5), (5.0, 0.0, 1.0)),
):
    x, y, yaw = trajectory_pose(k)
    move.Set(Gf.Vec3d(x, y, 0))
    yaw_op.Set(yaw)
    set_camera_view(
        np.array([x + eye_offset[0], y + eye_offset[1], eye_offset[2]]),
        np.array([x + look_offset[0], y + look_offset[1], look_offset[2]]),
        viewport_api=viewport,
    )
    for _ in range(10):
        app.update()
    path = OUT / f"scene_{name}.png"
    omni.kit.viewport.utility.capture_viewport_to_file(viewport, str(path))
    for _ in range(40):
        app.update()
        if path.exists() and path.stat().st_size > 1000:
            break

meta = {
    "simulator": "NVIDIA Isaac Sim 5.1.0",
    "renderer": "RaytracedLighting",
    "sensor": "Ouster OS1 Rev6 32-channel",
    "sensor_profile": "OS1_REV6_32ch10hz1024res",
    "output_frame": (
        "sensor-local (converted from RTX WORLD returns using saved ground-truth pose)"
    ),
    "range_m": [1.0, 50.0],
    "added_radial_noise_std_m": 0.01,
    "rate_hz": 10,
    "scans": 45,
    "registration_pairs": 44,
    "mean_points_per_scan": float(np.mean(scan_counts)),
    "min_points_per_scan": int(np.min(scan_counts)),
    "max_points_per_scan": int(np.max(scan_counts)),
    "zones": {
        "structured_warehouse_x_m": [-13, 6],
        "parallel_wall_corridor_x_m": [6, 35],
        "sparse_open_x_m": [35, 53],
    },
    "seed": 20260923,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(OUT / "metadata.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2), flush=True)
annotator.detach()
render_product.destroy()
app.close()
