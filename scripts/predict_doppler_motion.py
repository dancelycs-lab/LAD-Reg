"""Independent Doppler/gyro motion prediction; no point clouds or reference positions."""

from pathlib import Path
import json, argparse
import numpy as np, pandas as pd
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("--measurements", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
base = args.measurements
rad = pd.read_csv(base / "radar.csv")
imu = (
    pd.read_csv(base / "imu.csv").sort_values("timestamp").drop_duplicates("timestamp")
)
scans = pd.read_csv(base / "lidar.csv")
extr = json.loads((base / "extrinsics.json").read_text())


def tf(name):
    e = extr["box_base->" + name]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(e["quaternion_xyzw"]).as_matrix()
    T[:3, 3] = e["translation"]
    return T


BL = tf("livox_lidar")
BR = tf("radar")
lever = BL[:3, 3] - BR[:3, 3]


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def omega(ts):
    return np.array([np.interp(ts, imu.timestamp, imu[c]) for c in ["wx", "wy", "wz"]])


vel = []
cov = []
statuses = []
previous = np.zeros(3)
rng = np.random.default_rng(1937)
for row in rad.itertuples():
    x = np.load(base / "radar" / f"{row.frame:06d}.npz")
    xyz = x["xyz"].astype(float)
    d = x["velocity"].astype(float)
    ranges = np.linalg.norm(xyz, axis=1)
    keep = (
        np.isfinite(xyz).all(1)
        & np.isfinite(d)
        & (ranges > 1.0)
        & (ranges < 100.0)
        & (abs(d) < 15.0)
    )
    xyz = xyz[keep]
    d = d[keep]
    u = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    status = "ok"
    if len(d) < 4:
        v = previous.copy()
        C = np.eye(3) * 4.0
        status = "insufficient_radar_returns"
    else:
        best = None
        score = (-1, -np.inf)
        for _ in range(32):
            ids = rng.choice(len(d), 3, replace=False)
            if np.linalg.cond(u[ids]) > 1000:
                continue
            trial = np.linalg.solve(u[ids], -d[ids])
            r = u @ trial + d
            inliers = abs(r) < 0.15
            rank = (int(inliers.sum()), -float(np.median(abs(r))))
            if rank > score:
                best = trial
                score = rank
        v = previous.copy() if best is None else best
        for _ in range(8):
            residual = u @ v + d
            w = np.minimum(1.0, 0.075 / np.maximum(abs(residual), 1e-12))
            H = u.T @ (w[:, None] * u)
            v = np.linalg.solve(H + np.eye(3) * 1e-4, -u.T @ (w * d) + 1e-4 * previous)
        residual = u @ v + d
        scale = max(
            0.05, float(1.4826 * np.median(abs(residual - np.median(residual))))
        )
        C = np.linalg.inv(H + np.eye(3) * 1e-4) * scale**2 + np.eye(3) * 0.1**2
        if np.linalg.eigvalsh(H)[0] < 0.01:
            status = "weak_radar_direction"
    previous = v.copy()
    vel.append(v)
    cov.append(C)
    statuses.append(status)
    if row.frame % 500 == 0:
        print("radar", row.frame, flush=True)
vel = np.asarray(vel)
cov = np.asarray(cov)
rad[["vx", "vy", "vz"]] = vel
rad["status"] = statuses
rad.to_csv(out / "trail_radar_velocity.csv", index=False)
np.save(out / "trail_radar_covariance.npy", cov)
# Zero-order-hold radar observations keep the predictor causal at each timestamp.
transforms = []
covariances = []
rows = []
for i in range(1, len(scans)):
    t0 = float(scans.timestamp.iloc[i - 1])
    t1 = float(scans.timestamp.iloc[i])
    dt = t1 - t0
    ts = np.r_[
        t0, imu.timestamp[(imu.timestamp > t0) & (imu.timestamp < t1)].to_numpy(), t1
    ]
    R = np.eye(3)
    translation = np.zeros(3)
    Cv_mean = np.zeros((3, 3))
    status = "ok"
    for a, b in zip(ts[:-1], ts[1:]):
        mid = 0.5 * (a + b)
        h = b - a
        w = omega(mid)
        wl = BL[:3, :3].T @ w
        ri = np.searchsorted(rad.timestamp.to_numpy(), mid, side="right") - 1
        if ri < 0 or mid - rad.timestamp.iloc[max(ri, 0)] > 0.3:
            vr = np.zeros(3)
            Cr = np.eye(3) * 4.0
            status = "radar_unavailable"
        else:
            vr = vel[ri]
            Cr = cov[ri]
        vl = BL[:3, :3].T @ (BR[:3, :3] @ vr + np.cross(w, lever))
        Q = Rotation.from_rotvec(wl * h * 0.5).as_matrix()
        translation += R @ Q @ vl * h
        Cvl = BL[:3, :3].T @ BR[:3, :3] @ Cr @ BR[:3, :3].T @ BL[:3, :3]
        Cv_mean += (R @ Cvl @ R.T) * h / dt
        R = R @ Rotation.from_rotvec(wl * h).as_matrix()
    P = np.eye(4)
    P[:3, :3] = R
    P[:3, 3] = translation
    Cr = np.eye(3) * max(0.001**2, 0.002**2 * dt)
    J = -skew(BL[:3, :3].T @ lever) + skew(translation)
    C = np.zeros((6, 6))
    C[:3, :3] = Cr
    C[:3, 3:] = Cr @ J.T
    C[3:, :3] = J @ Cr
    C[3:, 3:] = dt**2 * Cv_mean + J @ Cr @ J.T + np.eye(3) * 0.005**2
    transforms.append(P)
    covariances.append(C)
    rows.append(
        dict(
            frame=i,
            timestamp=t1,
            dt=dt,
            status=status,
            translation_norm=np.linalg.norm(translation),
            translation_std=np.sqrt(np.trace(C[3:, 3:]) / 3),
        )
    )
np.savez_compressed(
    out / "trail_independent_prior.npz",
    transforms=np.array(transforms),
    covariances=np.array(covariances),
)
pd.DataFrame(rows).to_csv(out / "trail_prior_diagnostics.csv", index=False)
(out / "trail_prior_protocol.json").write_text(
    json.dumps(
        {
            "input_topics": [
                "/ti_mmwave/radar_scan_pcl_0",
                "/gt_box/cpt7/offline_from_novatel_logs/imu",
            ],
            "uses_lidar_or_reference": False,
            "radar_model": "radial_velocity = -unit_bearing dot sensor_velocity",
            "radar_loss": "Huber 0.075 m/s; 32 three-point RANSAC initializations; 0.15 m/s inlier threshold",
            "radar_velocity_covariance": "robust residual variance times inverse weighted normal matrix, plus (0.1 m/s)^2 isotropic floor",
            "gyro_increment_variance": "max((0.001 rad)^2, (0.002 rad/sqrt(s))^2 * dt)",
            "translation_increment_floor_m": 0.005,
            "covariance_status": "model-based assumed uncertainty; no claim of external calibration",
            "extrinsics": "provided box_base to radar/livox transforms, including angular lever-arm velocity",
        },
        indent=2,
    )
)
print("COMPLETE", len(transforms), flush=True)
