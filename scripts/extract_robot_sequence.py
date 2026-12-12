"""Extract raw TRaIL-Odom measurements and numeric static extrinsics."""

from pathlib import Path
import json, csv, argparse
import numpy as np
from rosbags.highlevel import AnyReader

ap = argparse.ArgumentParser()
ap.add_argument("--sequence", required=True)
ap.add_argument("--sensor-root", type=Path, required=True)
ap.add_argument("--reference-root", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
for folder in ["lidar", "radar"]:
    (out / folder).mkdir(exist_ok=True)
records = {"lidar": [], "radar": []}
imu = []


def decode(msg):
    formats = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    dtype = np.dtype(
        {
            "names": [f.name for f in msg.fields],
            "formats": [
                (">" if msg.is_bigendian else "<") + formats[f.datatype]
                for f in msg.fields
            ],
            "offsets": [f.offset for f in msg.fields],
            "itemsize": msg.point_step,
        }
    )
    return np.ndarray(
        (msg.height, msg.width),
        dtype=dtype,
        buffer=msg.data,
        strides=(msg.row_step, msg.point_step),
    )


with AnyReader([args.sensor_root / args.sequence]) as r:
    for c, t, raw in r.messages():
        m = r.deserialize(raw, c.msgtype)
        ts = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if c.msgtype == "sensor_msgs/msg/Imu":
            w = m.angular_velocity
            a = m.linear_acceleration
            imu.append([ts, w.x, w.y, w.z, a.x, a.y, a.z])
            continue
        kind = "radar" if "radar" in c.topic else "lidar"
        a = decode(m)
        xyz = np.stack([a[k].ravel() for k in ["x", "y", "z"]], axis=1).astype(
            "float32"
        )
        i = len(records[kind])
        data = {"xyz": xyz}
        if kind == "radar":
            data["velocity"] = a["velocity"].ravel().copy()
        else:
            data["point_time"] = a["timestamp"].ravel().copy()
        path = out / kind / f"{i:06d}.npz"
        if not path.exists():
            np.savez_compressed(path, **data)
        records[kind].append([i, ts, t * 1e-9, len(xyz)])
        if kind == "lidar" and i % 500 == 0:
            print("lidar", i, flush=True)
for kind, rows in records.items():
    with (out / f"{kind}.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["frame", "timestamp", "bag_timestamp", "points"])
        w.writerows(rows)
with (out / "imu.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["timestamp", "wx", "wy", "wz", "ax", "ay", "az"])
    w.writerows(imu)
transforms = {}
with AnyReader([args.reference_root / "tf_static"]) as r:
    for c, t, raw in r.messages():
        m = r.deserialize(raw, c.msgtype)
        for x in m.transforms:
            a = x.transform.translation
            q = x.transform.rotation
            transforms[x.header.frame_id + "->" + x.child_frame_id] = {
                "parent": x.header.frame_id,
                "child": x.child_frame_id,
                "translation": [a.x, a.y, a.z],
                "quaternion_xyzw": [q.x, q.y, q.z, q.w],
            }
(out / "extrinsics.json").write_text(json.dumps(transforms, indent=2))
gt = []
with AnyReader(
    [next((args.reference_root / args.sequence).glob("*_jetson_ap20_robot.bag"))]
) as r:
    for c, t, raw in r.messages():
        m = r.deserialize(raw, c.msgtype)
        ts = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        gt.append([ts, m.point.x, m.point.y, m.point.z])
with (out / "reference_prism.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["timestamp", "x", "y", "z"])
    w.writerows(gt)
(out / "metadata.json").write_text(
    json.dumps(
        {
            "lidar_scans": len(records["lidar"]),
            "radar_scans": len(records["radar"]),
            "imu_records": len(imu),
            "reference_positions": len(gt),
            "sources": [
                "https://github.com/ChiyunNoh/TRaIL-Odom",
                "https://chiyunnoh.github.io/TRaIL-Odom/",
            ],
            "reference_frame": "prism",
            "reference_is_position_only": True,
            "point_transforms_applied": False,
        },
        indent=2,
    )
)
print("COMPLETE", flush=True)
