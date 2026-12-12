"""Aggregate complete public robot sequences and plot position errors."""

from pathlib import Path
import argparse
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--results-root", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
sequences = ["BikeTunnel1", "BikeTunnel2", "Park1", "Park2", "Airfield1", "Airfield2"]
frames = []
for sequence in sequences:
    frames.append(
        pd.read_csv(args.results_root / sequence / "trail_summary.csv").assign(
            sequence=sequence
        )
    )
data = pd.concat(frames, ignore_index=True)
data.to_csv(args.output / "robot_summary.csv", index=False)
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.1), layout="constrained")
for axis, metric, title in zip(
    axes,
    ["ate_rmse_m", "displacement_10s_rmse_m"],
    ["Trajectory ATE", "10-s displacement"],
):
    for method, label, color in [
        ("prior", "Prior", ".5"),
        ("vgicp", "VGICP", "#CC79A7"),
        ("joint_map", "Joint MAP", "#0072B2"),
        ("ladreg", "LAD-Reg", "#D55E00"),
    ]:
        values = (
            data[data.method == method].set_index("sequence").loc[sequences, metric]
        )
        axis.plot(range(6), values, "o-", ms=2, lw=1, label=label, color=color)
    axis.set_xticks(range(6), ["B1", "B2", "P1", "P2", "A1", "A2"], fontsize=7)
    axis.set_title(title, fontsize=8)
    axis.set_ylabel("RMSE (m)")
    axis.grid(alpha=0.2)
axes[0].legend(loc="upper right", fontsize=5.7, handlelength=1)
fig.savefig(args.output / "robot_errors.pdf")
print(data.groupby("method")["ate_rmse_m"].mean().sort_values().to_string())
