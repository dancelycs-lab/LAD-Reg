"""Summarize controlled-registration and runtime experiment records."""

import argparse
from pathlib import Path

import pandas as pd


BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controlled-trials", type=Path)
    parser.add_argument("--runtime-measurements", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.controlled_trials is None and args.runtime_measurements is None:
        args.controlled_trials = BENCHMARKS / "controlled.csv"
        args.runtime_measurements = BENCHMARKS / "timing.csv"
    args.output.mkdir(parents=True, exist_ok=True)
    if args.controlled_trials:
        d = pd.read_csv(args.controlled_trials)
        keys = ["regime", "method", "scene", "crop_quantile", "noise_sigma"]
        counts = d.groupby(["regime", "method"]).size()
        if len(counts) != 9 or not counts.eq(32).all() or d.duplicated(keys).any():
            raise ValueError("Expected 288 controlled outcomes, 32 per method and condition.")
        d["success"] = (d.rte < 0.10) & (d.rre < 5)
        d.groupby(["regime", "method"]).agg(
            n=("rte", "size"), mean_rte_cm=("rte", lambda r: 100*r.mean()),
            mean_rre_deg=("rre", "mean"), successes=("success", "sum"),
        ).to_csv(args.output / "controlled_summary.csv")
    if args.runtime_measurements:
        d = pd.read_csv(args.runtime_measurements)
        keys = ["dataset", "method", "case"]
        groups = d.groupby(keys).seconds
        if d.duplicated(keys + ["repeat"]).any() or not groups.count().eq(3).all():
            raise ValueError("Expected three distinct timing repetitions per case.")
        medians = groups.median()
        medians.groupby(["dataset", "method"]).agg(
            cases="size", median_s="median", mean_s="mean", p95_s=lambda x: x.quantile(.95),
        ).to_csv(args.output / "runtime_summary.csv")


if __name__ == "__main__":
    main()
