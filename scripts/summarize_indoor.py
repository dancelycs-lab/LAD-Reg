"""Summarize a complete matched indoor evaluation without removing failed solves."""

from pathlib import Path
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", type=Path, required=True)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
d = pd.concat(
    [pd.read_csv(f) for f in sorted(args.results.glob("complete_3dmatch_[0-9]*.csv"))],
    ignore_index=True,
)
assert not d.duplicated(["scene", "position", "regime", "method"]).any()
assert np.isfinite(d[["rte", "rre"]]).all().all()
protocol = json.loads((args.results / "complete_3dmatch_protocol.json").read_text())
if protocol.get("max_pairs") is not None:
    raise ValueError("Installation-check samples are not complete benchmark results")
expected_pairs = {"all": 1623, "non_design": 1543, "factorial": 128}[protocol["population"]]
assert set(d.method) == set(protocol["methods"]), "Missing method results"
assert set(d.regime) == set(protocol["regimes"]), "Missing prediction conditions"
counts = d.groupby(["regime", "method"]).size()
assert counts.eq(expected_pairs).all(), counts
reference = None
for _, g in d.groupby(["regime", "method"]):
    keys = set(map(tuple, g[["scene", "position"]].to_numpy()))
    if reference is None:
        reference = keys
    else:
        assert keys == reference

d["success"] = (d.rte < 0.1) & (d.rre < 5)
d.to_csv(args.output / "all_trials.csv", index=False)
s = d.groupby(["regime", "method"]).agg(
    pairs=("rte", "size"),
    mean_rte_m=("rte", "mean"),
    median_rte_m=("rte", "median"),
    p95_rte_m=("rte", lambda x: x.quantile(0.95)),
    mean_rre_deg=("rre", "mean"),
    success_rate=("success", "mean"),
    fallbacks=("status", lambda x: int(x.astype(str).str.startswith("prior_fallback").sum())),
)
s.to_csv(args.output / "summary.csv")
print(s.to_string())
