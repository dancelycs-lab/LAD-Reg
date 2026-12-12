"""Command-line point-cloud alignment."""

import argparse
import json
from pathlib import Path
import numpy as np
import open3d as o3d
from . import align


def read_points(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            return data["xyz"]
    return np.asarray(o3d.io.read_point_cloud(str(path)).points)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "prior", "covariance", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--preset", choices=["indoor", "robot"], default="robot")
    parser.add_argument("--voxel", type=float, default=None)
    parser.add_argument("--distance", type=float, default=None)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--block-width", type=float, default=None)
    parser.add_argument(
        "--mode",
        choices=[
            "proposed",
            "unadjusted",
            "single_scale",
            "map",
            "geometry",
            "robust_map",
            "gaussian_score",
            "orientation_balance",
        ],
        default="proposed",
    )
    args = parser.parse_args()
    result = align(
        read_points(args.source),
        read_points(args.target),
        np.load(args.prior, allow_pickle=False),
        np.load(args.covariance, allow_pickle=False),
        voxel_size=args.voxel,
        maximum_correspondence_distance=args.distance,
        residual_scale=args.sigma,
        max_iterations=args.iterations,
        block_width=args.block_width,
        mode=args.mode,
        preset=args.preset,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        transformation=result.transformation,
        aligned_source=result.aligned_source,
        status=result.status,
        used_prior_fallback=result.used_prior_fallback,
    )
    output.with_suffix(".json").write_text(json.dumps(result.diagnostics, indent=2))
    print(
        json.dumps(
            {
                "output": str(output),
                "status": result.status,
                "used_prior_fallback": result.used_prior_fallback,
            }
        )
    )


if __name__ == "__main__":
    main()
