"""Isolated adapter for the existing public X-ICP equality-constraint binary."""

from pathlib import Path
import os, subprocess, tempfile
import numpy as np, yaml

ROOT = Path(
    os.environ.get(
        "LADREG_XICP_ROOT", Path(__file__).resolve().parents[1] / "third_party"
    )
)


def register(source, target, prior, distance):
    cfg = yaml.safe_load(
        (ROOT / "perfectlyconstrained_wrapper/configs/xicp_eq_con.yaml").read_text()
    )
    cfg["matcher"]["KDTreeMatcher"]["maxDist"] = float(distance)
    with tempfile.TemporaryDirectory(prefix="ladreg_xicp_") as name:
        p = Path(name)
        np.asarray(source, dtype=np.float64).tofile(p / "s.bin")
        np.asarray(target, dtype=np.float64).tofile(p / "t.bin")
        np.savetxt(p / "prior.txt", prior)
        (p / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "2",
            "LD_LIBRARY_PATH": str(ROOT / "install/perfectlyconstrained/lib")
            + ":"
            + str(Path(os.environ.get("CONDA_PREFIX", "/usr")) / "lib")
            + ":"
            + os.environ.get("LD_LIBRARY_PATH", ""),
        }
        process = subprocess.run(
            [
                str(ROOT / "build/perfectlyconstrained-wrapper/pair_register"),
                str(p / "s.bin"),
                str(p / "t.bin"),
                str(p / "prior.txt"),
                str(p / "config.yaml"),
                str(p / "out.txt"),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            env=env,
        )
        if process.returncode:
            raise RuntimeError(
                f"X-ICP return code {process.returncode}: {process.stderr[-400:]}"
            )
        T = np.array(
            [
                [float(x) for x in line.split()]
                for line in (p / "out.txt").read_text().splitlines()[:4]
            ]
        )
        if T.shape != (4, 4) or not np.isfinite(T).all():
            raise RuntimeError("Invalid X-ICP output")
        return T
