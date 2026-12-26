"""Run the pose-assisted temporal ground map over a sequence of frames.

Each frame is an .npz with
  xyz : (N, 3) points in the sensor / base frame
  T   : (4, 4) pose map <- base (localization or odometry)

usage:
  uv run python tools/temporal_sequence.py <frames_dir> [--config configs/low_obstacle.yaml]
         [--oneshot-interval 1] [--out labels_dir]

Prints per-frame label counts and stage timings; with --out, writes
<out>/<frame>.npz with `labels` (int8, -1/0/1), `height_above_ground` and `map_valid`.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
from pathlib import Path

import numpy as np

from travel_py.config import load_config
from travel_py.temporal import TemporalGroundSegmenter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir", type=Path)
    ap.add_argument("--config", type=Path, default=Path("configs/low_obstacle.yaml"))
    ap.add_argument("--oneshot-interval", type=int, default=None, help="override temporal.oneshot_interval")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.oneshot_interval is not None:
        cfg = dataclasses.replace(cfg, temporal=dataclasses.replace(cfg.temporal, oneshot_interval=args.oneshot_interval))
    seg = TemporalGroundSegmenter(cfg)
    files = sorted(glob.glob(str(args.frames_dir / "*.npz")))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    stage_ms: dict[str, list[float]] = {}
    for fn in files:
        d = np.load(fn)
        res = seg.process(np.asarray(d["xyz"], dtype=np.float64), d["T"])
        for k, v in res.timings.items():
            stage_ms.setdefault(k, []).append(v * 1e3)
        n = len(res.labels)
        print(f"{Path(fn).name}: oneshot={'Y' if res.ran_oneshot else '-'} "
              f"ground={np.mean(res.labels == 1):.3f} non_ground={np.mean(res.labels == 0):.3f} "
              f"unknown={np.mean(res.labels == -1):.3f} map_valid={res.map_valid.mean():.3f} "
              f"total={sum(res.timings.values()) * 1e3:.1f}ms (n={n})")
        if args.out:
            np.savez_compressed(args.out / Path(fn).name, labels=res.labels,
                                height_above_ground=res.height_above_ground.astype(np.float32),
                                map_valid=res.map_valid)
    print("median stage ms:", {k: round(float(np.median(v)), 1) for k, v in stage_ms.items()})


if __name__ == "__main__":
    main()
