#!/usr/bin/env python3
"""Train the supervised benchmark or synthetic replay using the local project data."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from urbanpulse.models import fit_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fd001", "demo"], default="fd001")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--failure-window", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.dataset == "fd001":
        frame = pd.read_csv(root / "data/fd001_train.csv")
        test = pd.read_csv(root / "data/fd001_test.csv")
        sensors = [c for c in frame if c.startswith("sensor_")]
    else:
        replay = pd.read_csv(root / "data/demo.csv")
        frame, test = replay[replay.split == "train"], replay[replay.split == "replay"]
        sensors = ["temperature_c", "vibration_mm_s", "power_kw", "pressure_bar"]
    destination = args.artifact_dir or root / "artifacts" / args.dataset / "bundled"
    result = fit_models(frame, sensors, destination, failure_window=args.failure_window,
                        test_frame=test, epochs=args.epochs, trials=args.trials, seed=args.seed)
    for task, winner in result["selected"].items():
        entry = next(row for row in result["tasks"][task] if row["model"] == winner)
        print(f"{task}: {winner} — { {k: v for k, v in entry['metrics'].items() if isinstance(v, (int, float))} }")
    print(f"Saved {result['version']} to {destination}")


if __name__ == "__main__":
    main()
