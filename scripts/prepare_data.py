"""Build canonical FD001 CSVs and the separately labelled synthetic replay."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import math
import random
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NASA_ARCHIVE = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
MIRROR = "https://raw.githubusercontent.com/edwardzjl/CMAPSSData/master/"
HASHES = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
DEMO_SENSORS = ["temperature_c", "vibration_mm_s", "power_kw", "pressure_bar"]


def source_files(local: Path | None = None) -> dict[str, bytes]:
    if local:
        files = {name: (local / name).read_bytes() for name in HASHES}
    else:
        try:
            with urllib.request.urlopen(NASA_ARCHIVE, timeout=35) as response:
                outer_data = response.read(25_000_000)
            with zipfile.ZipFile(io.BytesIO(outer_data)) as outer:
                inner_name = next(k for k in outer.namelist() if k.endswith("/CMAPSSData.zip"))
                with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
                    files = {name: inner.read(name) for name in HASHES}
        except (OSError, KeyError, StopIteration, zipfile.BadZipFile):
            files = {}
            for name in HASHES:
                with urllib.request.urlopen(MIRROR + name, timeout=45) as response:
                    files[name] = response.read(6_000_000)
    for name, content in files.items():
        if hashlib.sha256(content).hexdigest() != HASHES[name]:
            raise ValueError(f"Source checksum mismatch for {name}")
    return files


def prepare_fd001(dest: Path, local: Path | None) -> None:
    files = source_files(local)
    targets = [int(i) for i in files["RUL_FD001.txt"].split()]
    header = ["unit_id", "cycle", *[f"setting_{i}" for i in range(1, 4)],
              *[f"sensor_{i}" for i in range(1, 22)], "rul"]
    for split, prefix in (("train", "TR"), ("test", "FD")):
        readings = [row.split() for row in files[f"{split}_FD001.txt"].decode().splitlines() if row.strip()]
        last_cycle = {int(row[0]): int(row[1]) for row in readings}
        with tempfile.NamedTemporaryFile("w", dir=dest, newline="", delete=False) as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            for row in readings:
                unit, cycle = map(int, row[:2])
                rul = last_cycle[unit] - cycle + (targets[unit - 1] if split == "test" else 0)
                writer.writerow([f"{prefix}-{unit:03d}", cycle, *row[2:], rul])
        prepared = Path(handle.name)
        prepared.chmod(0o644)
        prepared.replace(dest / f"fd001_{split}.csv")


def prepare_demo(dest: Path, seed: int = 7068) -> None:
    """Known coupling changes. No equipment failures or RUL labels are synthesized."""
    rng = random.Random(seed)
    with (dest / "demo.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["unit_id", "cycle", *DEMO_SENSORS, "split", "event", "reference_cycle"])
        for split, prefix, count in (("train", "REF", 8), ("calibration", "CAL", 3), ("replay", "DEMO", 4)):
            for unit in range(1, count + 1):
                phase = rng.uniform(0, 2 * math.pi)
                start, end = {1: (129, 192), 2: (84, 153), 3: (150, 192)}.get(unit, (0, 0))
                for cycle in range(1, 193):
                    load = 0.95 * math.sin(cycle / 6 + phase) + 0.45 * math.sin(cycle / 19 + phase)
                    disturbance = 0.025 * rng.gauss(0, 1)
                    event = split == "replay" and start <= cycle <= end
                    vibration_load = -load if event else load
                    channels = [62 + 3.5 * (load + disturbance) + rng.gauss(0, .14),
                                2.4 + .41 * vibration_load + rng.gauss(0, .028),
                                44 + 4.7 * load + rng.gauss(0, .24),
                                5.1 - .33 * load + rng.gauss(0, .025)]
                    writer.writerow([f"{prefix}-{unit:03d}", cycle, *[round(x, 5) for x in channels],
                                     split, int(event), end if event else ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Directory with the three original FD001 files")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--demo-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.demo_only:
        prepare_fd001(args.output_dir, args.source_dir)
    prepare_demo(args.output_dir)
