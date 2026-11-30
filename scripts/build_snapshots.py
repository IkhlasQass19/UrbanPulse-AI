"""Create the overview cache by scoring each bundled replay using its fitted models."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from urbanpulse.service import BUILTINS, artifact_dir, compute_snapshot, replay


def main():
    for dataset_id in BUILTINS:
        directory = artifact_dir(dataset_id, "bundled")
        result = compute_snapshot(replay(dataset_id), directory)
        (directory / "fleet.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False))
        print(f"{dataset_id}: {len(result['equipment'])} scored units and {len(result['alerts'])} alert transitions.")


if __name__ == "__main__":
    main()
