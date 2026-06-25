"""Export a capacity-limited inspection queue from a saved fleet response."""

import argparse
import csv
import json
from pathlib import Path


def inspection_queue(equipment, capacity):
    scored = [unit for unit in equipment if unit["failure_probability"] is not None]
    ranked = sorted(scored, key=lambda unit: (-unit["failure_probability"], unit["id"]))
    return ranked[:capacity]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fleet", type=Path, help="JSON response containing the equipment list")
    parser.add_argument("output", type=Path, help="Destination CSV file")
    parser.add_argument("--capacity", required=True, type=int, help="Available inspection slots")
    args = parser.parse_args()
    if args.capacity < 0:
        parser.error("--capacity must be nonnegative")

    fleet = json.loads(args.fleet.read_text(encoding="utf-8"))
    queue = inspection_queue(fleet["equipment"], args.capacity)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        fields = ["rank", "unit_id", "cycle", "failure_probability", "model_version"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for rank, unit in enumerate(queue, start=1):
            writer.writerow({
                "rank": rank,
                "unit_id": unit["id"],
                "cycle": unit["cycle"],
                "failure_probability": unit["failure_probability"],
                "model_version": fleet.get("version"),
            })


if __name__ == "__main__":
    main()
