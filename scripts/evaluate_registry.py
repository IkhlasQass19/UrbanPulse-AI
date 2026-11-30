#!/usr/bin/env python3
"""Regenerate the supervised evaluation report and example SHAP charts from trained artifacts."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from urbanpulse.models import load_models, predict_fleet, predict_unit


def fmt(value):
    return f"{value:.3f}" if value is not None else "—"


def render_explanation(bundle, test, destination):
    fleet = predict_fleet(bundle, test)
    unit = max(fleet, key=lambda k: fleet[k]["failure_probability"])
    prediction = predict_unit(bundle, test[test.unit_id == unit], explain=True)
    local = prediction["explanation"]
    rows = local["local"]
    ex = shap.Explanation(values=np.array([r["contribution"] for r in rows]),
                          base_values=local["base_value"], data=np.array([r["value"] for r in rows]),
                          feature_names=[r["feature"] for r in rows])
    shap.plots.waterfall(ex, max_display=10, show=False)
    plt.title(f"{unit} · {local['model']} · {local['scale']}", fontsize=11)
    plt.savefig(destination / "fd001-shap-waterfall.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close("all")
    summary = pd.DataFrame(local["summary"])
    names = [row["feature"] for row in local["global"][:12]]
    values = np.stack([summary[summary.feature == n].contribution.to_numpy() for n in names], axis=1)
    data = np.stack([summary[summary.feature == n].value.to_numpy() for n in names], axis=1)
    shap.plots.beeswarm(shap.Explanation(values=values, data=data, feature_names=names),
                        max_display=12, show=False)
    plt.xlabel(f"SHAP contribution ({local['scale']})")
    plt.title("FD001 validation readings", fontsize=11)
    plt.savefig(destination / "fd001-shap-summary.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close("all")
    (destination / "fd001-explanation.json").write_text(json.dumps(
        {"unit_id": unit, "cycle": prediction["cycle"], "model_version": bundle["version"], **local},
        indent=2, allow_nan=False))
    return unit, prediction


def write_report(dataset, root):
    destination = root / "reports"
    destination.mkdir(exist_ok=True)
    artifact = root / "artifacts" / dataset / "bundled"
    metrics = json.loads((artifact / "metrics.json").read_text())
    description = ("NASA C-MAPSS FD001 turbofan simulation benchmark" if dataset == "fd001"
                   else "Seeded synthetic collective-anomaly replay")
    report = [f"# {description}", "", f"Supervised model version `{metrics['version']}`.", "",
              "## Evaluation protocol", "", metrics["evaluation"],
              f"Training seed {metrics['seed']}. Failure window {metrics['failure_window']} cycles. "
              f"The CPU training profile uses up to {metrics['training']['max_train_rows']:,} eligible positions per task.", "",
              "| Partition | Units | Readings |", "| --- | ---: | ---: |"]
    for name, partition in metrics["split"]["partitions"].items():
        report.append(f"| {name.title()} | {len(partition['units'])} | {partition['rows']:,} |")
    report += ["", "The final test set is independent of model and threshold selection. Calibration uses a separate partition."]
    for task, rows in metrics["tasks"].items():
        report += ["", f"## {task.title()}", ""]
        if not rows:
            report.append(metrics["unavailable"][task])
            continue
        report += [f"Validation selected **{metrics['selected'][task]}**. The table shows final test measurements.", ""]
        keys = (["precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score"] if task == "failure"
                else ["mae", "rmse", "r2", "interval_coverage"])
        report += ["| Model | " + " | ".join(k.upper() for k in keys) + " | Fit seconds |",
                   "| --- | " + " | ".join("---:" for _ in keys) + " | ---: |"]
        for row in rows:
            report.append(f"| {row['model']} | " + " | ".join(fmt(row["metrics"].get(k)) for k in keys) +
                          f" | {row['train_seconds']:.2f} |")
        if task == "forecast":
            report += ["", "Aggregate errors combine sensor units. The model comparison artifact includes errors per sensor and horizon. Selection uses standardized errors."]
        if task == "failure":
            winner = next(r for r in rows if r["model"] == metrics["selected"][task])
            m = winner["metrics"]
            report += ["", f"At the validation-selected threshold {m['threshold']:.3f}, the confusion matrix "
                       f"is `{m['confusion_matrix']}` with rows for actual negative/positive and columns for predicted "
                       f"negative/positive. The endpoint evaluation contains {m['positive_count']} positives in {m['n']} engines."]
    if dataset == "fd001":
        unit, pred = render_explanation(load_models(artifact), pd.read_csv(root / "data/fd001_test.csv"), destination)
        report += ["", "## Risk explanations", "",
                   f"The local example uses {unit} at cycle {pred['cycle']:.0f}, the test engine with the highest "
                   f"estimated failure probability ({pred['failure_probability']:.1%}). The waterfall illustrates "
                   f"the fitted model's pre-calibration {pred['explanation']['scale']}.",
                   "", "![Local risk attribution](fd001-shap-waterfall.png)", "",
                   "The global view covers a deterministic sample of validation readings. Each point is one observation.",
                   "", "![Validation SHAP summary](fd001-shap-summary.png)", "",
                   "The benchmark simulates one operating condition and one fault mode. Its errors and probabilities apply to that benchmark."]
    report += ["", "[Full model and preprocessing guide](../docs/SUPERVISED_MODELS.md)",
               "", f"[Full model metrics](../artifacts/{dataset}/bundled/metrics.json)", ""]
    (destination / f"{dataset}-evaluation.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["fd001", "demo"], default="fd001")
    args = parser.parse_args()
    write_report(args.dataset, Path(__file__).resolve().parents[1])
