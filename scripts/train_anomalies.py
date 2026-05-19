"""Fit both reference systems and evaluate all detectors on independent equipment."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from urbanpulse.anomaly import METHODS, fit_anomalies, load_anomalies, score_anomalies
from urbanpulse.data import clean_frame


def evaluate(bundle, replay, synthetic):
    totals = {m: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "events": 0, "delays": [], "leads": []} for m in METHODS}
    all_normal = anomaly_observations = 0
    for _, raw in replay.groupby("unit_id"):
        g = raw.sort_values("cycle")
        result = score_anomalies(bundle, g)
        truth = g.event.to_numpy(bool) if synthetic else g.rul.le(20).to_numpy()
        anomaly_observations += int(truth.sum())
        all_normal += sum(t and not p["individual_alert"] for t, p in zip(truth, result["timeline"]))
        for method in METHODS:
            v = totals[method]
            alerts = np.asarray(result["detector_timelines"][method]) >= 1.
            v["tp"] += int(np.sum(alerts & truth))
            v["tn"] += int(np.sum(~alerts & ~truth))
            v["fp"] += int(np.sum(alerts & ~truth))
            v["fn"] += int(np.sum(~alerts & truth))
            if truth.any():
                v["events"] += 1
                detected = np.flatnonzero(alerts & truth)
                if len(detected):
                    first = int(g.cycle.iloc[detected[0]])
                    onset = int(g.cycle.iloc[np.flatnonzero(truth)[0]])
                    reference = (int(g.reference_cycle.iloc[detected[0]]) if synthetic
                                 else int(g.cycle.iloc[-1] + g.rul.iloc[-1]))
                    v["leads"].append(reference - first)
                    v["delays"].append(first - onset)
    result = {}
    for method, v in totals.items():
        tp, fp, tn, fn = (v[k] for k in ("tp", "fp", "tn", "fn"))
        result[method] = {"point_recall": tp / (tp + fn) if tp + fn else None,
                          "false_alarm_rate": fp / (fp + tn) if fp + tn else None,
                          "event_recall": len(v["delays"]) / v["events"] if v["events"] else None,
                          "events": v["events"], "detected_events": len(v["leads"]),
                          "mean_detection_delay_cycles": float(np.mean(v["delays"])) if v["delays"] else None,
                          "mean_warning_lead_cycles": float(np.mean(v["leads"])) if v["leads"] else None,
                          "tp": tp, "tn": tn, "fp": fp, "fn": fn}
    return {"observations": len(replay), "units": int(replay.unit_id.nunique()),
            "positive_observations": anomaly_observations, "positive_observations_inside_single_channel_limits": int(all_normal),
            "reference": "end of injected interval (inspection marker)" if synthetic else "simulated engine end of life",
            "target": "joint-dependence intervention interval" if synthetic else "RUL <= 20 cycles (degradation proxy)",
            "methods": result}


def main():
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    for dataset in ("demo", "fd001"):
        synthetic = dataset == "demo"
        source = "demo.csv" if synthetic else "fd001_train.csv"
        data, sensors, _ = clean_frame(pd.read_csv(ROOT / "data" / source))
        replay = data[data.split.eq("replay")] if synthetic else clean_frame(pd.read_csv(ROOT / "data/fd001_test.csv"))[0]
        artifacts = ROOT / "artifacts" / dataset / "bundled"
        meta = fit_anomalies(data, sensors, artifacts)
        evaluation = evaluate(load_anomalies(artifacts), replay, synthetic)
        if synthetic:
            (reports / "demo_comparison.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False))
        report = {"dataset": dataset, "fit": meta, "evaluation": evaluation}
        (reports / f"{dataset}_anomalies.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(dataset, json.dumps(evaluation["methods"]["Collective"]), flush=True)


if __name__ == "__main__":
    main()
