"""Reproducible training, held-out evaluation and inference for the supervised model registry."""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier, XGBRegressor

from . import evaluation as ev
from .data import observed_readings
from .explain import global_explanations, local_explanation, raw_probability
from .features import Features, ordered, partitions, sequence_indices, targets
from .neural import TorchPredictor

MODELS = {
    "forecast": ["Persistence", "Random Forest", "XGBoost", "LSTM", "GRU"],
    "rul": ["XGBoost", "LSTM", "GRU"],
    "failure": ["Logistic Regression", "Random Forest", "XGBoost", "PyTorch MLP"],
}
HORIZONS = (1, 3, 6, 12)
LOOKBACK = 12


def _examples(split, features, horizons, window):
    data = {}
    for name, frame in split.items():
        x = features.transform(frame)
        obs = frame[features.sensors].apply(pd.to_numeric, errors="coerce")
        obs = obs.groupby(frame.unit_id, sort=False).ffill(limit=5).fillna(features.medians).to_numpy(np.float32)
        data[name] = {
            "frame": frame, "x": x, "seq": sequence_indices(frame, LOOKBACK), "obs": obs,
            "targets": targets(frame, features.sensors, horizons, window)
        }
    return data


def _subset(task, block, external_endpoints, max_rows, seed):
    y = block["targets"][task]
    if y.size == 0:
        return np.array([], dtype=int)
    available = np.isfinite(y).reshape(len(y), -1).all(axis=1)
    if external_endpoints and task in {"rul", "failure"}:
        available &= ~block["frame"].unit_id.duplicated(keep="last").to_numpy()
    idx = np.flatnonzero(available)
    if len(idx) > max_rows:
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_rows, replace=False))
    return idx


def _inputs(name, block, indices, n_sensors):
    if name == "Persistence":
        return block["obs"][indices]
    if name in {"LSTM", "GRU"}:
        return block["x"][block["seq"][indices], :n_sensors]
    return block["x"][indices]


def _predict(record, x):
    name = record["name"]
    if name == "Persistence":
        return np.tile(x, (1, record["n_horizons"]))
    model = record["estimator"]
    if record["task"] == "failure":
        return raw_probability(model, x)
    result = np.asarray(model.predict(x))
    if record["task"] == "forecast":
        result = result.reshape(len(x), -1)
    return result * record["spread"] + record["center"]


def _fit(name, task, x, y, seed, epochs, forest_trees, **params):
    center = y.mean(axis=0) if task != "failure" else 0
    spread = np.maximum(y.std(axis=0), 1e-6) if task != "failure" else 1
    record = {"name": name, "task": task, "center": center, "spread": spread}
    if name == "Persistence":
        record["n_horizons"] = y.shape[1] // x.shape[1]
        return record
    if name == "Random Forest":
        options = dict(n_estimators=forest_trees, max_depth=9, min_samples_leaf=4, n_jobs=1, random_state=seed)
        model = RandomForestClassifier(class_weight="balanced_subsample", **options) if task == "failure" else RandomForestRegressor(**options)
    elif name == "Logistic Regression":
        model = LogisticRegression(max_iter=400, class_weight="balanced", random_state=seed)
    elif name == "XGBoost":
        options = dict(n_jobs=1, tree_method="hist", max_bin=64, random_state=seed, **params)
        if task == "failure":
            model = XGBClassifier(scale_pos_weight=float((len(y) - y.sum()) / y.sum()), eval_metric="logloss", **options)
        elif task == "forecast" and y.shape[1] > 1:
            model = XGBRegressor(multi_strategy="multi_output_tree", **options)
        else:
            model = XGBRegressor(**options)
    else:
        model = TorchPredictor(name, task, epochs, seed)
    model.fit(x, (y - center) / spread)
    record["estimator"] = model
    return record


def _validation_loss(task, y, prediction, spread):
    if task == "failure":
        if len(np.unique(y)) == 2:
            return -float(average_precision_score(y, prediction))
        return float(np.mean((y - prediction) ** 2))
    return float(np.mean(np.abs(y - prediction) / spread))


def _regression_metrics(task, y, pred, sensors, horizons):
    result = ev.regression(y, pred)
    result["n"] = len(y)
    if task == "forecast":
        result["by_target"] = [
            {"sensor": sensor, "horizon": horizon, **ev.regression(y[:, i], pred[:, i])}
            for i, (horizon, sensor) in enumerate((h, s) for h in horizons for s in sensors)
        ]
    return result


def _candidate(name, task, blocks, indices, features, horizons, options):
    x = {k: _inputs(name, b, indices[k], len(features.sensors)) for k, b in blocks.items()}
    y = {k: b["targets"][task][indices[k]] for k, b in blocks.items()}
    start = time.perf_counter()
    parameters = {}
    if name == "XGBoost":
        def objective(trial):
            params = {"max_depth": trial.suggest_int("max_depth", 2, 5),
                      "learning_rate": trial.suggest_float("learning_rate", .05, .18, log=True),
                      "n_estimators": trial.suggest_int("n_estimators", 20, 60, step=10)}
            candidate = _fit(name, task, x["train"], y["train"], **options["estimation"], **params)
            return _validation_loss(task, y["validation"], _predict(candidate, x["validation"]), candidate["spread"])
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=options["estimation"]["seed"]))
        study.optimize(objective, n_trials=options["trials"])
        parameters = study.best_params
    record = _fit(name, task, x["train"], y["train"], **options["estimation"], **parameters)
    train_seconds = time.perf_counter() - start
    prediction = {k: _predict(record, x[k]) for k in ("validation", "calibration", "test") if len(x[k])}
    if task == "rul":
        prediction = {k: np.maximum(0, v) for k, v in prediction.items()}
    classification = task == "failure"
    if classification:
        cal = ev.calibrator(y["calibration"], prediction["calibration"])
        record["calibrator"] = cal
        for k in prediction:
            prediction[k] = ev.calibrated(cal, prediction[k])
        threshold = ev.choose_threshold(y["validation"], prediction["validation"])
        record["threshold"] = threshold
        metrics = {k: ev.classify(y[k], prediction[k], threshold) for k in ("validation", "test") if k in prediction}
        if "test" not in metrics:
            metrics["test"] = {"n": 0, "threshold": float(threshold),
                               "unavailable_reason": "No observed failure targets at the test evaluation positions."}
    else:
        record["radius"] = ev.radius(y["calibration"], prediction["calibration"])
        metrics = {}
        for k in ("validation", "test"):
            if k not in prediction:
                metrics[k] = {"n": 0, "unavailable_reason": f"No observable {task} targets at the test evaluation positions."}
                continue
            metrics[k] = _regression_metrics(task, y[k], prediction[k], features.sensors, horizons)
            metrics[k]["interval_coverage"] = float(np.mean(np.abs(y[k] - prediction[k]) <= record["radius"]))
    row = {"model": name, "metrics": metrics["test"], "validation_metrics": metrics["validation"],
           "train_seconds": round(train_seconds, 4), "parameters": parameters}
    if classification:
        row["calibration"] = "sigmoid" if cal is not None else "unavailable: single class on calibration split"
    # Forecast selection uses train-target standard deviations, common to ALL estimators including persistence.
    scales = np.maximum(y["train"].std(axis=0), 1e-6) if not classification else 1
    loss = _validation_loss(task, y["validation"], prediction["validation"], scales)
    row["selection_loss"] = loss
    return loss, record, row


def _version(frame, sensors, seed, window):
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes()).hexdigest()
    return f"up-{digest[:8]}-{window}c-{uuid.uuid4().hex[:6]}", digest


def fit_models(frame: pd.DataFrame, sensor_cols: list[str], artifact_dir: str | Path,
               failure_window: int = 20, test_frame: pd.DataFrame | None = None, *,
               seed: int = 42, epochs: int = 5, trials: int = 3, max_train_rows: int = 5500,
               forest_trees: int = 36, quick: bool = False) -> dict:
    """Fit independent training, validation, calibration and test partitions. Results use held-out data."""
    if failure_window < 1 or epochs < 1 or trials < 1 or max_train_rows < 2:
        raise ValueError("Training settings must be positive.")
    reserved = {"rul", "unit_id", "cycle", "failure", "failure_event", "split", "is_anomaly", "anomaly_label", "imputed_sensors"}
    if not sensor_cols or reserved.intersection(sensor_cols) or len(sensor_cols) != len(set(sensor_cols)):
        raise ValueError("Choose distinct sensor channels. IDs, timestamps and labels cannot be predictors.")
    if not set(sensor_cols).issubset(frame):
        raise ValueError("A requested sensor is missing from the training dataset.")
    if test_frame is not None and not set(sensor_cols).issubset(test_frame):
        raise ValueError("Training and external test data require the same sensor channels.")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    split, strategy = partitions(frame, test_frame, seed)
    features = Features.fit(split["train"], sensor_cols)
    # Only development partitions determine which joint forecast targets can be fitted.
    # A short or entirely unlabeled test trajectory can still receive deployable predictions.
    horizons = []
    eligible = {name: np.ones(len(split[name]), dtype=bool) for name in ("train", "validation", "calibration")}
    observed = {name: observed_readings(split[name], features.sensors).groupby(split[name].unit_id, sort=False)
                for name in eligible}
    for horizon in HORIZONS:
        masks = {}
        for name, existing in eligible.items():
            shifted = observed[name].shift(-horizon)
            finite = shifted.notna().all(axis=1).to_numpy()
            masks[name] = existing & finite
        if all(mask.sum() >= 2 for mask in masks.values()):
            eligible = masks
            horizons.append(horizon)
    blocks = _examples(split, features, horizons, failure_window)
    version, digest = _version(frame, sensor_cols, seed, failure_window)
    options = {"estimation": {"seed": seed, "epochs": 1 if quick else epochs,
                              "forest_trees": 6 if quick else forest_trees}, "trials": 1 if quick else trials}
    metrics = {
        "version": version, "failure_window": failure_window, "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat(), "training_sha256": digest,
        "task_order": list(MODELS), "tasks": {}, "selected": {}, "unavailable": {},
        "horizons": horizons, "sensors": features.sensors,
        "excluded_constant_or_empty": [s for s in sensor_cols if s not in features.sensors],
        "split": {"strategy": strategy, "external_test": test_frame is not None,
                  "partitions": {k: {"rows": len(v), "units": v.unit_id.unique().tolist()} for k, v in split.items()}},
        "evaluation": "External engine endpoints for failure and RUL when available; forecast uses observable future readings. All selections use validation only.",
        "uncertainty": "90% marginal absolute-residual bands from separate calibration trajectories. Within-unit dependence and distribution changes can affect coverage.",
        "training": {**options["estimation"], "trials": options["trials"], "max_train_rows": max_train_rows},
    }
    selected = {}
    bundle = {"version": version, "features": features, "selected": selected, "horizons": horizons,
              "seed": seed, "failure_window": failure_window}
    for task, names in MODELS.items():
        indices = {k: _subset(task, b, k == "test" and test_frame is not None,
                              max_train_rows if k == "train" else 32000, seed)
                   for k, b in blocks.items()}
        y_train = blocks["train"]["targets"][task][indices["train"]]
        metrics["tasks"][task] = []
        if any(len(indices[k]) < 2 for k in ("train", "validation", "calibration")) or (
                task == "failure" and len(np.unique(y_train)) < 2):
            metrics["unavailable"][task] = "Insufficient observed labels or independent examples for this task."
            continue
        best_loss = float("inf")
        for name in names:
            loss, record, row = _candidate(name, task, blocks, indices, features, horizons, options)
            metrics["tasks"][task].append(row)
            if loss < best_loss:
                best_loss = loss
                selected[task] = record
        metrics["selected"][task] = selected[task]["name"]
        if task == "failure":
            bundle["background"], bundle["explain_stats"] = global_explanations(
                selected[task], features, blocks["train"]["x"][indices["train"]],
                blocks["validation"]["x"][indices["validation"]], seed)
    if not selected:
        raise ValueError("There are too few complete future observations or labels to train a model.")
    destination = Path(artifact_dir)
    destination.mkdir(parents=True, exist_ok=True)
    # Callers publish a completed version from its own directory, never a partially written pickle.
    tmp = destination / f".{version}.joblib"
    joblib.dump(bundle, tmp, compress=3)
    os.replace(tmp, destination / "models.joblib")
    tmp_json = destination / f".{version}.json"
    tmp_json.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp_json, destination / "metrics.json")
    return metrics


def load_models(artifact_dir: str | Path) -> dict:
    """Load only application-generated, trusted artifacts."""
    return joblib.load(Path(artifact_dir) / "models.joblib")


def _inference_block(bundle, frame):
    frame = ordered(frame)
    if frame.empty:
        raise ValueError("No ordered readings are available for this equipment.")
    f = bundle["features"]
    if missing := set(f.sensors) - set(frame.columns):
        raise ValueError(f"Missing trained channels: {', '.join(sorted(missing))}")
    readings = frame[f.sensors].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    obs = readings.groupby(frame.unit_id, sort=False).ffill(limit=5).fillna(f.medians).to_numpy(np.float32)
    return {"frame": frame, "x": f.transform(frame), "obs": obs, "seq": sequence_indices(frame, LOOKBACK)}


def _risk(p):
    return "Critical" if p >= .75 else "High" if p >= .50 else "Moderate" if p >= .20 else "Low"


def predict_fleet(bundle: dict, frame: pd.DataFrame) -> dict:
    """One prediction per unit at its latest observed cycle, evaluated in a single model batch."""
    block = _inference_block(bundle, frame)
    return _fleet_results(bundle, block)


def _fleet_results(bundle, block):
    data = block["frame"]
    indices = np.flatnonzero(~data.unit_id.duplicated(keep="last").to_numpy())
    sensors = bundle["features"].sensors
    steps = data.groupby("unit_id", sort=False).cycle.diff().groupby(data.unit_id, sort=False).median().fillna(1)
    models = bundle["selected"]
    values = {task: _predict(record, _inputs(record["name"], block, indices, len(sensors)))
              for task, record in models.items()}
    if "failure" in values:
        values["failure"] = ev.calibrated(models["failure"]["calibrator"], values["failure"])
    result = {}
    for j, i in enumerate(indices):
        unit, cycle = str(data.unit_id.iloc[i]), float(data.cycle.iloc[i])
        p = float(values["failure"][j]) if "failure" in values else None
        rul = max(0., float(values["rul"][j])) if "rul" in values else None
        band = float(models["rul"]["radius"]) if rul is not None else None
        forecast = []
        if "forecast" in models:
            spread = models["forecast"]["radius"]
            for k, h in enumerate(bundle["horizons"]):
                for s, sensor in enumerate(sensors):
                    column = k * len(sensors) + s
                    v = float(values["forecast"][j, column])
                    forecast.append({"sensor": sensor, "horizon": h, "cycle": float(cycle + h * steps[unit]),
                                     "value": v, "lower": float(v - spread[column]), "upper": float(v + spread[column])})
        result[unit] = {
            "unit_id": unit, "cycle": cycle, "version": bundle["version"], "failure_window": bundle["failure_window"],
            "failure_probability": p, "risk_level": _risk(p) if p is not None else None,
            "rul": rul, "rul_interval": [max(0., rul - band), rul + band] if rul is not None else None,
            "forecast": forecast,
        }
    return result


def predict_unit(bundle: dict, unit_frame: pd.DataFrame, explain: bool = False) -> dict:
    if unit_frame.unit_id.nunique() != 1:
        raise ValueError("Select exactly one equipment unit.")
    block = _inference_block(bundle, unit_frame)
    result = next(iter(_fleet_results(bundle, block).values()))
    if explain:
        result["explanation"] = local_explanation(bundle, block["x"][-1:], result["failure_probability"])
    return result


def forecast_history(bundle: dict, frame: pd.DataFrame, sensor: str) -> list[dict]:
    """Walk original history forward, aligning each one-step prediction to the next observed cycle."""
    if frame.unit_id.nunique() != 1:
        raise ValueError("Select exactly one equipment unit.")
    block = _inference_block(bundle, frame)
    sensors = bundle["features"].sensors
    model = bundle["selected"].get("forecast")
    if sensor not in sensors or model is None or 1 not in bundle["horizons"] or len(block["frame"]) < 2:
        return []
    pos = sensors.index(sensor)
    indices = np.arange(len(block["frame"]) - 1)
    preds = _predict(model, _inputs(model["name"], block, indices, len(sensors)))[:, pos]
    spread = float(model["radius"][pos])
    actuals = observed_readings(block["frame"], [sensor])[sensor].to_numpy()
    return [{"cycle": float(block["frame"].cycle.iloc[i+1]), "actual": float(actuals[i+1]) if np.isfinite(actuals[i+1]) else None,
             "predicted": float(p), "lower": float(p - spread), "upper": float(p + spread)} for i, p in enumerate(preds)]


def degradation_history(bundle: dict, frame: pd.DataFrame) -> list[dict]:
    """RUL estimates available at each historical reading, with optional observed benchmark targets."""
    if frame.unit_id.nunique() != 1:
        raise ValueError("Select exactly one equipment unit.")
    model = bundle["selected"].get("rul")
    if model is None:
        return []
    block = _inference_block(bundle, frame)
    indices = np.arange(len(block["frame"]))
    x = _inputs(model["name"], block, indices, len(bundle["features"].sensors))
    predicted = np.maximum(0, _predict(model, x))
    spread = float(model["radius"])
    actual = pd.to_numeric(block["frame"].get("rul", pd.Series(np.nan, index=indices)), errors="coerce")
    return [{"cycle": float(c), "rul": float(p), "lower": float(max(0, p-spread)), "upper": float(p+spread),
             "benchmark_rul": float(a) if np.isfinite(a) else None}
            for c, p, a in zip(block["frame"].cycle, predicted, actual)]
