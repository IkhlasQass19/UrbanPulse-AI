"""Task metrics and split-calibration statistics for the supervised model registry."""
from __future__ import annotations

import numpy as np
from sklearn import metrics as m
from sklearn.linear_model import LogisticRegression


def regression(y, prediction):
    return {
        "mae": float(m.mean_absolute_error(y, prediction)),
        "rmse": float(np.sqrt(m.mean_squared_error(y, prediction))),
        "r2": float(m.r2_score(y, prediction)) if len(y) > 1 and np.var(y, axis=0).any() else None
    }


def thin(x, y, a, b):
    ids = np.unique(np.linspace(0, len(x) - 1, min(70, len(x))).astype(int))
    return [{a: float(x[i]), b: float(y[i])} for i in ids]


def classify(y, probability, threshold):
    pred = probability >= threshold
    both = len(np.unique(y)) == 2
    precision, recall, _ = m.precision_recall_curve(y, probability) if both else ([], [], [])
    fpr, tpr, _ = m.roc_curve(y, probability) if both else ([], [], [])
    bins = np.minimum((10 * probability).astype(int), 9)
    calibration = []
    for i in np.unique(bins):
        in_bin = bins == i
        calibration.append({"predicted": float(probability[in_bin].mean()), "observed": float(y[in_bin].mean()), "count": int(in_bin.sum())})
    return {
        "precision": float(m.precision_score(y, pred, zero_division=0)),
        "recall": float(m.recall_score(y, pred, zero_division=0)),
        "f1": float(m.f1_score(y, pred, zero_division=0)),
        "roc_auc": float(m.roc_auc_score(y, probability)) if both else None,
        "pr_auc": float(m.auc(recall, precision)) if both else None,
        "average_precision": float(m.average_precision_score(y, probability)) if both else None,
        "confusion_matrix": m.confusion_matrix(y, pred, labels=[0, 1]).astype(int).tolist(),
        "brier_score": float(m.brier_score_loss(y, probability)),
        "calibration_curve": calibration,
        "expected_calibration_error": sum(abs(b["predicted"] - b["observed"]) * b["count"] / len(y) for b in calibration),
        "threshold": float(threshold), "positive_count": int(y.sum()), "n": len(y),
        "roc_curve": thin(fpr, tpr, "fpr", "tpr") if both else [],
        "pr_curve": thin(recall, precision, "recall", "precision") if both else []
    }


def logit(probability):
    p = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrator(y, probability):
    return LogisticRegression(max_iter=200).fit(logit(probability), y) if len(np.unique(y)) > 1 else None


def calibrated(model, probability):
    return model.predict_proba(logit(probability))[:, 1] if model is not None else probability


def choose_threshold(y, probability):
    if len(np.unique(y)) < 2:
        return .5
    precision, recall, thresholds = m.precision_recall_curve(y, probability)
    # F2 weights early-warning recall more heavily, penalizing excessive false alarms via precision.
    f2 = 5 * precision[:-1] * recall[:-1] / np.maximum(4 * precision[:-1] + recall[:-1], 1e-8)
    return float(thresholds[np.argmax(f2)])


def radius(y, prediction):
    residuals = np.abs(y - prediction)
    rank = min(len(y), int(np.ceil((len(y) + 1) * .9))) - 1
    return np.sort(residuals, axis=0)[rank]
