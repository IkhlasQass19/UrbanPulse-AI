"""Healthy-reference detectors for multichannel equipment telemetry."""
from __future__ import annotations

import time
from tempfile import NamedTemporaryFile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

from .torch_runtime import nn, torch

SEED = 7068
WINDOW = 8
METHODS = ("Collective", "Z-score", "Contextual change", "Isolation Forest", "Local Outlier Factor",
           "One-Class SVM", "PCA", "Autoencoder", "LSTM autoencoder")


class DenseAE(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        hidden = max(8, channels * 2)
        self.net = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(),
                                 nn.Linear(hidden, max(1, channels // 3)), nn.Linear(max(1, channels // 3), hidden),
                                 nn.ReLU(), nn.Linear(hidden, channels))

    def forward(self, x):
        return self.net(x)


class SequenceAE(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        latent = max(3, min(12, channels))
        self.encoder = nn.LSTM(channels, latent, batch_first=True)
        self.decoder = nn.LSTM(latent, latent, batch_first=True)
        self.output = nn.Linear(latent, channels)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        decoded, _ = self.decoder(hidden[-1, :, None, :].expand(-1, x.shape[1], -1))
        return self.output(decoded)


def _windows(x):
    indices = np.arange(len(x))[:, None] - np.arange(WINDOW - 1, -1, -1)
    return x[np.maximum(indices, 0)]


def _fit_net(model, x, epochs):
    generator = torch.Generator().manual_seed(SEED)
    samples = torch.as_tensor(x, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=.004)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=generator).split(96):
            optimizer.zero_grad()
            prediction = model(samples[idx])
            torch.nn.functional.mse_loss(prediction, samples[idx]).backward()
            optimizer.step()
    return model.eval()


def _neural_error(model, x):
    with torch.inference_mode():
        errors = []
        for batch in torch.as_tensor(x, dtype=torch.float32).split(256):
            difference = (model(batch) - batch).square()
            errors.append(difference.flatten(start_dim=1).mean(1).numpy())
        return np.concatenate(errors)


def _reference(frame):
    explicit = "split" in frame and {"train", "calibration"}.issubset(set(frame.split))
    if explicit:
        train = frame[frame.split.eq("train")]
        cal = frame[frame.split.eq("calibration")]
        if set(train.unit_id) & set(cal.unit_id):
            raise ValueError("Reference and calibration equipment must be disjoint for an explicit split.")
        return train, cal, "explicit healthy-reference / calibration units"
    ordered = frame.sort_values(["unit_id", "cycle"])
    keys = sorted(ordered.unit_id.unique())
    if len(keys) == 1:
        cut = int(len(ordered) * .7)
        return ordered.iloc[:cut], ordered.iloc[cut:], "chronological 70/30 reference / calibration"
    # Split equipment before selecting the early-operation reference proxy.
    rng = np.random.default_rng(SEED)
    calibration = set(rng.permutation(keys)[:max(1, len(keys) // 5)])
    early = ordered.groupby("unit_id", sort=False).head(40)
    return (early[~early.unit_id.isin(calibration)], early[early.unit_id.isin(calibration)],
            "first 40 observations per unit, 80/20 disjoint reference / calibration equipment")


def _standardize(bundle, df):
    raw = df[bundle["sensors"]].to_numpy(dtype=float)
    return (np.where(np.isfinite(raw), raw, bundle["median"]) - bundle["mean"]) / bundle["scale"]


def _single_scores(bundle, x):
    """All rolling computations use the current and preceding observations of one unit."""
    squared = np.maximum(0, bundle["covariance"].mahalanobis(x))
    sustained = pd.Series(squared).rolling(5, min_periods=1).mean().to_numpy()
    return {"Collective": np.sqrt(sustained),
            "Z-score": np.abs(x).max(axis=1),
            "Contextual change": np.abs(np.diff(x, axis=0, prepend=x[:1])).max(axis=1)}


def _raw_scores(bundle, x, full):
    scores = _single_scores(bundle, x)
    if full:
        for name, estimator in bundle["detectors"].items():
            density = estimator.score_samples(x)
            scores[name] = 1. / np.maximum(density, 1e-8) if name == "One-Class SVM" else -density
        pca = bundle["pca"]
        scores["PCA"] = np.mean((x - pca.inverse_transform(pca.transform(x))) ** 2, axis=1)
        scores["Autoencoder"] = _neural_error(bundle["dense"], x)
        scores["LSTM autoencoder"] = _neural_error(bundle["sequence"], _windows(x))
    return scores


def _corr(x):
    if len(x) < 2:
        return np.eye(x.shape[1])
    with np.errstate(invalid="ignore", divide="ignore"):
        result = np.nan_to_num(np.corrcoef(x, rowvar=False))
    np.fill_diagonal(result, 1.)
    return np.clip(result, -1., 1.)


def fit_anomalies(frame: pd.DataFrame, sensor_cols: list[str], artifact_dir: str | Path,
                  *, quantile: float = .99, epochs: int = 8) -> dict:
    """Fit reference models, then learn detector cutoffs on untouched calibration observations."""
    if not .9 <= quantile < 1:
        raise ValueError("Anomaly calibration quantile must be at least 0.9 and below 1.")
    start = time.monotonic()
    train, cal, strategy = _reference(frame)
    train = train.sort_values(["unit_id", "cycle"])
    cal = cal.sort_values(["unit_id", "cycle"])
    if len(train) < 16 or len(cal) < 4:
        raise ValueError("Anomaly training requires 16 reference and 4 calibration observations.")
    raw = train[sensor_cols].replace([np.inf, -np.inf], np.nan)
    medians = raw.median()
    values = raw.fillna(medians)
    # Near-constant channels cannot support a stable joint covariance model.
    scale = values.std(ddof=0)
    keep = scale.gt(1e-8 * np.maximum(1., values.mean().abs()))
    sensors = list(keep[keep].index)
    if len(sensors) < 2:
        raise ValueError("Anomaly training needs at least two varying reference channels.")
    bundle = {"sensors": sensors, "median": medians[sensors].to_numpy(), "mean": values[sensors].mean().to_numpy(),
              "scale": scale[sensors].to_numpy()}
    groups = [_standardize(bundle, g) for _, g in train.groupby("unit_id", sort=False)]
    x = np.vstack(groups)
    rng = np.random.default_rng(SEED)
    other_x = x[rng.choice(len(x), min(1200, len(x)), replace=False)]
    bundle["covariance"] = LedoitWolf().fit(x)
    bundle["correlation"] = _corr(x)
    bundle["detectors"] = {
        "Isolation Forest": IsolationForest(n_estimators=60, max_samples=min(256, len(other_x)),
                                           n_jobs=1, random_state=SEED).fit(other_x),
        "Local Outlier Factor": LocalOutlierFactor(n_neighbors=min(20, len(other_x) - 1),
                                                  novelty=True).fit(other_x),
        "One-Class SVM": OneClassSVM(nu=.025).fit(other_x)}
    components = min(len(sensors) - 1, max(1, len(sensors) // 2), len(x))
    bundle["pca"] = PCA(n_components=components, svd_solver="full").fit(x)
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        # Bound training size while retaining each sequence's original equipment boundaries.
        cap = min(len(x), 4800)
        idx = rng.choice(len(x), cap, replace=False)
        bundle["dense"] = _fit_net(DenseAE(len(sensors)), x[idx], epochs)
        group_offsets = np.concatenate(([0], np.cumsum([len(g) for g in groups])))
        seq = np.empty((cap, WINDOW, len(sensors)), dtype=np.float32)
        for i, g in enumerate(groups):
            selected = (idx >= group_offsets[i]) & (idx < group_offsets[i + 1])
            local = idx[selected] - group_offsets[i]
            seq[selected] = g[np.maximum(local[:, None] - np.arange(WINDOW - 1, -1, -1), 0)]
        bundle["sequence"] = _fit_net(SequenceAE(len(sensors)), seq, epochs)
    # Use held-out reference observations and preserve per-unit window boundaries.
    cal_scores = [_raw_scores(bundle, _standardize(bundle, group), True)
                  for _, group in cal.groupby("unit_id", sort=False)]
    thresholds = {name: max(1e-8, float(np.quantile(np.concatenate([s[name] for s in cal_scores]), quantile)))
                  for name in METHODS}
    thresholds["Z-score"] = 3.
    bundle["thresholds"] = thresholds
    bundle["meta"] = {"reference_rows": len(train), "calibration_rows": len(cal),
                      "reference_units": int(train.unit_id.nunique()), "calibration_units": int(cal.unit_id.nunique()),
                      "strategy": strategy, "sensors": sensors, "quantile": quantile, "methods": list(METHODS),
                      "thresholds": thresholds, "seconds": round(time.monotonic() - start, 3)}
    directory = Path(artifact_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=directory, suffix=".joblib", delete=False) as handle:
        staged = Path(handle.name)
    try:
        joblib.dump(bundle, staged, compress=3)
        staged.chmod(0o644)
        staged.replace(directory / "anomaly.joblib")
    finally:
        staged.unlink(missing_ok=True)
    return bundle["meta"]


def load_anomalies(artifact_dir: str | Path) -> dict:
    torch.set_num_threads(1)
    return joblib.load(Path(artifact_dir) / "anomaly.joblib")


def score_anomalies(bundle: dict, unit_frame: pd.DataFrame, *, full: bool = True,
                    threshold_multiplier: float = 1.) -> dict:
    """Return a single unit's causal score histories and latest correlation diagnostics."""
    if unit_frame.empty or unit_frame.unit_id.nunique() != 1:
        raise ValueError("Supply observations for exactly one equipment unit.")
    if not .25 <= threshold_multiplier <= 5.:
        raise ValueError("threshold_multiplier must be between 0.25 and 5.")
    frame = unit_frame.sort_values("cycle")
    x = _standardize(bundle, frame)
    raw = _raw_scores(bundle, x, full)
    thresholds = {name: val * threshold_multiplier for name, val in bundle["thresholds"].items()}
    ratios = {name: vals / thresholds[name] for name, vals in raw.items()}
    cycles = frame.cycle.to_numpy(dtype=int)
    timeline = []
    for i, cycle in enumerate(cycles):
        joint, point, context = (float(ratios[k][i]) for k in ("Collective", "Z-score", "Contextual change"))
        peak = max(joint, point, context)
        timeline.append({"cycle": int(cycle), "collective_score": round(joint, 4), "individual_score": round(point, 4),
                         "collective_alert": joint >= 1., "individual_alert": point >= 1.,
                         "contextual_score": round(context, 4),
                         "severity": "Critical" if peak >= 2 else "High" if peak >= 1.35 else "Moderate" if peak >= 1 else "Low",
                         "kind": "point" if point >= 1 else "collective" if joint >= 1 else "contextual" if context >= 1 else "normal"})
    recent = x[-min(24, len(x)):]
    baseline = bundle["correlation"]
    current = _corr(recent)
    sensors = bundle["sensors"]
    # Residual disagreement given the reference pairwise linear relationship.
    pairs = []
    for i in range(len(sensors)):
        for j in range(i + 1, len(sensors)):
            r = baseline[i, j]
            spread = max(.05, np.sqrt(max(0., 1. - r*r)))
            residual = np.mean(np.abs(recent[:, i] - r * recent[:, j]) +
                               np.abs(recent[:, j] - r * recent[:, i])) / (2 * spread)
            pairs.append({"sensor_a": sensors[i], "sensor_b": sensors[j],
                          "baseline_correlation": round(float(r), 4), "recent_correlation": round(float(current[i, j]), 4),
                          "contribution": round(float(residual), 4)})
    mean_shift = np.abs(recent.mean(axis=0))
    slope = (float(np.polyfit(np.arange(len(recent)), ratios["Collective"][-len(recent):], 1)[0])
             if len(recent) > 1 else 0.)
    return {"timeline": timeline, "scores": {name: round(float(values[-1]), 6) for name, values in raw.items()},
            "thresholds": thresholds, "detector_timelines": {name: vals.round(4).tolist() for name, vals in ratios.items()},
            "pairs": sorted(pairs, key=lambda p: p["contribution"], reverse=True)[:12],
            "heatmap": {"sensors": sensors, "baseline": baseline.round(4).tolist(), "current": current.round(4).tolist()},
            "drift": {"window": len(recent), "largest_mean_shift_sd": round(float(mean_shift.max()), 3),
                      "sensor": sensors[int(np.argmax(mean_shift))], "collective_slope_per_observation": round(slope, 5),
                      "gradual_degradation_signal": bool(slope > .015 and np.mean(ratios["Collective"][-5:]) >= 1.)}}
