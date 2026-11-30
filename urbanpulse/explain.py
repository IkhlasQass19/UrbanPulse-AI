"""SHAP attributions for the selected risk estimator, with calibrated probability reported separately."""
from __future__ import annotations

import numpy as np

from .neural import TorchPredictor


def raw_probability(model, x):
    if isinstance(model, TorchPredictor):
        return model.predict(np.asarray(x, dtype=np.float32))
    return model.predict_proba(x)[:, 1]


def attribution(record, x, background, seed):
    import shap

    name, model = record["name"], record["estimator"]
    if name == "Logistic Regression":
        explainer = shap.LinearExplainer(model, background)
        sv = explainer(x)
        return sv.values, np.broadcast_to(sv.base_values, (len(x),)), "log odds"
    if name in {"Random Forest", "XGBoost"}:
        sv = shap.TreeExplainer(model)(x, check_additivity=False)
        if sv.values.ndim == 3:
            return sv.values[:, :, 1], sv.base_values[:, 1], "raw probability"
        return sv.values, np.atleast_1d(sv.base_values), "log odds"
    # The PyTorch risk classifier is tabular, so a feature-wise masker explains this exact predictor.
    explainer = shap.PermutationExplainer(lambda a: raw_probability(model, a), background, seed=seed)
    sv = explainer(x, max_evals=2 * x.shape[1] + 1, silent=True)
    return sv.values, sv.base_values, "raw probability"


def global_explanations(record, features, x_train, x_validation, seed):
    rng = np.random.default_rng(seed)
    background = x_train[rng.choice(len(x_train), min(12, len(x_train)), replace=False)]
    audit = x_validation[np.linspace(0, len(x_validation) - 1, min(32, len(x_validation))).astype(int)]
    names = features.centers.index.tolist()
    shap_values, _, scale = attribution(record, audit, background, seed)
    importance = np.abs(shap_values).mean(axis=0)
    order = np.argsort(-importance)
    ranks = [{"feature": names[i], "importance": float(importance[i])} for i in order]
    raw = audit * features.scales.to_numpy() + features.centers.to_numpy()
    summary = [{"feature": names[i], "value": float(raw[j, i]), "contribution": float(shap_values[j, i])}
               for i in order[:12] for j in range(len(audit))]
    interactions = []
    if record["name"] in {"Random Forest", "XGBoost"}:
        import shap

        tensor = np.asarray(shap.TreeExplainer(record["estimator"]).shap_interaction_values(audit[:4]))
        if tensor.ndim == 4:
            tensor = tensor[..., 1]
        strengths = np.abs(tensor).mean(axis=0)
        first, second = np.triu_indices(len(names), k=1)
        top = np.argsort(-strengths[first, second])[:10]
        interactions = [{"first": names[first[k]], "second": names[second[k]], "strength": float(strengths[first[k], second[k]])}
                        for k in top if strengths[first[k], second[k]] > 0]
    return background, {"global": ranks, "summary": summary, "interactions": interactions,
                        "sample_count": len(audit), "scale": scale}


def feature_description(name):
    if name.startswith("corr("):
        first, second = name[5:-1].split(",")
        return f"the recent correlation between {first.replace('_', ' ')} and {second.replace('_', ' ')}"
    for suffix, description in [("_mean8", "the eight-reading average of"), ("_std8", "recent variability in"),
                                ("_rate", "the latest rate of change in"), ("_lag1", "the previous reading of")]:
        if name.endswith(suffix):
            return f"{description} {name.removesuffix(suffix).replace('_', ' ')}"
    return name.replace("_", " ")


def local_explanation(bundle, x, probability):
    record = bundle["selected"].get("failure")
    if record is None:
        return None
    features = bundle["features"]
    sv, base, scale = attribution(record, x, bundle["background"], bundle["seed"])
    names = features.centers.index.tolist()
    raw = x[0] * features.scales.to_numpy() + features.centers.to_numpy()
    rows = [{"feature": names[i], "value": float(raw[i]), "contribution": float(sv[0, i])}
            for i in np.argsort(-np.abs(sv[0]))]
    up = [feature_description(r["feature"]) for r in rows if r["contribution"] > 0][:2]
    down = [feature_description(r["feature"]) for r in rows if r["contribution"] < 0][:2]
    sentences = []
    if up:
        sentences.append(f"{' and '.join(up)} increased the model score relative to its reference.")
    if down:
        sentences.append(f"{' and '.join(down)} reduced the model score.")
    return {**bundle["explain_stats"], "model": record["name"], "scale": scale,
            "base_value": float(base[0]), "output_value": float(base[0] + sv[0].sum()),
            "local": rows, "calibrated_probability": float(probability), "insight": " ".join(s[:1].upper() + s[1:] for s in sentences)}
