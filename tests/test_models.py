import numpy as np
import pandas as pd
import pytest

from urbanpulse.features import Features, ordered, partitions, sequence_indices, targets
from urbanpulse.models import fit_models, forecast_history, load_models, predict_fleet, predict_unit


def dataset(units=8, rows=40):
    rng = np.random.default_rng(3)
    return pd.concat([
        pd.DataFrame({"unit_id": f"u{unit}", "cycle": np.arange(rows), "temp": rng.normal(size=rows).cumsum(),
                      "vib": np.arange(rows) + rng.normal(size=rows) * .4, "rul": np.arange(rows)[::-1]})
        for unit in range(units)
    ], ignore_index=True)


def test_transform_only_uses_observed_history_and_keeps_units_separate():
    frame = ordered(dataset())
    f = Features.fit(frame, ["temp", "vib"])
    broken = frame.copy()
    broken.loc[broken.cycle >= 15, ["temp", "vib"]] += 20000
    np.testing.assert_allclose(f.transform(frame)[frame.cycle < 15], f.transform(broken)[frame.cycle < 15])
    one = frame.query("unit_id == 'u1'").reset_index(drop=True)
    np.testing.assert_allclose(f.transform(frame)[frame.unit_id == "u1"], f.transform(one))
    seq = sequence_indices(frame, 8)
    assert np.all(frame.unit_id.to_numpy()[seq] == frame.unit_id.to_numpy()[:, None])


def test_observed_failure_labels_remain_censored():
    frame = ordered(dataset(1, 12).drop(columns="rul"))
    frame["failure_event"] = 0
    frame.loc[frame.cycle == 6, "failure_event"] = 1
    y = targets(frame, ["temp"], [1], 3)["failure"]
    np.testing.assert_equal(y, [0, 0, 0, 1, 1, 1, np.nan, 0, 0, np.nan, np.nan, np.nan])
    unlabeled = targets(frame.drop(columns="failure_event"), ["temp"], [1], 3)
    assert np.isnan(unlabeled["failure"]).all() and np.isnan(unlabeled["rul"]).all()


def test_splits_and_external_identity():
    frame = dataset()
    split, strategy = partitions(frame, None, 42)
    assert strategy == "equipment"
    sets = [set(p.unit_id) for p in split.values()]
    assert not any(a & b for i, a in enumerate(sets) for b in sets[i+1:])
    with pytest.raises(ValueError, match="distinct"):
        partitions(frame, frame, 42)
    unit = frame[frame.unit_id == "u0"]
    chunks, strategy = partitions(unit, None, 42)
    assert strategy == "chronological blocks"
    assert chunks["train"].cycle.max() < chunks["validation"].cycle.min()


def test_end_to_end_supervised_models(tmp_path):
    frame = dataset()
    result = fit_models(frame, ["temp", "vib"], tmp_path, failure_window=10, quick=True)
    bundle = load_models(tmp_path)
    assert {k: len(v) for k, v in result["tasks"].items()} == {"forecast": 5, "rul": 3, "failure": 4}
    unit = frame.query("unit_id == 'u1' and cycle <= 25")
    prediction = predict_unit(bundle, unit, explain=True)
    explanation = prediction["explanation"]
    assert 0 <= prediction["failure_probability"] <= 1
    assert abs(explanation["base_value"] + sum(row["contribution"] for row in explanation["local"])
               - explanation["output_value"]) < 1e-4
    assert prediction["rul_interval"][0] <= prediction["rul"] <= prediction["rul_interval"][1]
    assert len(prediction["forecast"]) == 8
    assert len(forecast_history(bundle, unit, "temp")) == len(unit) - 1
    fleet = predict_fleet(bundle, frame.query("cycle <= 25"))
    assert fleet["u1"]["failure_probability"] == pytest.approx(prediction["failure_probability"], abs=1e-5)


def test_no_labels_no_risk_or_rul(tmp_path):
    frame = dataset().drop(columns="rul")
    result = fit_models(frame, ["temp", "vib"], tmp_path, quick=True)
    assert set(result["unavailable"]) == {"rul", "failure"}
    p = predict_unit(load_models(tmp_path), frame.query("unit_id == 'u0'"), explain=True)
    assert p["rul"] is None and p["failure_probability"] is None and p["explanation"] is None


def test_sparse_event_log_requires_observed_negative_windows():
    frame = ordered(dataset(1, 13).drop(columns="rul"))
    frame["failure_event"] = 0.
    frame.loc[frame.cycle == 2, "failure_event"] = np.nan
    frame.loc[frame.cycle == 6, "failure_event"] = 1
    frame = frame[frame.cycle != 9].reset_index(drop=True)
    y = targets(frame, ["temp"], [1], 3)["failure"]
    # The blank at 2 and missing cycle 9 invalidate negative windows. The observed event still gives positives.
    np.testing.assert_equal(y, [np.nan, np.nan, 0, 1, 1, 1, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan])


def test_test_availability_does_not_change_training(tmp_path):
    train = dataset()
    full = dataset(2, 35)
    full["unit_id"] = "test-" + full.unit_id
    full["rul"] += 6
    first = fit_models(train, ["temp", "vib"], tmp_path / "full", test_frame=full, quick=True)
    endpoints = full.groupby("unit_id").tail(1).drop(columns="rul")
    second = fit_models(train, ["temp", "vib"], tmp_path / "short", test_frame=endpoints, quick=True)
    empty = fit_models(train, ["temp", "vib"], tmp_path / "empty", test_frame=endpoints.iloc[:0], quick=True)
    for limited in (second, empty):
        assert limited["horizons"] == first["horizons"] == [1, 3, 6, 12]
        assert limited["selected"] == first["selected"]
        for task, candidates in limited["tasks"].items():
            for a, b in zip(candidates, first["tasks"][task]):
                assert a["selection_loss"] == pytest.approx(b["selection_loss"])
                assert a["metrics"]["n"] == 0
                assert a["metrics"]["unavailable_reason"]
                assert "mae" not in a["metrics"] and "recall" not in a["metrics"]
    assert first["tasks"]["rul"][0]["metrics"]["n"] == 2
    p = predict_unit(load_models(tmp_path / "short"), endpoints.iloc[:1])
    assert p["rul"] is not None and p["failure_probability"] is not None and len(p["forecast"]) == 8


def test_imputed_readings_are_inputs_only_for_joint_forecasts(tmp_path):
    from urbanpulse.data import clean_frame

    train = dataset().drop(columns="rul")
    external = dataset(1).drop(columns="rul")
    external["unit_id"] = "held-out"
    external.loc[external.cycle == 20, "vib"] = np.nan
    external, channels, _ = clean_frame(external)
    assert pd.notna(external.loc[20, "vib"])
    y = targets(external, channels, [1, 3], 10)["forecast"]
    assert np.isnan(y[19, 1]) and np.isnan(y[17, 3])
    assert np.isfinite(y[19, 0]) and np.isfinite(y[17, 2])
    metrics = fit_models(train, channels, tmp_path, test_frame=external, quick=True)
    for row in metrics["tasks"]["forecast"]:
        # 40 readings - 12 max horizon - 4 positions whose target window uses the missing observation.
        assert row["metrics"]["n"] == 24
    model = load_models(tmp_path)
    at_gap = next(p for p in forecast_history(model, external, "vib") if p["cycle"] == 20)
    assert at_gap["actual"] is None and np.isfinite(at_gap["predicted"])
    retained = next(p for p in forecast_history(model, external, "temp") if p["cycle"] == 20)
    assert retained["actual"] == pytest.approx(external.loc[20, "temp"])
