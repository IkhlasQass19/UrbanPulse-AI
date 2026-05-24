from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from urbanpulse.anomaly import METHODS, fit_anomalies, load_anomalies, score_anomalies
from urbanpulse.data import clean_frame

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    frame, sensors, _ = clean_frame(pd.read_csv(ROOT / "data/demo.csv"))
    target = tmp_path_factory.mktemp("model")
    fit_anomalies(frame, sensors, target, epochs=1)
    return load_anomalies(target), frame


def test_demo_joint_shift_without_univariate_excursion(demo):
    bundle, frame = demo
    group = frame[frame.unit_id.eq("DEMO-001")]
    output = score_anomalies(bundle, group)
    events = group.event.astype(bool).to_numpy()
    joint = np.array([r["collective_alert"] for r in output["timeline"]])
    single = np.array([r["individual_alert"] for r in output["timeline"]])
    assert joint[events].mean() > .8 and single[events].sum() == 0
    assert len(output["heatmap"]["current"]) == 4 and set(output["scores"]) == set(METHODS)
    assert all(np.isfinite(output["scores"][m]) for m in METHODS)


def test_future_cycles_cannot_change_previous_scores(demo):
    bundle, frame = demo
    group = frame[frame.unit_id.eq("DEMO-003")]
    first = score_anomalies(bundle, group.iloc[:100], full=False)
    whole = score_anomalies(bundle, group, full=False)
    assert whole["timeline"][:100] == first["timeline"]


def test_reference_calibration_overlap_rejected(demo, tmp_path):
    _, frame = demo
    frame = frame.copy()
    frame.loc[frame.unit_id.eq("CAL-001"), "unit_id"] = "REF-001"
    with pytest.raises(ValueError, match="disjoint"):
        fit_anomalies(frame, ["power_kw", "temperature_c"], tmp_path)


def test_legacy_x86_uses_portable_lstm(monkeypatch):
    """The oneDNN LSTM kernel faults on an x86 CPU with no AVX capability."""
    from importlib import reload
    from urbanpulse import torch_runtime

    backend = torch_runtime.torch.backends
    monkeypatch.setattr(backend.mkldnn, "enabled", True)
    monkeypatch.setattr(torch_runtime.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(backend.cpu, "get_cpu_capability", lambda: "NO AVX")
    reload(torch_runtime)
    assert not backend.mkldnn.enabled
