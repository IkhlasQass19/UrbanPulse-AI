import io

import pandas as pd
import pytest

from urbanpulse.data import clean_frame, parse_upload


def test_ordered_cleaning_never_uses_future_or_other_units():
    raw = pd.DataFrame({"unit_id": ["B", "A", "A", "A", "A", "A"], "cycle": [1, 3, 2, 1, 2, None],
                        "temp": [None, None, 10, None, 12, 666], "power": [1, 2, 3, 4, 5, 6],
                        "rul": [10, 5, 6, 7, 6, 9], "failure_label": [0, 0, 1, 0, 1, 0]})
    clean, sensors, quality = clean_frame(raw)
    assert sensors == ["temp", "power"]
    assert clean.cycle.tolist() == [1, 2, 3, 1]
    assert pd.isna(clean.temp.iloc[0]) and pd.isna(clean.temp.iloc[-1])
    assert clean.temp.iloc[1:3].tolist() == [12, 12]
    assert quality["duplicates_removed"] == quality["forward_filled"] == quality["invalid_keys_removed"] == 1


def test_timestamp_upload_preserves_identity_and_orders_timezones():
    data = b"equipment_id,timestamp,a,b\n001,2022-01-02T00:00:00Z,3,4\n001,2022-01-02T00:01:00+01:00,2,3\n001,bad,7,9"
    frame, sensors, report = parse_upload(data, "stream.csv")
    assert list(frame.unit_id) == ["001", "001"] and list(frame.a) == [2, 3]
    assert report["cycle_definition"] == "observation index" and sensors == ["a", "b"]
    assert parse_upload(b'[{"unit":"a","cycle":1,"a":7,"b":1}]', "demo.json")[0].shape == (1, 4)


@pytest.mark.parametrize("data,name", [(b"{}", "x.json"), (b"a,a", "x.csv"), (b"{}", "x.py"),
                                       (b"unit_id,cycle,x,y,rul\nU,1,2,3,-5", "x.csv")])
def test_rejected_inputs(data, name):
    with pytest.raises(ValueError):
        parse_upload(data, name)


def test_imputation_provenance_survives_reclean_and_csv_round_trip():
    from urbanpulse.data import observed_readings
    payload = b"unit_id,cycle,Temp C,Force\nA,1,,2\nA,2,7,4\nA,3,,\nA,4,9,\n"
    clean, channels, report = parse_upload(payload, "gaps.csv")
    expected = ["temp_c", "", "temp_c,force", "force"]
    assert channels == ["temp_c", "force"]
    assert clean["imputed_sensors"].tolist() == expected
    assert clean.loc[2, channels].tolist() == [7., 4.]
    restored = observed_readings(clean, channels)
    assert restored.isna().sum().sum() == 4
    assert pd.isna(restored.loc[2, "temp_c"])
    for normalized in [clean, pd.read_csv(io.StringIO(clean.to_csv(index=False)))]:
        again, again_channels, quality = clean_frame(normalized)
        assert again_channels == channels
        assert again.imputed_sensors.tolist() == expected
        assert quality["missing_cells"] == report["missing_cells"]
        assert quality["forward_filled"] == report["forward_filled"]
        pd.testing.assert_frame_equal(observed_readings(again, channels), restored)
