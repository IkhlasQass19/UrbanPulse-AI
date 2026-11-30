"""Validate long-format sensor observations without learning from future readings."""
from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

MAX_BYTES = 20 * 1024 * 1024
MAX_ROWS = 175_000
MAX_SENSORS = 64
ALIASES = {"equipment_id": "unit_id", "engine_id": "unit_id", "unit": "unit_id",
           "datetime": "timestamp", "time_stamp": "timestamp", "remaining_useful_life": "rul"}
RESERVED = {"unit_id", "cycle", "timestamp", "rul", "event", "event_id", "failure",
            "failure_label", "failed", "stage", "split", "anomaly", "anomaly_label",
            "reference_cycle", "dataset", "label", "target", "status", "health_score",
            "risk", "risk_level", "failure_probability", "equipment_type", "location", "imputed_sensors"}
RESERVED_PREFIXES = ("setting_", "target_", "label_", "failure_", "event_", "predicted_", "is_", "synthetic_")


def _column_name(raw: object) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", str(raw).strip().lower()).strip("_")
    if not key:
        raise ValueError("Each column needs a name.")
    return ALIASES.get(key, key)


def _mask_imputed(readings: pd.DataFrame, source: pd.DataFrame) -> pd.DataFrame:
    """Restore original gaps for the requested channels in a freshly constructed numeric frame."""
    if "imputed_sensors" in source:
        provenance = source["imputed_sensors"].fillna("").astype(str)
        tagged = provenance[provenance != ""]
        for names, rows in tagged.groupby(tagged, sort=False).groups.items():
            columns = [name for name in names.split(",") if name in readings.columns]
            if columns:
                readings.loc[rows, columns] = np.nan
    return readings


def observed_readings(frame: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Return measured values only. Carried-forward inputs never serve as observed outcomes."""
    readings = frame[sensors].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return _mask_imputed(readings, frame)


def clean_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict]:
    """Canonicalize keys and forward-fill *within* each ordered unit. Leading gaps stay missing."""
    if frame.empty or len(frame) > MAX_ROWS:
        raise ValueError(f"Provide between 1 and {MAX_ROWS:,} observations.")
    if len(frame.columns) > MAX_SENSORS + 30:
        raise ValueError("Too many columns.")
    df = frame.copy()
    columns = [_column_name(c) for c in df.columns]
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate column names after normalization.")
    df.columns = columns
    if "unit_id" not in df or not {"timestamp", "cycle"}.intersection(df.columns):
        raise ValueError("Provide unit_id (or equipment_id) and either cycle or timestamp.")
    df["unit_id"] = df["unit_id"].astype("string").str.strip()
    valid = df["unit_id"].notna() & df["unit_id"].ne("")
    if "timestamp" in df:
        times = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce", utc=True)
        df["timestamp"] = times
    ordinal = "cycle" not in df
    if ordinal:
        valid &= df["timestamp"].notna()
    else:
        cycles = pd.to_numeric(df["cycle"], errors="coerce")
        valid &= np.isfinite(cycles) & cycles.ge(0) & cycles.lt(2**53) & cycles.mod(1).eq(0)
        df["cycle"] = cycles
    discarded_keys = int((~valid).sum())
    df = df.loc[valid].copy()
    if df.empty:
        raise ValueError("No valid equipment and time keys.")
    time_key = "timestamp" if ordinal else "cycle"
    duplicates = int(df.duplicated(["unit_id", time_key], keep="last").sum())
    df = df.drop_duplicates(["unit_id", time_key], keep="last")
    df = df.sort_values(["unit_id", time_key], kind="stable").reset_index(drop=True)
    if ordinal:
        df["cycle"] = df.groupby("unit_id", sort=False).cumcount() + 1
    df["cycle"] = df["cycle"].astype("int64")
    ignored = []
    sensors = []
    converted = {}
    for key in columns:
        if key in RESERVED or key.startswith(RESERVED_PREFIXES):
            continue
        val = pd.to_numeric(df[key], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        if val.notna().any():
            sensors.append(key)
            converted[key] = val
        else:
            ignored.append(key)
    if not 2 <= len(sensors) <= MAX_SENSORS:
        raise ValueError(f"Provide 2 to {MAX_SENSORS} numeric sensor channels.")
    sensor_frame = _mask_imputed(pd.DataFrame(converted, index=df.index), df)
    missing_mask = sensor_frame.isna()
    missing = missing_mask.sum()
    if missing.any():
        provenance = pd.Series("", index=df.index, dtype=object)
        for col in missing[missing > 0].index:
            affected = missing_mask[col]
            provenance.loc[affected] = provenance.loc[affected] + "," + col
        df["imputed_sensors"] = provenance.str.lstrip(",")
    elif "imputed_sensors" in df:
        df = df.drop(columns="imputed_sensors")
    filled = sensor_frame.groupby(df["unit_id"], sort=False).ffill()
    for col in sensors:
        df[col] = filled[col]
    if "rul" in df:
        parsed = pd.to_numeric(df["rul"], errors="coerce")
        if (df["rul"].notna() & (~np.isfinite(parsed) | parsed.lt(0))).any():
            raise ValueError("rul must contain nonnegative finite values or blanks.")
        df["rul"] = parsed
    if "timestamp" in df:
        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    quality = {"input_rows": len(frame), "rows": len(df), "units": int(df.unit_id.nunique()),
               "sensors": len(sensors), "duplicates_removed": duplicates,
               "invalid_keys_removed": discarded_keys, "missing_cells": int(missing.sum()),
               "missing_by_sensor": missing.astype(int).to_dict(),
               "forward_filled": int(missing.sum() - filled.isna().sum().sum()),
               "leading_gaps": int(filled.isna().sum().sum()), "ignored_columns": ignored,
               "constant_channels": [c for c in sensors if filled[c].nunique() <= 1],
               "cycle_definition": "observation index" if ordinal else "supplied cycle"}
    return df, sensors, quality


def parse_upload(data: bytes, filename: str) -> tuple[pd.DataFrame, list[str], dict]:
    """Read a UTF-8 CSV or a JSON array of records, preserving zero-padded IDs."""
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Dataset size must be between 1 byte and 20 MiB.")
    suffix = Path(filename).suffix.lower()
    try:
        content = data.decode("utf-8-sig")
        if suffix == ".csv":
            header = next(csv.reader(io.StringIO(content)), [])
            if len(set(_column_name(c) for c in header)) != len(header):
                raise ValueError("Duplicate CSV column names.")
            frame = pd.read_csv(io.StringIO(content), dtype=str, nrows=MAX_ROWS + 1)
        elif suffix == ".json":
            records = json.loads(content)
            if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
                raise ValueError("Provide a JSON array of observation records.")
            frame = pd.DataFrame.from_records(records)
        else:
            raise ValueError("Only .csv and .json datasets are supported.")
    except (UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError, json.JSONDecodeError) as exc:
        raise ValueError("The file could not be read as a UTF-8 CSV or JSON dataset.") from exc
    return clean_frame(frame)
