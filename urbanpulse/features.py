"""Forward-only feature preparation. Every learned transformation is fitted on training units."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from .data import observed_readings


def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    if not {"unit_id", "cycle"}.issubset(frame):
        raise ValueError("Sensor data requires unit_id and cycle.")
    data = frame.copy()
    data["cycle"] = pd.to_numeric(data.cycle, errors="coerce").replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=["unit_id", "cycle"])
    data["unit_id"] = data.unit_id.astype(str)
    return data.sort_values(["unit_id", "cycle"], kind="stable").drop_duplicates(
        ["unit_id", "cycle"], keep="last"
    ).reset_index(drop=True)


def partitions(frame: pd.DataFrame, external: pd.DataFrame | None, seed: int):
    """Partition complete trajectories when feasible, otherwise use disjoint chronological blocks."""
    frame = ordered(frame)
    names = ["train", "validation", "calibration"] + ([] if external is not None else ["test"])
    groups = frame.unit_id.unique().copy()
    units_split = len(groups) >= len(names)
    np.random.default_rng(seed).shuffle(groups)
    ratios = [0.70, 0.85] if external is not None else [0.55, 0.70, 0.85]

    def cuts(length):
        if length < len(names):
            return None
        return [
            max(i + 1, min(length - len(names) + i + 1, int(length * ratio)))
            for i, ratio in enumerate(ratios)
        ]

    if units_split:
        split = {k: frame[frame.unit_id.isin(g)].copy() for k, g in zip(names, np.split(groups, cuts(len(groups))))}
    else:
        parts = {k: [] for k in names}
        for _, unit in frame.groupby("unit_id", sort=False):
            boundaries = cuts(len(unit))
            if boundaries is None:
                continue
            for name, ix in zip(names, np.split(np.arange(len(unit)), boundaries)):
                parts[name].append(unit.iloc[ix])
        if any(not chunks for chunks in parts.values()):
            raise ValueError("More observations are needed for independent train, validation, calibration and test sets.")
        split = {k: pd.concat(chunks) for k, chunks in parts.items()}
    if external is not None:
        split["test"] = ordered(external)
        overlap = set(split["test"].unit_id) & set(frame.unit_id)
        if overlap:
            raise ValueError("External test equipment IDs must be distinct from training equipment IDs.")
    return {k: ordered(v) for k, v in split.items()}, "equipment" if units_split else "chronological blocks"


@dataclass
class Features:
    sensors: list[str]
    medians: pd.Series
    pairs: list[tuple[str, str]]
    centers: pd.Series
    scales: pd.Series

    @classmethod
    def fit(cls, frame, candidates):
        raw = frame[candidates].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        sensors = [s for s in candidates if raw[s].nunique() > 1 and raw[s].std() > 1e-8]
        if not sensors:
            raise ValueError("At least one sensor must vary across training observations.")
        # Prefer relationships supported by training observations. Validation and test never set feature definitions.
        corr = raw[sensors].corr().abs().fillna(0)
        pairs = sorted(combinations(sensors, 2), key=lambda p: -corr.loc[p[0], p[1]])[:6]
        transformer = cls(sensors, raw[sensors].median(), pairs, pd.Series(dtype=float), pd.Series(dtype=float))
        values = transformer.raw(frame)
        transformer.centers = values.median()
        iqr = values.quantile(.75) - values.quantile(.25)
        transformer.scales = iqr.where(iqr > 1e-8, values.std()).fillna(1).clip(lower=1e-8)
        return transformer

    def raw(self, frame):
        source = frame[self.sensors].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        group = frame.unit_id
        current = source.groupby(group, sort=False).ffill(limit=5).fillna(self.medians)
        g = current.groupby(group, sort=False)
        lag = g.shift(1).fillna(current)
        means = g.rolling(8, min_periods=1).mean().droplevel(0).reindex(current.index)
        stds = g.rolling(8, min_periods=2).std().droplevel(0).reindex(current.index).fillna(0)
        elapsed = frame.groupby("unit_id", sort=False).cycle.diff().fillna(1).clip(lower=1e-8)
        extra = {}
        for a, b in self.pairs:
            pair = pd.concat([
                chunk[a].rolling(12, min_periods=4).corr(chunk[b])
                for _, chunk in current.groupby(group, sort=False)
            ])
            # Near-constant windows can produce unstable sample correlations.
            extra[f"corr({a},{b})"] = pair.replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1, 1)
        return pd.concat([
            current, lag.add_suffix("_lag1"), means.add_suffix("_mean8"), stds.add_suffix("_std8"),
            (current - lag).div(elapsed, axis=0).add_suffix("_rate"), pd.DataFrame(extra, index=frame.index)
        ], axis=1)

    def transform(self, frame):
        # Robust scaling and clipping constrain isolated spikes without smoothing the future into the past.
        if frame.empty:
            return np.empty((0, len(self.centers)), dtype=np.float32)
        return np.ascontiguousarray(((self.raw(frame) - self.centers) / self.scales).clip(-12, 12), dtype=np.float32)


def targets(frame: pd.DataFrame, sensors: list[str], horizons: list[int], window: int):
    groups = frame.groupby("unit_id", sort=False)
    observations = observed_readings(frame, sensors).groupby(frame.unit_id, sort=False)
    forecast = np.concatenate([
        observations.shift(-h).to_numpy(dtype=np.float32)
        for h in horizons
    ], axis=1) if horizons else np.empty((len(frame), 0), dtype=np.float32)
    rul = pd.to_numeric(frame.get("rul", pd.Series(np.nan, index=frame.index)), errors="coerce")
    rul = rul.where((rul >= 0) & np.isfinite(rul))
    failure = (rul <= window).astype(float).where(rul.notna())
    # An explicitly observed binary event can label a future window. Censored tails remain unknown.
    event_column = next((name for name in ("failure_event", "failure") if name in frame), None)
    if event_column:
        for _, unit in groups:
            events = pd.to_numeric(unit[event_column], errors="coerce")
            if (unit[event_column].notna() & events.isna()).any() or not events.dropna().isin([0, 1]).all():
                raise ValueError(f"{event_column} must contain binary event flags or missing values.")
            cycles = unit.cycle.to_numpy()
            confirmed = events.eq(1).fillna(False).to_numpy(dtype=bool)
            event_times = cycles[confirmed]
            i = np.searchsorted(event_times, cycles, side="right")
            until = np.append(event_times, np.inf)[i] - cycles
            # A positive requires an observed event. A negative requires an explicitly observed
            # zero at every integer cycle in the future window, including when the log has gaps.
            observed_zero = events.eq(0).fillna(False).to_numpy(dtype=int)
            prefix = np.r_[0, observed_zero.cumsum()]
            end = np.searchsorted(cycles, cycles + window, side="right")
            normal_count = prefix[end] - prefix[np.arange(len(unit)) + 1]
            complete = (normal_count == window) & np.equal(cycles, np.floor(cycles)).all()
            label = np.where(until <= window, 1.0, np.where(complete, 0.0, np.nan))
            label[confirmed] = np.nan
            failure.loc[unit.index] = failure.loc[unit.index].fillna(pd.Series(label, index=unit.index))
    # The failure state itself is outside the early-warning task.
    failure = failure.mask(rul == 0)
    return {"forecast": forecast, "rul": rul.to_numpy(dtype=np.float32), "failure": failure.to_numpy(dtype=np.float32)}


def sequence_indices(frame: pd.DataFrame, length: int):
    row = np.arange(len(frame))
    start = row - frame.groupby("unit_id", sort=False).cumcount().to_numpy()
    return np.maximum(row[:, None] - np.arange(length - 1, -1, -1), start[:, None])
