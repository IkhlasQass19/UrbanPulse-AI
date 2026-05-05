"""Coordinate immutable model snapshots, replay data and durable job state."""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import pandas as pd
from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import IntegrityError

from .data import clean_frame, parse_upload
from .storage import Alert, Base, Dataset, Job, ROOT, STATE, Session, engine, fields

log = logging.getLogger("urbanpulse")
BUILTINS = {
    "fd001": ("NASA C-MAPSS FD001", "Industrial benchmark", "Independent test fleet from NASA’s simulated turbofan degradation benchmark. One operating condition and one high-pressure compressor fault mode."),
    "demo": ("Collective anomaly replay", "Synthetic demonstration", "Seeded temperature, vibration, power and pressure readings. Replay includes three injected coordination changes and one unaffected control unit."),
}


class Problem(Exception):
    def __init__(self, status: int, message: str):
        self.status, self.message = status, message
        super().__init__(message)


def records(frame: pd.DataFrame) -> list:
    return json.loads(frame.to_json(orient="records", double_precision=12, date_format="iso"))


def artifact_dir(dataset_id: str, version: str) -> Path:
    source = ROOT / "artifacts" if version == "bundled" else STATE / "artifacts"
    return source / dataset_id / version


@lru_cache(maxsize=8)
def replay(dataset_id: str) -> pd.DataFrame:
    files = {"fd001": ROOT / "data/fd001_test.csv", "demo": ROOT / "data/demo.csv"}
    filename = files.get(dataset_id, STATE / "uploads" / f"{dataset_id}.csv")
    frame = pd.read_csv(filename, dtype={"unit_id": str})
    if dataset_id == "demo":
        frame = frame.loc[frame.split == "replay"]
    return frame.sort_values(["unit_id", "cycle"], kind="stable").reset_index(drop=True)


def dataset_record(identifier, name, kind, description, frame, sensors, quality, version=None):
    return dict(id=identifier, name=name, kind=kind, description=description, rows=len(frame),
                units=int(frame.unit_id.nunique()), sensors=sensors, quality=quality,
                preview=records(frame.head(6)), version=version)


def initialize() -> None:
    Base.metadata.create_all(engine)
    # This service is deployed with one application process and one training worker.
    with Session.begin() as db:
        db.execute(update(Job).where(Job.status.in_(["queued", "running"])).values(
            status="failed", error="The service restarted before training finished. The previous model is still active."))
        for key, (name, kind, desc) in BUILTINS.items():
            datafile = ROOT / "data" / ("fd001_test.csv" if key == "fd001" else "demo.csv")
            if not datafile.exists():
                continue
            model = artifact_dir(key, "bundled")
            ready = (model / "metrics.json").exists() and (model / "anomaly.joblib").exists()
            existing = db.get(Dataset, key)
            if existing:
                if ready and not existing.version:
                    existing.version = "bundled"
                continue
            frame, sensors, quality = clean_frame(replay(key))
            db.add(Dataset(**dataset_record(key, name, kind, desc, frame, sensors, quality,
                                           "bundled" if ready else None)))


def warm_releases() -> None:
    """Load the active benchmark estimators before advertising service readiness."""
    with Session() as db:
        rows = db.scalars(select(Dataset).where(Dataset.id.in_(BUILTINS), Dataset.version.is_not(None))).all()
    for row in rows:
        bundles(artifact_dir(row.id, row.version))


def dataset(identifier: str) -> Dataset:
    with Session() as db:
        row = db.get(Dataset, identifier)
        if row is None:
            raise Problem(404, "Unknown dataset. Choose an available dataset.")
        return row


def meta(row):
    return {**fields(row), "trained": row.version is not None}


def upload(payload: bytes, filename: str) -> dict:
    if Path(filename).suffix.lower() not in {".csv", ".json"}:
        raise ValueError("Only .csv and .json datasets are supported.")
    identifier = "upload-" + sha256(payload).hexdigest()[:20]
    with Session() as db:
        prior = db.get(Dataset, identifier)
        if prior:
            return meta(prior)
    frame, sensors, quality = parse_upload(payload, filename)
    if frame.unit_id.str.len().max() > 128 or frame.unit_id.str.contains(r"[/\\\x00-\x1f]", regex=True).any():
        raise ValueError("Equipment IDs must fit in 128 characters and use printable characters without slashes.")
    directory = STATE / "uploads"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{identifier}.csv"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as f:
        try:
            frame.to_csv(f, index=False)
            f.flush()
            os.replace(f.name, target)
        finally:
            Path(f.name).unlink(missing_ok=True)
    values = dataset_record(identifier, Path(filename).name[:160], "Uploaded dataset",
                            "User-supplied sensor observations.", frame, sensors, quality)
    with Session.begin() as db:
        db.execute(insert(Dataset).values(**values).on_conflict_do_nothing(index_elements=["id"]))
    return meta(dataset(identifier))


def require_model(row: Dataset) -> Path:
    if not row.version:
        raise Problem(409, "Train a model for this dataset in Data management.")
    return artifact_dir(row.id, row.version)


@lru_cache(maxsize=6)
def bundles(directory: Path):
    from .models import load_models
    from .anomaly import load_anomalies
    return load_models(directory), load_anomalies(directory)


def unit_data(row: Dataset, unit_id: str, end_cycle=None, overrides=None) -> pd.DataFrame:
    frame = replay(row.id)
    unit = frame.loc[frame.unit_id == unit_id]
    if unit.empty:
        raise Problem(404, "Equipment was not found in the selected dataset.")
    if end_cycle is not None:
        unit = unit.loc[unit.cycle <= end_cycle]
    if unit.empty:
        raise Problem(422, "The selected cycle precedes this equipment’s first observation.")
    if overrides:
        if not set(overrides) <= set(row.sensors):
            raise Problem(422, "A what-if override names an unknown sensor.")
        unit = unit.copy()
        for col, value in overrides.items():
            unit.loc[unit.index[-1], col] = value
    return unit


def metrics(directory: Path) -> dict:
    return json.loads((directory / "metrics.json").read_text())


@lru_cache(maxsize=12)
def evidence_version(directory: Path) -> str:
    """Identify the trained files backing a replay, including offline replacements after restart."""
    if directory.name != "bundled":
        return directory.name
    digest = sha256()
    for name in ("models.joblib", "anomaly.joblib"):
        with (directory / name).open("rb") as source:
            for block in iter(lambda: source.read(1 << 20), b""):
                digest.update(block)
    return "bundled-" + digest.hexdigest()[:16]


def compute_snapshot(frame: pd.DataFrame, directory: Path | None) -> dict:
    from .models import predict_fleet
    from .anomaly import score_anomalies
    estimate, anomaly_bundle = {}, None
    if directory:
        supervised, anomaly_bundle = bundles(directory)
        estimate = predict_fleet(supervised, frame)
    equipment, alerts = [], []
    for key, unit in frame.groupby("unit_id", sort=True):
        p = estimate.get(key, {})
        timeline = score_anomalies(anomaly_bundle, unit, full=False)["timeline"] if directory else []
        latest = timeline[-1] if timeline else {}
        risk = p.get("failure_probability")
        # Health is an interpretable complement to near-term model risk.
        equipment.append(dict(id=key, name=str(key), cycle=int(unit.cycle.iloc[-1]),
                              health=round(100 * (1 - risk), 1) if risk is not None else None,
                              risk_level=p.get("risk_level"), failure_probability=risk, rul=p.get("rul"),
                              anomaly=(latest["kind"] != "normal") if latest else None,
                              collective_score=latest.get("collective_score")))
        if p.get("risk_level") in ("High", "Critical"):
            alerts.append(dict(unit_id=key, cycle=int(unit.cycle.iloc[-1]), severity=p["risk_level"],
                               kind="Failure risk", message=f"Estimated failure probability is {risk:.1%} within the model horizon."))
        last_kind = "normal"
        for point in timeline:
            kind = point["kind"]
            if kind != "normal" and kind != last_kind:
                alerts.append(dict(unit_id=key, cycle=point["cycle"], severity=point["severity"],
                                   kind=f"{kind.title()} anomaly",
                                   message=f"{kind.title()} detector crossed its reference threshold."))
            last_kind = kind
    return {"equipment": equipment, "alerts": alerts, "evidence_version": evidence_version(directory) if directory else None}


def persist_alerts(db, dataset_id: str, version: str, rows: list[dict]) -> None:
    """Use stable IDs so regenerating a snapshot preserves existing acknowledgements."""
    for start in range(0, len(rows), 90):
        batch = []
        for row in rows[start:start + 90]:
            key = json.dumps([dataset_id, version, row["unit_id"], row["cycle"], row["kind"]])
            batch.append(dict(**row, id=sha256(key.encode()).hexdigest()[:24],
                              dataset_id=dataset_id, version=version))
        db.execute(insert(Alert).values(batch).on_conflict_do_nothing(index_elements=["id"]))


@lru_cache(maxsize=12)
def snapshot(dataset_id: str, version: str | None) -> dict:
    directory = artifact_dir(dataset_id, version) if version else None
    path = directory / "fleet.json" if directory else None
    result = json.loads(path.read_text()) if path and path.exists() else None
    evidence = evidence_version(directory) if directory else None
    if result is None or result.get("evidence_version") != evidence:
        result = compute_snapshot(replay(dataset_id), directory)
    if evidence:
        with Session.begin() as db:
            persist_alerts(db, dataset_id, evidence, result["alerts"])
    return result


def training_data(dataset_id):
    if dataset_id == "fd001":
        return pd.read_csv(ROOT / "data/fd001_train.csv"), replay(dataset_id)
    if dataset_id == "demo":
        frame = pd.read_csv(ROOT / "data/demo.csv")
        return frame.loc[frame.split != "replay"], replay(dataset_id)
    return replay(dataset_id), None


def start_job(row: Dataset, window: int) -> Job:
    job = Job(id=uuid4().hex, dataset_id=row.id, failure_window=window, status="queued")
    try:
        with Session.begin() as db:
            db.add(job)
    except IntegrityError as e:
        raise Problem(409, "This dataset already has a queued or running training job.") from e
    return job


def train(job_id: str) -> None:
    """Write a private artifact version and publish its pointer in one transaction."""
    try:
        from .anomaly import fit_anomalies
        from .models import fit_models
        with Session.begin() as db:
            job = db.get(Job, job_id)
            job.status = "running"
            row = db.get(Dataset, job.dataset_id)
        train_frame, test = training_data(row.id)
        directory = artifact_dir(row.id, job_id)
        directory.mkdir(exist_ok=False, parents=True)
        fit_models(train_frame, row.sensors, directory, failure_window=job.failure_window, test_frame=test)
        fit_anomalies(train_frame, row.sensors, directory)
        result = compute_snapshot(replay(row.id), directory)
        (directory / "fleet.json").write_text(json.dumps(result, allow_nan=False))
        with Session.begin() as db:
            persist_alerts(db, row.id, job_id, result["alerts"])
            db.get(Dataset, row.id).version = job_id
            db.get(Job, job_id).status = "succeeded"
        log.info("Published version %s for dataset %s", job_id, row.id)
    except Exception as exc:
        log.exception("Training job %s failed", job_id)
        message = str(exc) if isinstance(exc, ValueError) else "Training failed. See the service log for details."
        with Session.begin() as db:
            db.get(Job, job_id).status = "failed"
            db.get(Job, job_id).error = message[:500]
