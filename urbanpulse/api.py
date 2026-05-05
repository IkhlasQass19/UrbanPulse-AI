"""UrbanPulse REST application. Start with uvicorn urbanpulse.api:app."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import logging
from typing import Annotated

from fastapi import APIRouter, FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from sqlalchemy import select

from . import service as svc
from .data import MAX_BYTES
from .storage import Alert, Dataset, Job, ROOT, Session, fields
from .schemas import FailureEstimate, Fleet, RemainingLifeEstimate, SensorForecast

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("urbanpulse")
router = APIRouter()


@asynccontextmanager
async def lifespan(app: FastAPI):
    svc.initialize()
    svc.warm_releases()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="training") as executor:
        app.state.executor = executor
        yield


app = FastAPI(title="UrbanPulse AI", version="1.0.0", lifespan=lifespan,
              description="Versioned infrastructure model inference, benchmark replays, and local training. Cycles represent observations in FD001.")
DatasetId = Annotated[str, Query(min_length=1, max_length=80)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Selection(Input):
    dataset_id: str = Field("fd001", min_length=1, max_length=80)
    unit_id: str = Field(min_length=1, max_length=128)
    end_cycle: int | None = Field(None, ge=0)
    overrides: dict[str, FiniteFloat] = Field(default_factory=dict, max_length=64)


class Detection(Selection):
    threshold_multiplier: float = Field(1.0, ge=0.25, le=5.0)


class Training(Input):
    dataset_id: str = Field(min_length=1, max_length=80)
    failure_window: int = Field(20, ge=1, le=1000)


class Acknowledgement(Input):
    acknowledged: bool


@app.exception_handler(svc.Problem)
async def problem(_: Request, exc: svc.Problem):
    return JSONResponse({"error": {"message": exc.message, "status": exc.status}}, status_code=exc.status)


@app.exception_handler(ValueError)
async def invalid_data(_: Request, exc: ValueError):
    return JSONResponse({"error": {"message": str(exc), "status": 422}}, status_code=422)


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, exc: RequestValidationError):
    issues = [{"field": ".".join(map(str, e["loc"])), "message": e["msg"]} for e in exc.errors()]
    return JSONResponse({"error": {"message": "Invalid request.", "issues": issues, "status": 422}}, status_code=422)


@app.exception_handler(Exception)
async def internal_error(_: Request, exc: Exception):
    log.exception("Application request failed", exc_info=exc)
    return JSONResponse({"error": {"message": "The request failed. Check the application log.", "status": 500}}, status_code=500)


@router.get("/health", tags=["System"])
def health():
    with Session() as db:
        datasets = db.scalars(select(Dataset)).all()
    return {"status": "ok", "datasets": len(datasets), "trained_datasets": sum(x.version is not None for x in datasets)}


@router.get("/datasets", tags=["Data"])
def datasets():
    with Session() as db:
        return {"datasets": [svc.meta(row) for row in db.scalars(select(Dataset).order_by(Dataset.created_at, Dataset.id))]}


@router.post("/datasets/upload", status_code=201, tags=["Data"])
def upload_dataset(file: UploadFile = File(...)):
    """Upload a CSV or JSON array. Re-uploading identical bytes reuses the dataset."""
    payload = file.file.read(MAX_BYTES + 1)
    return svc.upload(payload, file.filename or "dataset")


@router.post("/models/train", status_code=202, tags=["Models"])
def train_model(body: Training, request: Request):
    row = svc.dataset(body.dataset_id)
    job = svc.start_job(row, body.failure_window)
    request.app.state.executor.submit(svc.train, job.id)
    return fields(job)


@router.get("/jobs/{job_id}", tags=["Models"])
def job_status(job_id: str):
    with Session() as db:
        job = db.get(Job, job_id)
        if job is None:
            raise svc.Problem(404, "Unknown training job.")
        return fields(job)


@router.get("/models/performance", tags=["Models"])
def performance(dataset_id: DatasetId = "fd001"):
    row = svc.dataset(dataset_id)
    directory = svc.require_model(row)
    report = svc.metrics(directory)
    ameta = svc.bundles(directory)[1]["meta"]
    return {**report, "artifact_version": row.version, "dataset_id": row.id, "anomaly": ameta}


@router.get("/models/versions", tags=["Models"])
def versions(dataset_id: DatasetId = "fd001"):
    row = svc.dataset(dataset_id)
    with Session() as db:
        versions = [fields(job) for job in db.scalars(select(Job).where(Job.dataset_id == row.id).order_by(Job.created_at.desc()))]
    return {"active": row.version, "bundled": (svc.artifact_dir(row.id, "bundled") / "metrics.json").exists(), "jobs": versions}


@router.get("/equipment", response_model=Fleet, tags=["Equipment"])
def equipment(dataset_id: DatasetId = "fd001"):
    row = svc.dataset(dataset_id)
    result = svc.snapshot(row.id, row.version)
    report = svc.metrics(svc.require_model(row)) if row.version else {}
    selected = report.get("selected", {}).get("failure")
    entry = next((r for r in report.get("tasks", {}).get("failure", []) if r["model"] == selected), {})
    return {"equipment": result["equipment"], "version": row.version, "failure_window": report.get("failure_window"),
            "decision_threshold": entry.get("metrics", {}).get("threshold")}


@router.get("/equipment/{unit_id}", tags=["Equipment"])
@router.get("/equipment/{unit_id}/health", tags=["Equipment"])
def equipment_detail(unit_id: str, dataset_id: DatasetId = "fd001"):
    row = svc.dataset(dataset_id)
    result = next((u for u in svc.snapshot(row.id, row.version)["equipment"] if u["id"] == unit_id), None)
    if not result:
        raise svc.Problem(404, "Equipment was not found in the selected dataset.")
    return {**result, "version": row.version, "health_definition": "100 × (1 − estimated failure probability)"}


@router.get("/equipment/{unit_id}/sensors", tags=["Equipment"])
def sensors(unit_id: str, dataset_id: DatasetId = "fd001", limit: int = Query(300, ge=1, le=4000),
            end_cycle: int | None = Query(None, ge=0), sensor: str | None = None):
    row = svc.dataset(dataset_id)
    unit = svc.unit_data(row, unit_id, end_cycle)
    columns = ["cycle", *(c for c in ("timestamp", "imputed_sensors") if c in unit), *row.sensors]
    result = {"unit_id": unit_id, "sensors": row.sensors, "readings": svc.records(unit.tail(limit)[columns]),
              "version": row.version, "forecast_history": []}
    if sensor:
        if sensor not in row.sensors:
            raise svc.Problem(422, "Unknown sensor.")
        if row.version:
            from .models import forecast_history
            model = svc.bundles(svc.require_model(row))[0]
            result["forecast_history"] = forecast_history(model, unit, sensor)[-limit:]
    if row.id in svc.BUILTINS:
        catalog = json.loads((ROOT / "data/sensor_catalog.json").read_text())
        result["catalog"] = {key: catalog[key] for key in row.sensors if key in catalog}
    return result


@router.get("/equipment/{unit_id}/degradation", tags=["Equipment"])
def degradation(unit_id: str, dataset_id: DatasetId = "fd001", end_cycle: int | None = Query(None, ge=0)):
    """Modelled RUL by cycle, with a reference target only when supplied by the dataset."""
    from .models import degradation_history
    row = svc.dataset(dataset_id)
    model = svc.bundles(svc.require_model(row))[0]
    unit = svc.unit_data(row, unit_id, end_cycle)
    history = degradation_history(model, unit)
    errors = [abs(point["rul"] - point["benchmark_rul"]) for point in history
              if point.get("rul") is not None and point.get("benchmark_rul") is not None]
    drift = None
    if len(errors) >= 40:
        previous = sum(errors[-40:-20]) / 20
        recent = sum(errors[-20:]) / 20
        drift = {"window": 20, "previous_mae": previous, "recent_mae": recent, "change_in_mae": recent - previous}
    return {"unit_id": unit_id, "version": row.version, "history": history, "labelled_error_drift": drift}


def selection(body: Selection):
    row = svc.dataset(body.dataset_id)
    directory = svc.require_model(row)
    unit = svc.unit_data(row, body.unit_id, body.end_cycle, body.overrides)
    return row, directory, unit


def predictions(body: Selection, explain=False):
    from .models import predict_unit
    row, directory, unit = selection(body)
    result = predict_unit(svc.bundles(directory)[0], unit, explain=explain)
    return {**result, "dataset_id": row.id, "artifact_version": row.version, "what_if": bool(body.overrides)}


def subset(data, *keys):
    common = ("dataset_id", "unit_id", "cycle", "version", "artifact_version", "what_if")
    return {k: data.get(k) for k in (*common, *keys)}


@router.post("/predict/failure", response_model=FailureEstimate, tags=["Inference"])
def failure(body: Selection):
    """Calibrated near-term probability when a failure model exists."""
    return subset(predictions(body), "failure_probability", "risk_level", "failure_window")


@router.post("/predict/rul", response_model=RemainingLifeEstimate, tags=["Inference"])
def remaining_life(body: Selection):
    p = predictions(body)
    result = subset(p, "rul", "rul_interval")
    result["failure_cycle_interval"] = [p["cycle"] + n for n in p["rul_interval"]] if p["rul_interval"] else None
    return result


@router.post("/predict/forecast", response_model=SensorForecast, tags=["Inference"])
def forecast(body: Selection):
    return subset(predictions(body), "forecast")


@router.post("/detect/anomalies", tags=["Inference"])
@router.post("/detect/collective-anomalies", tags=["Inference"])
def anomalies(body: Detection):
    from .anomaly import score_anomalies
    row, directory, unit = selection(body)
    result = score_anomalies(svc.bundles(directory)[1], unit, threshold_multiplier=body.threshold_multiplier)
    demo_report = ROOT / "reports/demo_comparison.json"
    if (row.id == "demo" and row.version == "bundled" and body.threshold_multiplier == 1
            and not body.overrides and demo_report.exists()):
        result["comparison"] = json.loads(demo_report.read_text())
    return {**result, "dataset_id": row.id, "version": row.version, "unit_id": body.unit_id}


@router.post("/explain/prediction", tags=["Inference"])
def explanation(body: Selection):
    p = predictions(body, explain=True)
    if not p.get("explanation"):
        raise svc.Problem(409, "Failure-risk explanations require a fitted model with suitable failure labels.")
    return {**subset(p), **p["explanation"]}


@router.get("/alerts", tags=["Alerts"])
def alerts(dataset_id: DatasetId = "fd001", limit: int = Query(200, ge=1, le=3000), include_history: bool = False):
    row = svc.dataset(dataset_id)
    current = svc.snapshot(row.id, row.version)["evidence_version"]
    statement = select(Alert).where(Alert.dataset_id == row.id)
    if not include_history:
        statement = statement.where(Alert.version == current)
    from sqlalchemy import func
    with Session() as db:
        total = db.scalar(select(func.count()).select_from(statement.subquery()))
        order = (Alert.created_at.desc(),) if include_history else ()
        items = db.scalars(statement.order_by(*order, Alert.cycle.desc(), Alert.unit_id, Alert.id).limit(limit)).all()
    return {"alerts": [fields(a) for a in items], "total": total, "version": row.version}


@router.patch("/alerts/{alert_id}", tags=["Alerts"])
def acknowledge(alert_id: str, body: Acknowledgement, dataset_id: DatasetId = "fd001"):
    with Session.begin() as db:
        alert = db.get(Alert, alert_id)
        if alert is None or alert.dataset_id != dataset_id:
            raise svc.Problem(404, "Unknown alert in this dataset.")
        alert.acknowledged = body.acknowledged
        return fields(alert)


@router.get("/report/{unit_id}", tags=["Equipment"])
def report(unit_id: str, dataset_id: DatasetId = "fd001"):
    body = Selection(unit_id=unit_id, dataset_id=dataset_id)
    p = predictions(body, explain=True)
    a = anomalies(Detection(**body.model_dump()))
    data = {**p, "dataset": svc.dataset(dataset_id).name, "anomaly": a["timeline"][-1],
            "sensor_pairs": a["pairs"], "interpretation": "Decision support for an equipment review. Model outputs are estimates."}
    return JSONResponse(data, headers={"Content-Disposition": 'attachment; filename="urbanpulse-prediction.json"'})


app.include_router(router)
app.include_router(router, prefix="/api", include_in_schema=False)
dist = ROOT / "frontend/dist"
if (dist / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{route:path}", include_in_schema=False)
    def dashboard(route: str):
        if route.startswith("api/"):
            raise svc.Problem(404, "Unknown API route.")
        if route in {"pulse.svg", "favicon.ico"} and (dist / route).is_file():
            return FileResponse(dist / route)
        return FileResponse(dist / "index.html")
