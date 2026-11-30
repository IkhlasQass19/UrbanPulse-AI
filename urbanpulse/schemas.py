"""Typed responses for the public inference and equipment interfaces."""
from typing import Literal

from pydantic import BaseModel, Field

Risk = Literal["Low", "Moderate", "High", "Critical"]


class Inference(BaseModel):
    dataset_id: str
    unit_id: str
    cycle: float
    version: str = Field(description="Identifier embedded in the supervised model bundle")
    artifact_version: str = Field(description="Active model directory, or bundled for the supplied release")
    what_if: bool


class FailureEstimate(Inference):
    failure_window: int = Field(description="Future failure horizon in dataset cycles")
    failure_probability: float | None = Field(ge=0, le=1)
    risk_level: Risk | None


class RemainingLifeEstimate(Inference):
    rul: float | None = Field(ge=0, description="Estimated remaining cycles")
    rul_interval: tuple[float, float] | None
    failure_cycle_interval: tuple[float, float] | None


class ForecastPoint(BaseModel):
    sensor: str
    horizon: int = Field(description="Future observation steps")
    cycle: float
    value: float
    lower: float
    upper: float


class SensorForecast(Inference):
    forecast: list[ForecastPoint]


class EquipmentState(BaseModel):
    id: str
    name: str
    cycle: int
    health: float | None = Field(description="100 times one minus modelled failure probability")
    risk_level: Risk | None
    failure_probability: float | None
    rul: float | None
    anomaly: bool | None
    collective_score: float | None


class Fleet(BaseModel):
    equipment: list[EquipmentState]
    version: str | None
    failure_window: int | None
    decision_threshold: float | None
