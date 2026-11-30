"""Persistent dataset catalog, training jobs and alert acknowledgements."""
import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, Boolean, Float, Index, Integer, String, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("URBANPULSE_STATE", ROOT / "runtime")).resolve()
STATE.mkdir(parents=True, exist_ok=True)
engine = create_engine(f"sqlite:///{STATE / 'catalog.sqlite'}", connect_args={"timeout": 30})


@event.listens_for(engine, "connect")
def configure(connection, _):
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")


Session = sessionmaker(engine, expire_on_commit=False)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Base(DeclarativeBase):
    pass


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    name: Mapped[str]
    kind: Mapped[str]
    description: Mapped[str]
    rows: Mapped[int]
    units: Mapped[int]
    sensors: Mapped[list] = mapped_column(JSON)
    quality: Mapped[dict] = mapped_column(JSON)
    preview: Mapped[list] = mapped_column(JSON)
    version: Mapped[str | None]
    created_at: Mapped[str] = mapped_column(default=now)


class Job(Base):
    __tablename__ = "jobs"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str]
    status: Mapped[str]
    failure_window: Mapped[int]
    error: Mapped[str | None]
    created_at: Mapped[str] = mapped_column(default=now)
    updated_at: Mapped[str] = mapped_column(default=now, onupdate=now)
    __table_args__ = (Index("one_active_training_per_dataset", "dataset_id", unique=True,
                            sqlite_where=text("status IN ('queued','running')")),)


class Alert(Base):
    __tablename__ = "alerts"
    id: Mapped[str] = mapped_column(String, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(index=True)
    unit_id: Mapped[str]
    version: Mapped[str]
    cycle: Mapped[float] = mapped_column(Float)
    severity: Mapped[str]
    kind: Mapped[str]
    message: Mapped[str]
    acknowledged: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[str] = mapped_column(default=now)


def fields(row) -> dict:
    return {col.name: getattr(row, col.name) for col in row.__table__.columns}
