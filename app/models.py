from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AllowedVehicle(Base):
    __tablename__ = "allowed_vehicles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    plate: Mapped[str] = mapped_column(String(16), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ParkingSession(Base):
    __tablename__ = "parking_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    plate: Mapped[str] = mapped_column(String(16), index=True)
    entered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    exited_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, index=True)

    events: Mapped[list["AccessEvent"]] = relationship(back_populates="session")


class AccessEvent(Base):
    __tablename__ = "access_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    plate: Mapped[Optional[str]] = mapped_column(String(16), nullable=True, index=True)
    direction: Mapped[str] = mapped_column(String(8), index=True)
    allowed: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    reason: Mapped[str] = mapped_column(String(64))
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    video_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    session_id: Mapped[Optional[int]] = mapped_column(ForeignKey("parking_sessions.id"), nullable=True)

    session: Mapped[Optional[ParkingSession]] = relationship(back_populates="events")


Index(
    "ix_access_events_plate_direction_occurred_at",
    AccessEvent.plate,
    AccessEvent.direction,
    AccessEvent.occurred_at,
)
