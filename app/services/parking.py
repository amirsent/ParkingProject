from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.models import AccessEvent, AllowedVehicle, ParkingSession
from app.services.plates import normalize_plate_input


@dataclass
class Decision:
    plate: Optional[str]
    direction: str
    allowed: bool
    reason: str
    session_id: Optional[int]
    duplicate: bool = False


def add_allowed_vehicle(db: Session, plate: str) -> AllowedVehicle:
    normalized = normalize_plate_input(plate)
    vehicle = AllowedVehicle(plate=normalized)
    db.add(vehicle)
    db.commit()
    db.refresh(vehicle)
    return vehicle


def delete_allowed_vehicle(db: Session, vehicle_id: int) -> None:
    vehicle = db.get(AllowedVehicle, vehicle_id)
    if vehicle is None:
        return
    db.delete(vehicle)
    db.commit()


def process_access_attempt(
    db: Session,
    *,
    plate: Optional[str],
    direction: str,
    confidence: Optional[float],
    video_filename: Optional[str],
    settings: Optional[Settings] = None,
) -> Decision:
    settings = settings or get_settings()
    now = datetime.now(timezone.utc)

    duplicate = _find_recent_duplicate(db, plate=plate, direction=direction, now=now, settings=settings)
    if duplicate is not None:
        return Decision(
            plate=plate,
            direction=direction,
            allowed=duplicate.allowed,
            reason=duplicate.reason,
            session_id=duplicate.session_id,
            duplicate=True,
        )

    if plate is None:
        event = AccessEvent(
            plate=None,
            direction=direction,
            allowed=False,
            reason="plate_not_recognized",
            confidence=confidence,
            video_filename=video_filename,
        )
        db.add(event)
        db.commit()
        return Decision(None, direction, False, "plate_not_recognized", None)

    active_session = db.scalar(
        select(ParkingSession).where(
            ParkingSession.plate == plate,
            ParkingSession.exited_at.is_(None),
        )
    )

    if direction == "entry":
        vehicle_is_allowed = db.scalar(select(AllowedVehicle).where(AllowedVehicle.plate == plate)) is not None
        if not vehicle_is_allowed:
            event = AccessEvent(
                plate=plate,
                direction=direction,
                allowed=False,
                reason="plate_not_allowed",
                confidence=confidence,
                video_filename=video_filename,
            )
            db.add(event)
            db.commit()
            return Decision(plate, direction, False, "plate_not_allowed", None)

        if active_session is not None:
            event = AccessEvent(
                plate=plate,
                direction=direction,
                allowed=False,
                reason="already_inside",
                confidence=confidence,
                video_filename=video_filename,
                session_id=active_session.id,
            )
            db.add(event)
            db.commit()
            return Decision(plate, direction, False, "already_inside", active_session.id)

        session = ParkingSession(plate=plate)
        db.add(session)
        db.flush()
        event = AccessEvent(
            plate=plate,
            direction=direction,
            allowed=True,
            reason="entry_allowed",
            confidence=confidence,
            video_filename=video_filename,
            session_id=session.id,
        )
        db.add(event)
        db.commit()
        return Decision(plate, direction, True, "entry_allowed", session.id)

    if active_session is not None:
        active_session.exited_at = now
        event = AccessEvent(
            plate=plate,
            direction=direction,
            allowed=True,
            reason="exit_allowed",
            confidence=confidence,
            video_filename=video_filename,
            session_id=active_session.id,
        )
        db.add(event)
        db.commit()
        return Decision(plate, direction, True, "exit_allowed", active_session.id)

    event = AccessEvent(
        plate=plate,
        direction=direction,
        allowed=True,
        reason="exit_without_active_session",
        confidence=confidence,
        video_filename=video_filename,
    )
    db.add(event)
    db.commit()
    return Decision(plate, direction, True, "exit_without_active_session", None)


def get_dashboard_snapshot(db: Session, settings: Optional[Settings] = None) -> dict:
    settings = settings or get_settings()
    active_sessions = db.scalars(
        select(ParkingSession)
        .where(ParkingSession.exited_at.is_(None))
        .order_by(desc(ParkingSession.entered_at))
    ).all()
    recent_sessions = db.scalars(
        select(ParkingSession)
        .order_by(desc(ParkingSession.entered_at))
        .limit(settings.max_history_rows)
    ).all()
    denied_events = db.scalars(
        select(AccessEvent)
        .where(AccessEvent.allowed.is_(False))
        .order_by(desc(AccessEvent.occurred_at))
        .limit(settings.max_history_rows)
    ).all()
    allowed_vehicles = db.scalars(select(AllowedVehicle).order_by(AllowedVehicle.plate)).all()
    recent_events = db.scalars(
        select(AccessEvent)
        .order_by(desc(AccessEvent.occurred_at))
        .limit(settings.max_history_rows)
    ).all()

    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    events_today = db.scalar(
        select(func.count(AccessEvent.id)).where(AccessEvent.occurred_at >= today_start)
    ) or 0
    denied_today = db.scalar(
        select(func.count(AccessEvent.id)).where(
            AccessEvent.occurred_at >= today_start,
            AccessEvent.allowed.is_(False),
        )
    ) or 0

    return {
        "stats": {
            "inside_count": len(active_sessions),
            "allowed_count": len(allowed_vehicles),
            "events_today": events_today,
            "denied_today": denied_today,
        },
        "active_sessions": [_serialize_session(item) for item in active_sessions],
        "recent_sessions": [_serialize_session(item) for item in recent_sessions],
        "denied_events": [_serialize_event(item) for item in denied_events],
        "allowed_vehicles": [_serialize_vehicle(item) for item in allowed_vehicles],
        "recent_events": [_serialize_event(item) for item in recent_events],
    }


def _find_recent_duplicate(
    db: Session,
    *,
    plate: Optional[str],
    direction: str,
    now: datetime,
    settings: Settings,
) -> Optional[AccessEvent]:
    if plate is None:
        return None
    cutoff = now - timedelta(seconds=settings.event_cooldown_seconds)
    return db.scalar(
        select(AccessEvent)
        .where(
            AccessEvent.plate == plate,
            AccessEvent.direction == direction,
            AccessEvent.occurred_at >= cutoff,
        )
        .order_by(desc(AccessEvent.occurred_at))
    )


def _serialize_vehicle(vehicle: AllowedVehicle) -> dict:
    return {
        "id": vehicle.id,
        "plate": vehicle.plate,
        "created_at": vehicle.created_at.isoformat(),
    }


def _serialize_session(session: ParkingSession) -> dict:
    duration_seconds = None
    if session.exited_at is not None:
        duration_seconds = int((session.exited_at - session.entered_at).total_seconds())
    else:
        duration_seconds = int((datetime.now(timezone.utc) - session.entered_at).total_seconds())
    return {
        "id": session.id,
        "plate": session.plate,
        "entered_at": session.entered_at.isoformat(),
        "exited_at": session.exited_at.isoformat() if session.exited_at else None,
        "duration_seconds": duration_seconds,
        "is_active": session.exited_at is None,
    }


def _serialize_event(event: AccessEvent) -> dict:
    return {
        "id": event.id,
        "plate": event.plate,
        "direction": event.direction,
        "allowed": event.allowed,
        "reason": event.reason,
        "occurred_at": event.occurred_at.isoformat(),
        "confidence": event.confidence,
        "session_id": event.session_id,
    }
