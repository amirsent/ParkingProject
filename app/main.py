from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import BASE_DIR, get_settings
from app.database import Base, engine, get_db
from app.models import AllowedVehicle, ParkingSession
from app.services.parking import (
    add_allowed_vehicle,
    delete_allowed_vehicle,
    get_dashboard_snapshot,
    process_access_attempt,
)
from app.services.plates import best_known_plate_match, is_valid_russian_plate, normalize_plate_input
from app.services.vision import VisionService


settings = get_settings()
settings.upload_dir.mkdir(parents=True, exist_ok=True)
settings.processed_dir.mkdir(parents=True, exist_ok=True)

app = FastAPI(title=settings.app_name)
app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "app" / "templates")
vision_service = VisionService(settings)


@app.on_event("startup")
def on_startup() -> None:
    Base.metadata.create_all(bind=engine)


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/api/dashboard")
def dashboard(db: Session = Depends(get_db)):
    return get_dashboard_snapshot(db, settings)


@app.post("/api/vehicles")
def create_vehicle(payload: dict, db: Session = Depends(get_db)):
    plate = normalize_plate_input(payload.get("plate", ""))
    if not is_valid_russian_plate(plate):
        raise HTTPException(status_code=422, detail="Номер должен быть в формате А123ВС77 или А123ВС777.")
    try:
        vehicle = add_allowed_vehicle(db, plate)
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Такой номер уже есть в базе.")
    return {"id": vehicle.id, "plate": vehicle.plate}


@app.delete("/api/vehicles/{vehicle_id}")
def remove_vehicle(vehicle_id: int, db: Session = Depends(get_db)):
    delete_allowed_vehicle(db, vehicle_id)
    return {"ok": True}


@app.post("/api/process/{direction}")
async def process_video(
    direction: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    if direction not in {"entry", "exit"}:
        raise HTTPException(status_code=404, detail="Неизвестное направление.")
    if not file.filename:
        raise HTTPException(status_code=422, detail="Нужно выбрать видеофайл.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".mp4", ".mov", ".m4v", ".avi"}:
        raise HTTPException(status_code=422, detail="Поддерживаются видео MP4, MOV, M4V и AVI.")

    stored_name = f"{direction}-{uuid4().hex}{suffix}"
    stored_path = settings.upload_dir / stored_name
    content = await file.read()
    stored_path.write_bytes(content)

    try:
        recognition = vision_service.recognize_video(stored_path, direction)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Не удалось запустить модуль распознавания: {exc}",
        ) from exc

    known_plates = db.scalars(select(AllowedVehicle.plate)).all()
    if direction == "exit":
        known_plates.extend(
            db.scalars(
                select(ParkingSession.plate).where(ParkingSession.exited_at.is_(None))
            ).all()
        )
    resolved_plate = best_known_plate_match(
        [item for item in [recognition.plate, *recognition.raw_candidates] if item],
        known_plates,
    )
    final_plate = resolved_plate or recognition.plate

    decision = process_access_attempt(
        db,
        plate=final_plate,
        direction=direction,
        confidence=recognition.confidence,
        video_filename=stored_name,
        settings=settings,
    )

    return JSONResponse(
        {
            "plate": decision.plate,
            "raw_plate": recognition.plate,
            "resolved_against_database": resolved_plate is not None and resolved_plate != recognition.plate,
            "direction": decision.direction,
            "allowed": decision.allowed,
            "reason": decision.reason,
            "duplicate": decision.duplicate,
            "confirmations": recognition.confirmations,
            "confidence": recognition.confidence,
            "frame_url": recognition.frame_url,
            "raw_candidates": recognition.raw_candidates,
            "detector_mode": recognition.detector_mode,
        }
    )
