from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.services.parking import add_allowed_vehicle, process_access_attempt


def make_session():
    engine = create_engine("sqlite+pysqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, future=True)()


def test_entry_then_exit_cycle():
    db = make_session()
    add_allowed_vehicle(db, "A123BC77")

    entry = process_access_attempt(
        db,
        plate="A123BC77",
        direction="entry",
        confidence=0.95,
        video_filename="entry.mp4",
    )
    exit_ = process_access_attempt(
        db,
        plate="A123BC77",
        direction="exit",
        confidence=0.96,
        video_filename="exit.mp4",
    )

    assert entry.allowed is True
    assert entry.reason == "entry_allowed"
    assert exit_.allowed is True
    assert exit_.reason == "exit_allowed"


def test_unknown_entry_is_denied():
    db = make_session()

    decision = process_access_attempt(
        db,
        plate="A123BC77",
        direction="entry",
        confidence=0.91,
        video_filename="entry.mp4",
    )

    assert decision.allowed is False
    assert decision.reason == "plate_not_allowed"


def test_exit_without_active_session_is_allowed():
    db = make_session()

    decision = process_access_attempt(
        db,
        plate="A123BC77",
        direction="exit",
        confidence=0.91,
        video_filename="exit.mp4",
    )

    assert decision.allowed is True
    assert decision.reason == "exit_without_active_session"

