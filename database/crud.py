"""
CRUD operations for the SQLite database.
"""

from __future__ import annotations

from sqlalchemy import func
from sqlalchemy.orm import Session

from database.models import AnalyticsEvent, Translation, User


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------


def create_user(db: Session, username: str, email: str | None = None) -> User:
    user = User(username=username, email=email)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_user_by_username(db: Session, username: str) -> User | None:
    return db.query(User).filter(User.username == username).first()


def list_users(db: Session) -> list[User]:
    return db.query(User).order_by(User.created_at.desc()).all()


# ---------------------------------------------------------------------------
# Translations
# ---------------------------------------------------------------------------


def create_translation(
    db: Session,
    raw_text: str,
    source: str = "live",
    corrected_text: str | None = None,
    confidence: float | None = None,
    user_id: int | None = None,
) -> Translation:
    record = Translation(
        raw_text=raw_text,
        corrected_text=corrected_text,
        source=source,
        confidence=confidence,
        user_id=user_id,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def list_translations(db: Session, limit: int = 100) -> list[Translation]:
    return (
        db.query(Translation)
        .order_by(Translation.created_at.desc())
        .limit(limit)
        .all()
    )


def search_translations(db: Session, query: str, limit: int = 50) -> list[Translation]:
    pattern = f"%{query}%"
    return (
        db.query(Translation)
        .filter(
            Translation.raw_text.ilike(pattern)
            | Translation.corrected_text.ilike(pattern)
        )
        .order_by(Translation.created_at.desc())
        .limit(limit)
        .all()
    )


def translation_count(db: Session) -> int:
    return db.query(func.count(Translation.id)).scalar() or 0


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------


def log_event(db: Session, event_type: str, payload: str | None = None) -> AnalyticsEvent:
    event = AnalyticsEvent(event_type=event_type, payload=payload)
    db.add(event)
    db.commit()
    db.refresh(event)
    return event


def event_counts(db: Session) -> dict[str, int]:
    rows = (
        db.query(AnalyticsEvent.event_type, func.count(AnalyticsEvent.id))
        .group_by(AnalyticsEvent.event_type)
        .all()
    )
    return {event_type: count for event_type, count in rows}
