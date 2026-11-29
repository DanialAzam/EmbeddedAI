"""Analytics database (SQLAlchemy). Works with SQLite or PostgreSQL - only the URL changes.

Tables
  persons         enrolled workers (name, employee code)
  face_embeddings ArcFace embeddings per person (several photos each)
  tracks          one row per tracked person per camera: first/last seen, identity, best face
  zone_visits     enter/exit of a track in a zone, with dwell seconds
  events          alerts and notable events (restricted zone entry, unknown face, ...)
  occupancy       people count per camera/zone, sampled every N seconds
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
from sqlalchemy import (Column, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Text,
                        create_engine, select)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker


class Base(DeclarativeBase):
    pass


class Person(Base):
    __tablename__ = "persons"
    id = Column(Integer, primary_key=True)
    name = Column(String(120), unique=True, nullable=False)
    employee_code = Column(String(60))
    department = Column(String(120))
    created_at = Column(DateTime, default=datetime.utcnow)
    embeddings = relationship("FaceEmbedding", back_populates="person", cascade="all, delete-orphan")


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"
    id = Column(Integer, primary_key=True)
    person_id = Column(Integer, ForeignKey("persons.id", ondelete="CASCADE"), index=True)
    vector = Column(LargeBinary, nullable=False)  # float32[512], L2-normalised
    source = Column(String(255))                  # image path it came from
    created_at = Column(DateTime, default=datetime.utcnow)
    person = relationship("Person", back_populates="embeddings")

    def as_array(self) -> np.ndarray:
        return np.frombuffer(self.vector, dtype=np.float32)


class Track(Base):
    __tablename__ = "tracks"
    id = Column(Integer, primary_key=True)
    camera_id = Column(String(40), index=True)
    track_id = Column(Integer)                    # ByteTrack id (unique per camera per run)
    first_seen = Column(DateTime, index=True)
    last_seen = Column(DateTime, index=True)
    person_id = Column(Integer, ForeignKey("persons.id"), nullable=True, index=True)
    match_score = Column(Float)
    face_crop = Column(String(255))               # path to best face image
    frames = Column(Integer, default=0)
    person = relationship("Person")


class ZoneVisit(Base):
    __tablename__ = "zone_visits"
    id = Column(Integer, primary_key=True)
    track_db_id = Column(Integer, ForeignKey("tracks.id"), index=True)
    camera_id = Column(String(40), index=True)
    zone_name = Column(String(80), index=True)
    zone_type = Column(String(40))
    entered_at = Column(DateTime, index=True)
    exited_at = Column(DateTime, nullable=True)
    dwell_seconds = Column(Float, nullable=True)


class Event(Base):
    __tablename__ = "events"
    id = Column(Integer, primary_key=True)
    ts = Column(DateTime, default=datetime.utcnow, index=True)
    camera_id = Column(String(40), index=True)
    kind = Column(String(60), index=True)          # restricted_zone | unknown_face | person_identified ...
    track_db_id = Column(Integer, ForeignKey("tracks.id"), nullable=True)
    person_id = Column(Integer, ForeignKey("persons.id"), nullable=True)
    zone_name = Column(String(80), nullable=True)
    details = Column(Text)
    image_path = Column(String(255))


class Occupancy(Base):
    __tablename__ = "occupancy"
    id = Column(Integer, primary_key=True)
    ts = Column(DateTime, index=True)
    camera_id = Column(String(40), index=True)
    zone_name = Column(String(80))                 # "__all__" = whole camera view
    people = Column(Integer)


def make_session_factory(url: str) -> sessionmaker:
    engine = create_engine(url, pool_pre_ping=True, future=True)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False, future=True)


def load_gallery(session: Session) -> tuple[np.ndarray, list[int], dict[int, str]]:
    """All enrolled embeddings as a matrix [N, 512] plus the person id of each row."""
    rows = session.execute(select(FaceEmbedding.person_id, FaceEmbedding.vector)).all()
    names = {p.id: p.name for p in session.scalars(select(Person))}
    if not rows:
        return np.zeros((0, 512), np.float32), [], names
    mat = np.stack([np.frombuffer(v, dtype=np.float32) for _, v in rows])
    return mat, [pid for pid, _ in rows], names
