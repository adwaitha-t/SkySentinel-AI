"""Frame index: every frame, detection, event, track and alert, stored in SQLite.

Design
------
* One row per frame (with its telemetry) and one row per detection, already linked
  to the track the intelligence engine chose. Queries by time, object, colour, zone,
  action, plate or sortie use ordinary B-tree indexes.
* `alert_frames` links each alert to its supporting frames, so "show me the frames
  behind this alert" is one indexed join.
* `frame_search` is an SQLite FTS5 full-text index over each frame's caption plus the
  labels and actions detected in it, for free-text search ("hoodie gate"). If the
  host's SQLite lacks FTS5, search falls back to LIKE.
* Everything is scoped by `session_id`, so many days or properties share one database.
* Writing happens through `FrameIndex.sink(...)`, a pipeline sink. Frames are
  indexed as they arrive, not in a batch at the end, so the index is always current.

SQLite is the right size for a single-property prototype. The schema maps directly
to PostgreSQL (with pg_trgm or tsvector for text search) for multi-site use.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    event,
    func,
    or_,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from .config import get_settings
from .intelligence import IntelligenceEngine
from .models import Alert, Session as MonitoringSession, Zone
from .pipeline import FrameResult

log = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


class SessionRow(Base):
    __tablename__ = "sessions"
    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    property_name: Mapped[str] = mapped_column(String(200))
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True)
    detector: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)


class ZoneRow(Base):
    __tablename__ = "zones"
    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    zone_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    radius_m: Mapped[float] = mapped_column(Float)
    restricted: Mapped[bool] = mapped_column(Boolean)
    perimeter: Mapped[bool] = mapped_column(Boolean)
    on_property: Mapped[bool] = mapped_column(Boolean)
    description: Mapped[str] = mapped_column(Text, default="")


class FrameRow(Base):
    __tablename__ = "frames"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64))
    frame_id: Mapped[int] = mapped_column(Integer)
    timestamp: Mapped[datetime] = mapped_column(DateTime)
    sortie_id: Mapped[str] = mapped_column(String(32))
    camera: Mapped[str] = mapped_column(String(4))
    lighting: Mapped[str] = mapped_column(String(8))
    zone_id: Mapped[str] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text)
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    altitude_m: Mapped[float] = mapped_column(Float)
    speed_mps: Mapped[float] = mapped_column(Float)
    heading_deg: Mapped[float] = mapped_column(Float)
    battery_pct: Mapped[float] = mapped_column(Float)
    flight_mode: Mapped[str] = mapped_column(String(12))
    wind_speed_mps: Mapped[float] = mapped_column(Float)
    gps_satellites: Mapped[int] = mapped_column(Integer)
    signal_strength_pct: Mapped[float] = mapped_column(Float)
    object_count: Mapped[int] = mapped_column(Integer, default=0)
    alert_count: Mapped[int] = mapped_column(Integer, default=0)   # alerts raised/updated on this frame
    __table_args__ = (
        UniqueConstraint("session_id", "frame_id", name="uq_frame"),
        Index("ix_frames_time", "session_id", "timestamp"),
        Index("ix_frames_zone", "session_id", "zone_id"),
        Index("ix_frames_sortie", "session_id", "sortie_id"),
    )


class DetectionRow(Base):
    __tablename__ = "detections"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64))
    frame_id: Mapped[int] = mapped_column(Integer)
    timestamp: Mapped[datetime] = mapped_column(DateTime)
    track_id: Mapped[str] = mapped_column(String(16))
    label: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(16))
    subtype: Mapped[str] = mapped_column(String(32))
    color: Mapped[Optional[str]] = mapped_column(String(32))
    make: Mapped[Optional[str]] = mapped_column(String(32))
    model: Mapped[Optional[str]] = mapped_column(String(32))
    plate: Mapped[Optional[str]] = mapped_column(String(32))
    attributes: Mapped[list] = mapped_column(JSON, default=list)
    action: Mapped[str] = mapped_column(String(32))
    zone_id: Mapped[str] = mapped_column(String(64))
    lat: Mapped[float] = mapped_column(Float)
    lon: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16))
    match_basis: Mapped[str] = mapped_column(String(16))
    __table_args__ = (
        ForeignKeyConstraint(["session_id", "frame_id"], ["frames.session_id", "frames.frame_id"], ondelete="CASCADE"),
        Index("ix_det_frame", "session_id", "frame_id"),
        Index("ix_det_time", "session_id", "timestamp"),
        Index("ix_det_object", "session_id", "category", "subtype"),
        Index("ix_det_color", "session_id", "color"),
        Index("ix_det_track", "session_id", "track_id"),
        Index("ix_det_zone", "session_id", "zone_id"),
        Index("ix_det_action", "session_id", "action"),
        Index("ix_det_plate", "plate"),
    )


class TrackRow(Base):
    __tablename__ = "tracks"
    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    track_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    label: Mapped[str] = mapped_column(String(200))
    display_name: Mapped[str] = mapped_column(String(240))
    category: Mapped[str] = mapped_column(String(16))
    subtype: Mapped[str] = mapped_column(String(32))
    color: Mapped[Optional[str]] = mapped_column(String(32))
    role: Mapped[Optional[str]] = mapped_column(String(32))
    first_seen: Mapped[datetime] = mapped_column(DateTime)
    last_seen: Mapped[datetime] = mapped_column(DateTime)
    sightings: Mapped[int] = mapped_column(Integer)
    visits: Mapped[int] = mapped_column(Integer)
    entries: Mapped[int] = mapped_column(Integer)
    exits: Mapped[int] = mapped_column(Integer)
    max_dwell_minutes: Mapped[float] = mapped_column(Float)
    summary: Mapped[dict] = mapped_column(JSON)


class EventRow(Base):
    __tablename__ = "events"
    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime)
    event_type: Mapped[str] = mapped_column(String(32))
    track_id: Mapped[Optional[str]] = mapped_column(String(16))
    zone_id: Mapped[Optional[str]] = mapped_column(String(64))
    description: Mapped[str] = mapped_column(Text)
    frame_ids: Mapped[list] = mapped_column(JSON)
    details: Mapped[dict] = mapped_column(JSON)
    __table_args__ = (
        Index("ix_events_time", "session_id", "timestamp"),
        Index("ix_events_type", "session_id", "event_type"),
        Index("ix_events_track", "session_id", "track_id"),
    )


class AlertRow(Base):
    __tablename__ = "alerts"
    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    alert_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    rule_id: Mapped[str] = mapped_column(String(32))
    severity: Mapped[str] = mapped_column(String(10))
    severity_rank: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    recommendation: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    updated_at: Mapped[datetime] = mapped_column(DateTime)
    zone_id: Mapped[Optional[str]] = mapped_column(String(64))
    incident_id: Mapped[Optional[str]] = mapped_column(String(16))
    confidence: Mapped[float] = mapped_column(Float)
    track_ids: Mapped[list] = mapped_column(JSON)
    frame_ids: Mapped[list] = mapped_column(JSON)
    evidence: Mapped[list] = mapped_column(JSON)
    history: Mapped[list] = mapped_column(JSON)
    __table_args__ = (
        Index("ix_alerts_time", "session_id", "created_at"),
        Index("ix_alerts_sev", "session_id", "severity_rank"),
    )


class AlertFrameRow(Base):
    """Alert <-> supporting frame, so frames for an alert is one indexed join."""
    __tablename__ = "alert_frames"
    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    alert_id: Mapped[str] = mapped_column(String(16), primary_key=True)
    frame_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    __table_args__ = (Index("ix_alert_frames_frame", "session_id", "frame_id"),)


# --------------------------------------------------------------------------------------

def _row_dict(row: Any) -> dict:
    return {c.name: getattr(row, c.name) for c in row.__table__.columns}


def _fts_query(q: str) -> Optional[str]:
    """User text -> safe FTS5 query: alphanumeric tokens, each a prefix term, ANDed."""
    tokens = re.findall(r"[a-z0-9]+", q.lower())
    return " AND ".join(f'"{t}"*' for t in tokens) if tokens else None


class FrameIndex:
    def __init__(self, url: Optional[str] = None, echo: bool = False):
        self.url = url or get_settings().database_url
        self.engine: Engine = self._make_engine(self.url, echo)
        self.Session = sessionmaker(self.engine, expire_on_commit=False)
        Base.metadata.create_all(self.engine)
        self.fts_enabled = self._init_fts()

    @staticmethod
    def _make_engine(url: str, echo: bool) -> Engine:
        if url.startswith("sqlite"):
            path = url.split("///", 1)[-1] if "///" in url else ""
            if path and path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
            kwargs: dict = {"connect_args": {"check_same_thread": False}}
            if not path or path == ":memory:":
                kwargs["poolclass"] = StaticPool          # one shared in-memory database
            engine = create_engine(url, echo=echo, **kwargs)

            @event.listens_for(engine, "connect")
            def _pragmas(dbapi_conn, _):                    # integrity + concurrent reads while writing
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA foreign_keys=ON")
                if path and path != ":memory:":
                    cur.execute("PRAGMA journal_mode=WAL")
                cur.close()
            return engine
        return create_engine(url, echo=echo, pool_pre_ping=True)

    def _init_fts(self) -> bool:
        if not self.url.startswith("sqlite"):
            return False
        try:
            with self.engine.begin() as conn:
                conn.execute(text("CREATE VIRTUAL TABLE IF NOT EXISTS frame_search USING fts5("
                                  "session_id UNINDEXED, frame_id UNINDEXED, content)"))
            return True
        except Exception as exc:   # SQLite built without FTS5
            log.warning("FTS5 unavailable (%s); free-text search will use LIKE", exc)
            return False

    # ---- writing ---------------------------------------------------------------------

    def start_session(self, session: MonitoringSession, detector: str, replace: bool = True) -> None:
        with self.Session.begin() as db:
            if replace:
                self._delete_session(db, session.session_id)
            db.merge(SessionRow(session_id=session.session_id, property_name=session.property_name,
                                started_at=session.started_at, ended_at=session.ended_at,
                                is_simulated=session.is_simulated, detector=detector))
            for z in session.zones:
                db.merge(ZoneRow(session_id=session.session_id, **z.model_dump()))

    def _delete_session(self, db: Session, session_id: str) -> None:
        for model in (AlertFrameRow, AlertRow, EventRow, TrackRow, DetectionRow, FrameRow, ZoneRow, SessionRow):
            db.execute(delete(model).where(model.session_id == session_id))
        if self.fts_enabled:
            db.execute(text("DELETE FROM frame_search WHERE session_id = :s"), {"s": session_id})

    def sink(self, session_id: str, intel: IntelligenceEngine, commit_every: int = 1):
        """A pipeline sink that indexes each FrameResult as it arrives.

        `commit_every=1` makes each frame queryable immediately (live mode); larger
        values batch commits for bulk back-fills. Call `.flush()` at the end.
        """
        index = self
        buffer: list[FrameResult] = []

        def write(result: FrameResult) -> None:
            buffer.append(result)
            if len(buffer) >= commit_every:
                flush()

        def flush() -> None:
            if not buffer:
                return
            with index.Session.begin() as db:
                for r in buffer:
                    index._write_result(db, session_id, r, intel)
            buffer.clear()

        write.flush = flush
        return write

    def _write_result(self, db: Session, sid: str, r: FrameResult, intel: IntelligenceEngine) -> None:
        f, t = r.frame, r.frame.telemetry
        db.add(FrameRow(
            session_id=sid, frame_id=f.frame_id, timestamp=f.timestamp, sortie_id=f.sortie_id, camera=f.camera,
            lighting=f.lighting.value, zone_id=f.zone_id, description=f.description, lat=t.lat, lon=t.lon,
            altitude_m=t.altitude_m, speed_mps=t.speed_mps, heading_deg=t.heading_deg, battery_pct=t.battery_pct,
            flight_mode=t.flight_mode.value, wind_speed_mps=t.wind_speed_mps, gps_satellites=t.gps_satellites,
            signal_strength_pct=t.signal_strength_pct, object_count=len(r.detections),
            alert_count=len(r.alert_changes),
        ))
        db.flush()
        for det, obs in zip(r.detections, r.observations):
            db.add(DetectionRow(
                session_id=sid, frame_id=f.frame_id, timestamp=det.timestamp, track_id=obs.track_id, label=obs.label,
                category=det.category.value, subtype=det.subtype, color=det.color, make=det.make, model=det.model,
                plate=det.plate, attributes=det.attributes, action=det.action, zone_id=det.zone_id, lat=det.lat,
                lon=det.lon, confidence=det.confidence, source=det.source, match_basis=obs.match_basis,
            ))
        for ev in r.events:
            db.merge(EventRow(session_id=sid, event_id=ev.event_id, timestamp=ev.timestamp, event_type=ev.event_type,
                              track_id=ev.track_id, zone_id=ev.zone_id, description=ev.description,
                              frame_ids=ev.frame_ids, details=ev.details))
        for tid in {o.track_id for o in r.observations}:
            self._write_track(db, sid, intel, tid)
        for change in r.alert_changes:
            self._write_alert(db, sid, change.alert)
        if r.alert_changes:   # incidents can merge when a new alert links two stories
            for aid, inc in r.incidents.items():
                row = db.get(AlertRow, (sid, aid))
                if row is not None and row.incident_id != inc:
                    row.incident_id = inc
        if self.fts_enabled:
            content = " ".join([f.description, f.zone_id.replace("_", " ")]
                               + [f"{o.label} {o.action.replace('_', ' ')}" for o in r.observations])
            db.execute(text("INSERT INTO frame_search(session_id, frame_id, content) VALUES (:s, :f, :c)"),
                       {"s": sid, "f": f.frame_id, "c": content})

    def _write_track(self, db: Session, sid: str, intel: IntelligenceEngine, track_id: str) -> None:
        tr = intel.tracks[track_id]
        s = tr.summary()
        db.merge(TrackRow(session_id=sid, track_id=tr.track_id, label=tr.label, display_name=tr.display_name,
                          category=tr.category.value, subtype=tr.subtype, color=tr.color, role=tr.role,
                          first_seen=tr.first_seen, last_seen=tr.last_seen, sightings=s["sightings"],
                          visits=s["visits"], entries=s["entries"], exits=s["exits"],
                          max_dwell_minutes=s["max_dwell_minutes"], summary=s))

    def _write_alert(self, db: Session, sid: str, a: Alert) -> None:
        db.merge(AlertRow(session_id=sid, alert_id=a.alert_id, rule_id=a.rule_id, severity=a.severity.value,
                          severity_rank=a.severity.rank, title=a.title, description=a.description,
                          recommendation=a.recommendation, created_at=a.created_at, updated_at=a.updated_at,
                          zone_id=a.zone_id, incident_id=a.incident_id, confidence=a.confidence,
                          track_ids=a.track_ids, frame_ids=a.frame_ids, evidence=a.evidence, history=a.history))
        existing = set(db.scalars(select(AlertFrameRow.frame_id).where(
            AlertFrameRow.session_id == sid, AlertFrameRow.alert_id == a.alert_id)))
        for fid in set(a.frame_ids) - existing:
            db.add(AlertFrameRow(session_id=sid, alert_id=a.alert_id, frame_id=fid))

    def sync_alert_incidents(self, session_id: str, alerts: Iterable[Alert]) -> None:
        """Re-save incident ids (they can merge as an incident grows)."""
        with self.Session.begin() as db:
            for a in alerts:
                row = db.get(AlertRow, (session_id, a.alert_id))
                if row:
                    row.incident_id = a.incident_id

    # ---- reading -----------------------------------------------------------------------

    def latest_session_id(self) -> Optional[str]:
        with self.Session() as db:
            return db.scalar(select(SessionRow.session_id).order_by(SessionRow.created_at.desc()).limit(1))

    def sessions(self) -> list[dict]:
        with self.Session() as db:
            return [_row_dict(r) for r in db.scalars(select(SessionRow).order_by(SessionRow.created_at.desc()))]

    def zones(self, session_id: str) -> list[dict]:
        with self.Session() as db:
            return [_row_dict(r) for r in db.scalars(select(ZoneRow).where(ZoneRow.session_id == session_id))]

    def get_frame(self, session_id: str, frame_id: int) -> Optional[dict]:
        with self.Session() as db:
            row = db.scalar(select(FrameRow).where(FrameRow.session_id == session_id, FrameRow.frame_id == frame_id))
            return self._with_detections(db, session_id, [row])[0] if row else None

    def _with_detections(self, db: Session, sid: str, rows: list[FrameRow]) -> list[dict]:
        if not rows:
            return []
        ids = [r.frame_id for r in rows]
        dets: dict[int, list[dict]] = {i: [] for i in ids}
        for d in db.scalars(select(DetectionRow).where(DetectionRow.session_id == sid,
                                                       DetectionRow.frame_id.in_(ids)).order_by(DetectionRow.id)):
            dets[d.frame_id].append(_row_dict(d))
        alerts: dict[int, list[str]] = {i: [] for i in ids}
        for af in db.scalars(select(AlertFrameRow).where(AlertFrameRow.session_id == sid,
                                                         AlertFrameRow.frame_id.in_(ids))):
            alerts[af.frame_id].append(af.alert_id)
        out = []
        for r in rows:
            d = _row_dict(r)
            d["detections"] = dets[r.frame_id]
            d["alert_ids"] = sorted(alerts[r.frame_id])
            out.append(d)
        return out

    def search_frames(self, session_id: str, *, object: Optional[str] = None, category: Optional[str] = None,
                      color: Optional[str] = None, zone: Optional[str] = None, action: Optional[str] = None,
                      plate: Optional[str] = None, track_id: Optional[str] = None, sortie: Optional[str] = None,
                      start: Optional[datetime] = None, end: Optional[datetime] = None, text_query: Optional[str] = None,
                      has_alert: Optional[bool] = None, limit: int = 200, offset: int = 0) -> dict:
        """Frames matching every given filter, in time order, with their detections.

        `object` matches subtype, make/model or label words ('truck' -> pickup and box
        trucks; 'F150'; 'hoodie'). Detection filters must all hold for the *same*
        detection: color='red' and object='sedan' means a red sedan, not a red jacket
        next to a sedan.
        """
        limit = max(1, min(limit, 1000))
        with self.Session() as db:
            q = select(FrameRow).where(FrameRow.session_id == session_id)
            if start:
                q = q.where(FrameRow.timestamp >= start)
            if end:
                q = q.where(FrameRow.timestamp <= end)
            if sortie:
                q = q.where(FrameRow.sortie_id == sortie)
            det_filters = []
            if object:
                like = f"%{object.lower().replace(' ', '%')}%"
                det_filters.append(or_(func.lower(DetectionRow.subtype).like(like),
                                       func.lower(DetectionRow.label).like(like),
                                       func.lower(DetectionRow.model).like(like),
                                       func.lower(DetectionRow.make).like(like)))
            if category:
                det_filters.append(DetectionRow.category == category.lower())
            if color:
                det_filters.append(func.lower(DetectionRow.color) == color.lower())
            if action:
                det_filters.append(DetectionRow.action == action)
            if plate:
                det_filters.append(func.replace(func.upper(DetectionRow.plate), " ", "") == plate.upper().replace(" ", ""))
            if track_id:
                det_filters.append(DetectionRow.track_id == track_id)
            if zone:
                # a zone filter applies to the detection when detection filters exist, else to the frame
                if det_filters:
                    det_filters.append(DetectionRow.zone_id == zone)
                else:
                    q = q.where(FrameRow.zone_id == zone)
            if det_filters:
                sub = select(DetectionRow.frame_id).where(DetectionRow.session_id == session_id, *det_filters)
                q = q.where(FrameRow.frame_id.in_(sub))
            if has_alert is not None:
                sub = select(AlertFrameRow.frame_id).where(AlertFrameRow.session_id == session_id)
                q = q.where(FrameRow.frame_id.in_(sub) if has_alert else FrameRow.frame_id.not_in(sub))
            if text_query:
                q = q.where(FrameRow.frame_id.in_(self._text_match_ids(db, session_id, text_query)))
            total = db.scalar(select(func.count()).select_from(q.subquery()))
            rows = list(db.scalars(q.order_by(FrameRow.timestamp, FrameRow.frame_id).limit(limit).offset(offset)))
            return {"total": total, "limit": limit, "offset": offset,
                    "frames": self._with_detections(db, session_id, rows)}

    def _text_match_ids(self, db: Session, sid: str, query: str) -> list[int]:
        fts = _fts_query(query)
        if fts is None:
            return []
        if self.fts_enabled:
            rows = db.execute(text("SELECT frame_id FROM frame_search WHERE session_id = :s AND frame_search MATCH :q"),
                              {"s": sid, "q": fts})
            return [int(r[0]) for r in rows]
        q = select(FrameRow.frame_id).where(FrameRow.session_id == sid)
        for tok in re.findall(r"[a-z0-9]+", query.lower()):
            q = q.where(func.lower(FrameRow.description).like(f"%{tok}%"))
        return list(db.scalars(q))

    def object_events(self, session_id: str, object: str) -> dict:
        """'Show all truck events': every sighting and every derived event for matching objects."""
        like = f"%{object.lower()}%"
        with self.Session() as db:
            dets = [_row_dict(d) for d in db.scalars(
                select(DetectionRow).where(DetectionRow.session_id == session_id, or_(
                    func.lower(DetectionRow.subtype).like(like), func.lower(DetectionRow.label).like(like),
                    func.lower(DetectionRow.model).like(like))).order_by(DetectionRow.timestamp, DetectionRow.id))]
            track_ids = sorted({d["track_id"] for d in dets})
            events = [_row_dict(e) for e in db.scalars(
                select(EventRow).where(EventRow.session_id == session_id, EventRow.track_id.in_(track_ids))
                .order_by(EventRow.timestamp, EventRow.event_id))] if track_ids else []
            tracks = [_row_dict(t) for t in db.scalars(
                select(TrackRow).where(TrackRow.session_id == session_id, TrackRow.track_id.in_(track_ids)))] \
                if track_ids else []
            return {"object": object, "tracks": tracks, "sightings": dets, "events": events,
                    "frame_ids": sorted({d["frame_id"] for d in dets})}

    def frames_for_alert(self, session_id: str, alert_id: str) -> list[dict]:
        with self.Session() as db:
            rows = list(db.scalars(
                select(FrameRow).join(AlertFrameRow, (AlertFrameRow.session_id == FrameRow.session_id)
                                      & (AlertFrameRow.frame_id == FrameRow.frame_id))
                .where(AlertFrameRow.session_id == session_id, AlertFrameRow.alert_id == alert_id)
                .order_by(FrameRow.timestamp)))
            return self._with_detections(db, session_id, rows)

    def alerts(self, session_id: str, *, min_severity: Optional[str] = None, rule_id: Optional[str] = None,
               incident_id: Optional[str] = None) -> list[dict]:
        ranks = {"low": 0, "medium": 1, "high": 2, "critical": 3}
        with self.Session() as db:
            q = select(AlertRow).where(AlertRow.session_id == session_id)
            if min_severity:
                q = q.where(AlertRow.severity_rank >= ranks[min_severity.lower()])
            if rule_id:
                q = q.where(AlertRow.rule_id == rule_id)
            if incident_id:
                q = q.where(AlertRow.incident_id == incident_id)
            return [_row_dict(r) for r in db.scalars(q.order_by(AlertRow.created_at, AlertRow.alert_id))]

    def get_alert(self, session_id: str, alert_id: str) -> Optional[dict]:
        with self.Session() as db:
            row = db.get(AlertRow, (session_id, alert_id))
            return _row_dict(row) if row else None

    def events(self, session_id: str, *, event_type: Optional[str] = None, track_id: Optional[str] = None,
               start: Optional[datetime] = None, end: Optional[datetime] = None, limit: int = 1000) -> list[dict]:
        with self.Session() as db:
            q = select(EventRow).where(EventRow.session_id == session_id)
            if event_type:
                q = q.where(EventRow.event_type == event_type)
            if track_id:
                q = q.where(EventRow.track_id == track_id)
            if start:
                q = q.where(EventRow.timestamp >= start)
            if end:
                q = q.where(EventRow.timestamp <= end)
            return [_row_dict(r) for r in db.scalars(q.order_by(EventRow.timestamp, EventRow.event_id).limit(limit))]

    def tracks(self, session_id: str, category: Optional[str] = None) -> list[dict]:
        with self.Session() as db:
            q = select(TrackRow).where(TrackRow.session_id == session_id)
            if category:
                q = q.where(TrackRow.category == category)
            return [_row_dict(r) for r in db.scalars(q.order_by(TrackRow.first_seen))]

    def detections(self, session_id: str, limit: int = 5000) -> list[dict]:
        with self.Session() as db:
            return [_row_dict(r) for r in db.scalars(
                select(DetectionRow).where(DetectionRow.session_id == session_id)
                .order_by(DetectionRow.timestamp, DetectionRow.id).limit(limit))]

    def telemetry(self, session_id: str) -> list[dict]:
        cols = [FrameRow.frame_id, FrameRow.timestamp, FrameRow.sortie_id, FrameRow.zone_id, FrameRow.lat,
                FrameRow.lon, FrameRow.altitude_m, FrameRow.speed_mps, FrameRow.heading_deg, FrameRow.battery_pct,
                FrameRow.flight_mode, FrameRow.wind_speed_mps, FrameRow.gps_satellites,
                FrameRow.signal_strength_pct, FrameRow.lighting, FrameRow.camera]
        with self.Session() as db:
            rows = db.execute(select(*cols).where(FrameRow.session_id == session_id).order_by(FrameRow.timestamp))
            return [dict(r._mapping) for r in rows]

    def stats(self, session_id: str) -> dict:
        with self.Session() as db:
            def count(model, *where):
                return db.scalar(select(func.count()).select_from(model).where(model.session_id == session_id, *where))
            frames = count(FrameRow)
            span = db.execute(select(func.min(FrameRow.timestamp), func.max(FrameRow.timestamp))
                              .where(FrameRow.session_id == session_id)).one()
            by_cat = dict(db.execute(select(TrackRow.category, func.count()).where(TrackRow.session_id == session_id)
                                     .group_by(TrackRow.category)).all())
            by_sev = dict(db.execute(select(AlertRow.severity, func.count()).where(AlertRow.session_id == session_id)
                                     .group_by(AlertRow.severity)).all())
            by_subtype = dict(db.execute(select(DetectionRow.subtype, func.count()).where(
                DetectionRow.session_id == session_id).group_by(DetectionRow.subtype)).all())
            sorties = db.scalar(select(func.count(func.distinct(FrameRow.sortie_id))).where(FrameRow.session_id == session_id))
            return {
                "session_id": session_id, "frames": frames, "sorties": sorties,
                "detections": count(DetectionRow), "unique_objects": count(TrackRow), "events": count(EventRow),
                "alerts": count(AlertRow), "incidents": db.scalar(select(func.count(func.distinct(AlertRow.incident_id)))
                                                                  .where(AlertRow.session_id == session_id)),
                "start": span[0], "end": span[1], "objects_by_category": by_cat, "detections_by_subtype": by_subtype,
                "alerts_by_severity": by_sev, "fts_enabled": self.fts_enabled,
            }


def index_session(session: MonitoringSession, index: FrameIndex, detector: str = "simulated",
                  commit_every: int = 1):
    """Run the full pipeline over a session, indexing every frame as it is processed."""
    from .pipeline import MonitoringPipeline
    from .perception import get_detector
    pipe = MonitoringPipeline(detector=get_detector(detector))
    index.start_session(session, detector)
    sink = index.sink(session.session_id, pipe.intel, commit_every=commit_every)
    pipe.sinks.append(sink)
    pipe.run(session.frames)
    sink.flush()
    index.sync_alert_incidents(session.session_id, pipe.alerts.sorted_alerts())
    return pipe
