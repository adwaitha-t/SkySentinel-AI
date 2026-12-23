"""Shared data contracts for the whole pipeline.

Every stage (simulator -> perception -> intelligence -> alerts -> index -> assistant)
passes these models, so a real camera or a real CV model can replace the simulator or
the detector without touching the stages after it.
"""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FlightMode(str, Enum):
    DOCKED = "DOCKED"
    TAKEOFF = "TAKEOFF"
    PATROL = "PATROL"
    HOVER = "HOVER"          # holding position to observe something
    RTL = "RTL"              # return to launch / dock
    LANDING = "LANDING"


class Lighting(str, Enum):
    DAY = "day"
    DUSK = "dusk"
    NIGHT = "night"


class ObjectCategory(str, Enum):
    PERSON = "person"
    VEHICLE = "vehicle"
    ANIMAL = "animal"


class Zone(BaseModel):
    """A named area of the monitored property."""
    model_config = ConfigDict(frozen=True)

    zone_id: str
    name: str
    lat: float
    lon: float
    radius_m: float = Field(gt=0)
    restricted: bool = False
    perimeter: bool = False   # on the property boundary (entry/exit point or fence)
    on_property: bool = True  # False for public areas the camera can see (e.g. the street)
    description: str = ""


class Telemetry(BaseModel):
    """One telemetry sample, taken at the same instant as its video frame.

    Hard physical limits are enforced here (a reading outside them is corrupt data and
    is rejected). Operational limits, such as the 120 m altitude ceiling, are *not*
    enforced here: those readings are valid data that the alert engine must flag.
    """
    timestamp: datetime
    sortie_id: str
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    altitude_m: float = Field(ge=0, le=1000, description="Height above the dock (AGL)")
    speed_mps: float = Field(ge=0, le=40)
    heading_deg: float = Field(ge=0, lt=360)
    battery_pct: float = Field(ge=0, le=100)
    flight_mode: FlightMode
    wind_speed_mps: float = Field(ge=0, le=60, default=0.0)
    gps_satellites: int = Field(ge=0, le=40, default=14)
    signal_strength_pct: float = Field(ge=0, le=100, default=95.0)


class SceneObject(BaseModel):
    """Ground-truth annotation of one object in a simulated frame.

    This is what an ideal detector would report. `gt_track_id` is the simulator's
    own identity for the object; it exists so tests can score re-identification.
    Perception must never pass it downstream (a real camera has no such label).
    """
    gt_track_id: str
    category: ObjectCategory
    subtype: str                      # e.g. pickup_truck, box_truck, sedan, adult, cat
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    plate: Optional[str] = None
    attributes: list[str] = Field(default_factory=list)   # e.g. ["dark hoodie", "carrying bag"]
    action: str                       # entering, exiting, parked, standing, walking, climbing ...
    zone_id: str
    confidence: float = Field(ge=0, le=1, default=0.9)


class Frame(BaseModel):
    """One video frame: a text caption (what a vision-language model would say),
    the telemetry at that instant, and the simulated ground truth."""
    frame_id: int = Field(ge=1)
    timestamp: datetime
    sortie_id: str
    camera: str = Field(pattern="^(EO|IR)$")   # EO = daylight colour, IR = thermal at night
    lighting: Lighting
    zone_id: str                               # zone the camera is pointed at
    description: str = Field(min_length=3)
    telemetry: Telemetry
    annotations: list[SceneObject] = Field(default_factory=list)

    @field_validator("telemetry")
    @classmethod
    def _telemetry_time_matches(cls, tel: Telemetry, info):
        ts = info.data.get("timestamp")
        if ts is not None and tel.timestamp != ts:
            raise ValueError("telemetry timestamp must equal the frame timestamp")
        return tel


class Detection(BaseModel):
    """One object found in one frame by a detector (perception output).

    Unlike `SceneObject` it carries no identity: deciding that two detections are the
    same truck is the intelligence engine's job, as it would be with a real camera.
    """
    frame_id: int
    timestamp: datetime
    category: ObjectCategory
    subtype: str
    color: Optional[str] = None
    make: Optional[str] = None
    model: Optional[str] = None
    plate: Optional[str] = None
    attributes: list[str] = Field(default_factory=list)
    action: str = "observed"
    zone_id: str
    lat: float                      # object location (centre of the zone it is in)
    lon: float
    confidence: float = Field(ge=0, le=1)
    source: str                     # which detector produced it: "simulated", "caption", ...

    def label(self) -> str:
        """Human-readable name, e.g. 'blue Ford F150 pickup truck' or 'person in dark hoodie'."""
        return describe_object(self.category, self.subtype, self.color, self.make, self.model, self.attributes)


def describe_object(category: ObjectCategory, subtype: str, color: Optional[str], make: Optional[str],
                    model: Optional[str], attributes: list[str]) -> str:
    if category == ObjectCategory.VEHICLE:
        parts = [color, make, model, subtype.replace("_", " ")]
        return " ".join(p for p in parts if p)
    if category == ObjectCategory.PERSON:
        garments = [a for a in attributes if any(g in a for g in _GARMENT_WORDS)]
        role = next((a for a in attributes if a in _ROLE_WORDS), None)
        base = role or "person"
        return f"{base} in {garments[0]}" if garments else base
    return " ".join(p for p in (color, subtype) if p)


_GARMENT_WORDS = ("hoodie", "jacket", "vest", "uniform", "overalls", "shirt", "coat")
_ROLE_WORDS = ("security guard", "delivery worker", "gardener")


class Observation(BaseModel):
    """A detection after the intelligence engine has linked it to a track."""
    observation_id: int
    frame_id: int
    timestamp: datetime
    track_id: str
    label: str
    category: ObjectCategory
    action: str
    zone_id: str
    zone_name: str
    lat: float
    lon: float
    confidence: float
    match_basis: str                # how the track was chosen: new, plate, appearance, continuity

    def log_line(self) -> str:
        """The assignment's log format: 'Blue Ford F150 spotted at garage, 12:00.'"""
        what = self.label[0].upper() + self.label[1:]
        return f"{what} {_ACTION_VERBS.get(self.action, 'spotted at')} {self.zone_name.lower()}, {self.timestamp:%H:%M}."


_ACTION_VERBS = {
    "entering": "entering at", "exiting": "exiting at", "parked": "parked at", "circling": "circling at",
    "standing": "standing at", "pacing": "pacing at", "walking": "walking at", "climbing": "climbing at",
    "tampering": "tampering with property at", "carrying": "carrying an item at", "unloading": "unloading at",
    "working": "working at", "exiting_vehicle": "getting out of a vehicle at",
    "entering_vehicle": "getting into a vehicle at",
}


class Event(BaseModel):
    """A higher-level fact the engine concluded from one or more observations,
    e.g. a vehicle entry, a repeat appearance, or a person who stayed in one place."""
    event_id: int
    timestamp: datetime
    event_type: str
    track_id: Optional[str] = None
    zone_id: Optional[str] = None
    description: str
    frame_ids: list[int] = Field(default_factory=list)
    details: dict = Field(default_factory=dict)


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ["low", "medium", "high", "critical"].index(self.value)


class Alert(BaseModel):
    """A security or flight-safety alert. Raised on the frame that triggers it and
    updated in place (more frames, higher severity) while the situation continues."""
    alert_id: str
    rule_id: str
    severity: Severity
    title: str
    description: str
    recommendation: str
    created_at: datetime            # timestamp of the frame that triggered it
    updated_at: datetime
    zone_id: Optional[str] = None
    track_ids: list[str] = Field(default_factory=list)
    frame_ids: list[int] = Field(default_factory=list)       # supporting evidence frames
    evidence: list[str] = Field(default_factory=list)        # why the rule fired, in words
    confidence: float = Field(ge=0, le=1, default=0.9)
    incident_id: Optional[str] = None
    history: list[str] = Field(default_factory=list)         # escalations over time


class Session(BaseModel):
    """A whole monitoring session (one day of sorties over one property)."""
    session_id: str
    property_name: str
    started_at: datetime
    ended_at: datetime
    zones: list[Zone]
    frames: list[Frame]
    is_simulated: bool = True
