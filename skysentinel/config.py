"""Runtime configuration, read from environment variables (and a local .env file).

Credentials are never hard-coded: GEMINI_API_KEY is read from the environment only.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip())
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip())
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "").strip()
        or f"sqlite:///{PROJECT_ROOT / 'data' / 'skysentinel.db'}"
    )
    api_base_url: str = field(default_factory=lambda: os.getenv("API_BASE_URL", "").strip().rstrip("/"))
    sim_seed: int = field(default_factory=lambda: _env_int("SIM_SEED", 42))

    # Flight-safety envelope used by telemetry checks and the alert engine.
    max_altitude_m: float = 120.0   # typical regulatory ceiling (India DGCA / FAA Part 107: 400 ft)
    min_patrol_altitude_m: float = 20.0
    max_speed_mps: float = 20.0

    @property
    def gemini_enabled(self) -> bool:
        return bool(self.gemini_api_key)


def get_settings() -> Settings:
    """Build settings fresh each call so tests can monkeypatch the environment."""
    return Settings()
