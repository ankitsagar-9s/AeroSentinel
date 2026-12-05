"""Central configuration for AeroSentinel models, thresholds, and schemas."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def get_secret(key: str, default: str = "") -> str:
    """Read configuration from Streamlit secrets first, falling back to environment variables."""
    try:
        import streamlit as st

        val = st.secrets[key]
        if val is not None and str(val).strip():
            return str(val).strip()
    except Exception:
        pass
    env_val = os.getenv(key)
    if env_val and env_val.strip():
        return env_val.strip()
    return default


def _get_secret_or_env(key: str, default: str = "") -> str:
    """Backward-compatible alias for get_secret."""
    return get_secret(key, default)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCENARIOS_DIR = DATA_DIR / "scenarios"
VIDEO_DIR = DATA_DIR / "video"
CACHE_DIR = DATA_DIR / "cache"

PROMPT_VERSION = "v4"
SCHEMA_VERSION = "v1"

MODEL_CONFIG = {
    "text_mode": {
        "provider": _get_secret_or_env("TEXT_MODEL_PROVIDER", "groq"),
        "model": _get_secret_or_env("TEXT_MODEL_NAME", "openai/gpt-oss-20b"),
    },
    "video_vision": {
        "provider": _get_secret_or_env("VIDEO_VISION_PROVIDER", "google"),
        "model": _get_secret_or_env("VIDEO_VISION_MODEL", "gemini-3.5-flash-lite"),
    },
    "video_reasoning": {
        "provider": _get_secret_or_env("VIDEO_REASONING_PROVIDER", "groq"),
        "model": _get_secret_or_env("VIDEO_REASONING_MODEL", "openai/gpt-oss-20b"),
    },
}

ALLOWED_TYPES = ("person", "vehicle", "animal", "hazard")
ALLOWED_ACTIONS = (
    "standing",
    "walking",
    "entering",
    "leaving",
    "parked",
    "climbing",
    "forcing",
    "other",
)

# All deterministic alert thresholds and time windows in one place
ALERT_THRESHOLDS = {
    "night_presence_start_hour": 0,   # 00:00 inclusive
    "night_presence_end_hour": 5,     # 05:00 exclusive
    "loitering_night_start_hour": 22, # 22:00 inclusive
    "loitering_night_end_hour": 5,    # 05:00 exclusive
    "loitering_min_dwell_seconds": 120,  # 2 minutes
    "person_track_max_gap_seconds": 300, # 5 minutes
    "alert_cooldown_seconds": 600,       # 10 minutes
    "battery_low_threshold_pct": 25.0,
    "battery_recovery_threshold_pct": 80.0,
    "gate_keyword": "gate",
    "repeat_vehicle_min_visits": 2,
}

VIDEO_CONFIG = {
    "sample_interval_seconds": 2.0,
    "max_sampled_frames": 12,
    "max_file_size_mb": 50,
    "default_zone": "perimeter",
    "default_lat": 18.5204,
    "default_lon": 73.8567,
    "default_altitude_m": 15.0,
    "default_battery_pct": 85.0,
}


def get_api_key(provider: str) -> str:
    """Return the API key for the given provider without ever logging or exposing it."""
    mapping = {
        "groq": "GROQ_API_KEY",
        "google": "GEMINI_API_KEY",
        "gemini": "GEMINI_API_KEY",
    }
    env_name = mapping.get(provider.lower(), "")
    return _get_secret_or_env(env_name, "") if env_name else ""
