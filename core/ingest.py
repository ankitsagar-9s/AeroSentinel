"""Input validation, normalisation, and chronological ordering of drone frames."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


class IngestError(ValueError):
    """Raised when an input frame record fails schema or telemetry validation."""


REQUIRED_FIELDS = (
    "ts",
    "zone",
    "lat",
    "lon",
    "altitude_m",
    "battery_pct",
    "description",
)


@dataclass(frozen=True)
class FrameRecord:
    """Validated and normalised drone frame + telemetry record."""

    ts: str
    dt: datetime
    zone: str
    lat: float
    lon: float
    altitude_m: float
    battery_pct: float
    description: str


def parse_iso_timestamp(ts_raw: Any, index: int | None = None) -> datetime:
    """Parse a full ISO 8601 timestamp (date + time required)."""
    prefix = f"Frame {index}: " if index is not None else ""
    if not isinstance(ts_raw, str) or not ts_raw.strip():
        raise IngestError(f"{prefix}missing or empty 'ts' timestamp.")
    ts_str = ts_raw.strip()
    if "T" not in ts_str and " " not in ts_str:
        raise IngestError(
            f"{prefix}invalid timestamp '{ts_str}'. Full ISO 8601 date and time required (e.g. 2026-12-04T00:01:00)."
        )
    try:
        # Handle trailing 'Z' as UTC if present
        normalized = ts_str[:-1] + "+00:00" if ts_str.endswith("Z") else ts_str
        return datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise IngestError(
            f"{prefix}invalid ISO 8601 timestamp '{ts_str}': {exc}"
        ) from exc


def validate_frame(raw: dict[str, Any], index: int | None = None) -> FrameRecord:
    """Validate a single frame dictionary and return a normalised FrameRecord."""
    prefix = f"Frame {index}: " if index is not None else ""
    if not isinstance(raw, dict):
        raise IngestError(f"{prefix}frame must be a JSON object.")

    for field in REQUIRED_FIELDS:
        if field not in raw or raw[field] is None:
            raise IngestError(f"{prefix}missing required field '{field}'.")

    dt = parse_iso_timestamp(raw["ts"], index=index)
    # Strip timezone info only if mixing naive/aware? Keep canonical ISO string as provided
    # Normalize naive comparison if needed by converting aware to naive UTC or keeping consistent
    if dt.tzinfo is not None:
        dt_cmp = dt.replace(tzinfo=None)
    else:
        dt_cmp = dt

    zone = str(raw["zone"]).strip()
    if not zone:
        raise IngestError(f"{prefix}'zone' must be a non-empty string.")

    description = str(raw["description"]).strip()
    if not description:
        raise IngestError(f"{prefix}'description' must be a non-empty string.")

    try:
        lat = float(raw["lat"])
        lon = float(raw["lon"])
        altitude_m = float(raw["altitude_m"])
        battery_pct = float(raw["battery_pct"])
    except (TypeError, ValueError) as exc:
        raise IngestError(f"{prefix}numeric telemetry field invalid: {exc}") from exc

    if not (-90.0 <= lat <= 90.0):
        raise IngestError(f"{prefix}'lat' ({lat}) must be between -90 and 90.")
    if not (-180.0 <= lon <= 180.0):
        raise IngestError(f"{prefix}'lon' ({lon}) must be between -180 and 180.")
    if altitude_m < 0.0:
        raise IngestError(f"{prefix}'altitude_m' ({altitude_m}) cannot be negative.")
    if not (0.0 <= battery_pct <= 100.0):
        raise IngestError(
            f"{prefix}'battery_pct' ({battery_pct}) must be between 0 and 100."
        )

    return FrameRecord(
        ts=dt_cmp.isoformat(timespec="seconds"),
        dt=dt_cmp,
        zone=zone,
        lat=lat,
        lon=lon,
        altitude_m=altitude_m,
        battery_pct=battery_pct,
        description=description,
    )


def ingest_frames(raw_frames: list[dict[str, Any]]) -> list[FrameRecord]:
    """Validate all frames and return them sorted in chronological order."""
    if not isinstance(raw_frames, list):
        raise IngestError("Input payload must be a list of frame objects.")
    validated = [validate_frame(item, index=i) for i, item in enumerate(raw_frames)]
    validated.sort(key=lambda f: f.dt)
    return validated
