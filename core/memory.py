"""Heuristic context memory for vehicle continuity and person tracks."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import sqlite3

from config import ALERT_THRESHOLDS
from core.db import insert_entity, update_entity


@dataclass
class TrackedEntity:
    """In-memory representation of a tracked entity within a session."""

    id: int
    type: str
    subtype: str
    color: str
    model: str
    label: str
    zone: str
    first_seen: datetime
    last_seen: datetime
    visits: int = 0
    visits_by_date: dict[str, int] = field(default_factory=dict)
    frame_ids: list[int] = field(default_factory=list)


def _attributes_conflict(a: str, b: str) -> bool:
    """Return True only when both attributes are known and differ."""
    a_norm = a.strip().lower()
    b_norm = b.strip().lower()
    if a_norm == "unknown" or b_norm == "unknown":
        return False
    return a_norm != b_norm


def _build_label(det: dict[str, str], is_match: bool = False) -> str:
    parts: list[str] = []
    if det["color"] != "unknown":
        parts.append(det["color"])
    if det["model"] != "unknown":
        parts.append(det["model"])
    elif det["subtype"] != "unknown":
        parts.append(det["subtype"])
    else:
        parts.append(det["type"])
    base = " ".join(parts)
    if det["type"] == "vehicle" and is_match:
        return f"likely the same vehicle ({base})"
    return base


class ContextMemory:
    """Maintains heuristic vehicle and person continuity across chronologically ordered frames."""

    def __init__(self) -> None:
        self.entities: list[TrackedEntity] = []
        self.max_person_gap_seconds: int = ALERT_THRESHOLDS["person_track_max_gap_seconds"]

    def match_or_create(
        self,
        conn: sqlite3.Connection,
        det: dict[str, str],
        frame_id: int,
        dt: datetime,
        ts: str,
        zone: str,
    ) -> tuple[TrackedEntity | None, bool]:
        """Match detection to an existing entity or create a new one.

        Returns (TrackedEntity | None, is_repeat_match).
        """
        det_type = det["type"]
        if det_type == "vehicle":
            return self._handle_vehicle(conn, det, frame_id, dt, ts, zone)
        if det_type == "person":
            return self._handle_person(conn, det, frame_id, dt, ts, zone)
        return None, False

    def _handle_vehicle(
        self,
        conn: sqlite3.Connection,
        det: dict[str, str],
        frame_id: int,
        dt: datetime,
        ts: str,
        zone: str,
    ) -> tuple[TrackedEntity, bool]:
        subtype = det["subtype"].lower()
        color = det["color"].lower()
        model = det["model"].lower()
        date_key = dt.date().isoformat()

        matched: TrackedEntity | None = None
        for ent in self.entities:
            if ent.type != "vehicle" or ent.subtype.lower() != subtype:
                continue
            if _attributes_conflict(ent.color, color) or _attributes_conflict(ent.model, model):
                continue
            # Require at least one shared known attribute (color or model)
            has_shared_color = ent.color.lower() != "unknown" and ent.color.lower() == color
            has_shared_model = ent.model.lower() != "unknown" and ent.model.lower() == model
            if not (has_shared_color or has_shared_model):
                continue
            matched = ent
            break

        is_entering = det["action"] == "entering"

        if matched is not None:
            # Enrich unknown attributes if new frame provides them
            if matched.color == "unknown" and color != "unknown":
                matched.color = det["color"]
            if matched.model == "unknown" and model != "unknown":
                matched.model = det["model"]
            matched.last_seen = dt
            matched.zone = zone
            matched.frame_ids.append(frame_id)
            if is_entering:
                matched.visits += 1
                matched.visits_by_date[date_key] = matched.visits_by_date.get(date_key, 0) + 1
            matched.label = _build_label(
                {
                    "type": "vehicle",
                    "subtype": matched.subtype,
                    "color": matched.color,
                    "model": matched.model,
                },
                is_match=True,
            )
            update_entity(
                conn,
                entity_id=matched.id,
                last_seen=ts,
                visits=matched.visits,
                label=matched.label,
            )
            return matched, True

        initial_visits = 1 if is_entering else 0
        visits_by_date = {date_key: 1} if is_entering else {}
        label = _build_label(det, is_match=False)
        ent_id = insert_entity(
            conn,
            entity_type="vehicle",
            label=label,
            first_seen=ts,
            last_seen=ts,
            visits=initial_visits,
        )
        new_ent = TrackedEntity(
            id=ent_id,
            type="vehicle",
            subtype=det["subtype"],
            color=det["color"],
            model=det["model"],
            label=label,
            zone=zone,
            first_seen=dt,
            last_seen=dt,
            visits=initial_visits,
            visits_by_date=visits_by_date,
            frame_ids=[frame_id],
        )
        self.entities.append(new_ent)
        return new_ent, False

    def _handle_person(
        self,
        conn: sqlite3.Connection,
        det: dict[str, str],
        frame_id: int,
        dt: datetime,
        ts: str,
        zone: str,
    ) -> tuple[TrackedEntity, bool]:
        zone_norm = zone.strip().lower()
        matched: TrackedEntity | None = None

        # Search most recent matching person track in the same zone within max gap
        for ent in reversed(self.entities):
            if ent.type != "person":
                continue
            if ent.zone.strip().lower() != zone_norm:
                continue
            gap_seconds = (dt - ent.last_seen).total_seconds()
            if gap_seconds < 0 or gap_seconds > self.max_person_gap_seconds:
                continue
            if _attributes_conflict(ent.color, det["color"]):
                continue
            if _attributes_conflict(ent.subtype, det["subtype"]):
                continue
            matched = ent
            break

        if matched is not None:
            if matched.color == "unknown" and det["color"] != "unknown":
                matched.color = det["color"]
            matched.last_seen = dt
            matched.frame_ids.append(frame_id)
            matched.visits += 1
            update_entity(
                conn,
                entity_id=matched.id,
                last_seen=ts,
                visits=matched.visits,
            )
            return matched, True

        label = _build_label(det, is_match=False)
        ent_id = insert_entity(
            conn,
            entity_type="person",
            label=label,
            first_seen=ts,
            last_seen=ts,
            visits=1,
        )
        new_ent = TrackedEntity(
            id=ent_id,
            type="person",
            subtype=det["subtype"],
            color=det["color"],
            model="unknown",
            label=label,
            zone=zone,
            first_seen=dt,
            last_seen=dt,
            visits=1,
            frame_ids=[frame_id],
        )
        self.entities.append(new_ent)
        return new_ent, False
