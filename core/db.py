"""SQLite schema, parameterised inserts, and search queries for AeroSentinel."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any, Iterator


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    zone TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL,
    altitude_m REAL NOT NULL,
    battery_pct REAL NOT NULL,
    description TEXT NOT NULL,
    source TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    type TEXT NOT NULL,
    label TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    visits INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER NOT NULL,
    entity_id INTEGER,
    type TEXT NOT NULL,
    subtype TEXT NOT NULL,
    color TEXT NOT NULL,
    model TEXT NOT NULL,
    action TEXT NOT NULL,
    FOREIGN KEY (frame_id) REFERENCES frames(id) ON DELETE CASCADE,
    FOREIGN KEY (entity_id) REFERENCES entities(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    rule TEXT NOT NULL,
    entity_id INTEGER,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    FOREIGN KEY (entity_id) REFERENCES entities(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS alert_frames (
    alert_id INTEGER NOT NULL,
    frame_id INTEGER NOT NULL,
    PRIMARY KEY (alert_id, frame_id),
    FOREIGN KEY (alert_id) REFERENCES alerts(id) ON DELETE CASCADE,
    FOREIGN KEY (frame_id) REFERENCES frames(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts);
CREATE INDEX IF NOT EXISTS idx_detections_type_subtype ON detections(type, subtype);
"""


@contextmanager
def get_connection(db_path: str | Path) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys and Row factory enabled, closing on exit."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: str | Path) -> None:
    """Create tables and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()


def clear_db(db_path: str | Path) -> None:
    """Clear all rows in a session database while preserving schema."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM alert_frames;")
        conn.execute("DELETE FROM alerts;")
        conn.execute("DELETE FROM detections;")
        conn.execute("DELETE FROM entities;")
        conn.execute("DELETE FROM frames;")
        conn.execute("DELETE FROM sqlite_sequence;")
        conn.commit()


def insert_frame(
    conn: sqlite3.Connection,
    ts: str,
    zone: str,
    lat: float,
    lon: float,
    altitude_m: float,
    battery_pct: float,
    description: str,
    source: str,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO frames (ts, zone, lat, lon, altitude_m, battery_pct, description, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (ts, zone, lat, lon, altitude_m, battery_pct, description, source),
    )
    return int(cur.lastrowid)


def insert_entity(
    conn: sqlite3.Connection,
    entity_type: str,
    label: str,
    first_seen: str,
    last_seen: str,
    visits: int = 0,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO entities (type, label, first_seen, last_seen, visits)
        VALUES (?, ?, ?, ?, ?)
        """,
        (entity_type, label, first_seen, last_seen, visits),
    )
    return int(cur.lastrowid)


def update_entity(
    conn: sqlite3.Connection,
    entity_id: int,
    last_seen: str,
    visits: int,
    label: str | None = None,
) -> None:
    if label is not None:
        conn.execute(
            "UPDATE entities SET last_seen = ?, visits = ?, label = ? WHERE id = ?",
            (last_seen, visits, label, entity_id),
        )
    else:
        conn.execute(
            "UPDATE entities SET last_seen = ?, visits = ? WHERE id = ?",
            (last_seen, visits, entity_id),
        )


def insert_detection(
    conn: sqlite3.Connection,
    frame_id: int,
    entity_id: int | None,
    det_type: str,
    subtype: str,
    color: str,
    model: str,
    action: str,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO detections (frame_id, entity_id, type, subtype, color, model, action)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (frame_id, entity_id, det_type, subtype, color, model, action),
    )
    return int(cur.lastrowid)


def insert_alert(
    conn: sqlite3.Connection,
    ts: str,
    rule: str,
    entity_id: int | None,
    severity: str,
    message: str,
    recommendation: str,
    evidence_frame_ids: list[int],
) -> int:
    cur = conn.execute(
        """
        INSERT INTO alerts (ts, rule, entity_id, severity, message, recommendation)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (ts, rule, entity_id, severity, message, recommendation),
    )
    alert_id = int(cur.lastrowid)
    for fid in evidence_frame_ids:
        conn.execute(
            "INSERT OR IGNORE INTO alert_frames (alert_id, frame_id) VALUES (?, ?)",
            (alert_id, fid),
        )
    return alert_id


def query_frames(
    db_path: str | Path,
    start_ts: str | None = None,
    end_ts: str | None = None,
    obj_type: str | None = None,
    subtype: str | None = None,
    color: str | None = None,
    zone: str | None = None,
    search_text: str | None = None,
) -> list[dict[str, Any]]:
    """Query frames joined with detections using parameterised filters."""
    sql = """
        SELECT DISTINCT
            f.id, f.ts, f.zone, f.lat, f.lon, f.altitude_m, f.battery_pct,
            f.description, f.source
        FROM frames f
        LEFT JOIN detections d ON d.frame_id = f.id
        WHERE 1=1
    """
    params: list[Any] = []

    if start_ts:
        sql += " AND f.ts >= ?"
        params.append(start_ts)
    if end_ts:
        sql += " AND f.ts <= ?"
        params.append(end_ts)
    if obj_type and obj_type.lower() != "all":
        sql += " AND LOWER(d.type) = LOWER(?)"
        params.append(obj_type)
    if subtype and subtype.lower() != "all":
        sql += " AND LOWER(d.subtype) LIKE LOWER(?)"
        params.append(f"%{subtype.strip()}%")
    if color and color.lower() != "all":
        sql += " AND LOWER(d.color) LIKE LOWER(?)"
        params.append(f"%{color.strip()}%")
    if zone and zone.lower() != "all":
        sql += " AND LOWER(f.zone) LIKE LOWER(?)"
        params.append(f"%{zone.strip()}%")
    if search_text and search_text.strip():
        term = f"%{search_text.strip()}%"
        sql += (
            " AND (LOWER(f.description) LIKE LOWER(?) "
            "OR LOWER(d.subtype) LIKE LOWER(?) "
            "OR LOWER(d.model) LIKE LOWER(?) "
            "OR LOWER(d.color) LIKE LOWER(?))"
        )
        params.extend([term, term, term, term])

    sql += " ORDER BY f.ts ASC, f.id ASC"

    with get_connection(db_path) as conn:
        frames = [dict(row) for row in conn.execute(sql, params).fetchall()]
        for frame in frames:
            dets = conn.execute(
                """
                SELECT id, entity_id, type, subtype, color, model, action
                FROM detections
                WHERE frame_id = ?
                ORDER BY id ASC
                """,
                (frame["id"],),
            ).fetchall()
            frame["detections"] = [dict(d) for d in dets]
    return frames


def get_all_alerts(db_path: str | Path) -> list[dict[str, Any]]:
    """Return all alerts ordered chronologically with their linked evidence frame IDs."""
    with get_connection(db_path) as conn:
        alerts = [
            dict(r)
            for r in conn.execute(
                "SELECT id, ts, rule, entity_id, severity, message, recommendation FROM alerts ORDER BY ts ASC, id ASC"
            ).fetchall()
        ]
        for alert in alerts:
            fids = conn.execute(
                "SELECT frame_id FROM alert_frames WHERE alert_id = ? ORDER BY frame_id ASC",
                (alert["id"],),
            ).fetchall()
            alert["evidence_frame_ids"] = [int(r["frame_id"]) for r in fids]
    return alerts


def get_all_entities(db_path: str | Path) -> list[dict[str, Any]]:
    """Return all tracked entities."""
    with get_connection(db_path) as conn:
        return [
            dict(r)
            for r in conn.execute(
                "SELECT id, type, label, first_seen, last_seen, visits FROM entities ORDER BY id ASC"
            ).fetchall()
        ]


def get_overview_stats(db_path: str | Path) -> dict[str, int]:
    """Return summary counts from the session database."""
    with get_connection(db_path) as conn:
        frames_count = conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]
        detections_count = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        alerts_count = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        critical_alerts = conn.execute(
            "SELECT COUNT(*) FROM alerts WHERE LOWER(severity) = 'critical'"
        ).fetchone()[0]
        vehicles_count = conn.execute(
            "SELECT COUNT(*) FROM entities WHERE type = 'vehicle'"
        ).fetchone()[0]
        people_count = conn.execute(
            "SELECT COUNT(*) FROM entities WHERE type = 'person'"
        ).fetchone()[0]
    return {
        "frames": int(frames_count),
        "detections": int(detections_count),
        "alerts": int(alerts_count),
        "critical_alerts": int(critical_alerts),
        "vehicles": int(vehicles_count),
        "people": int(people_count),
    }
