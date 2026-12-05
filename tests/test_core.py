"""Offline automated tests for AeroSentinel Phase 1 core pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config import SCENARIOS_DIR
from core.analyzer import format_detection_log, keyword_analyze
from core.db import get_all_alerts, get_all_entities, query_frames
from core.ingest import IngestError, ingest_frames
from core.pipeline import process_frames


def _load_scenario(name: str) -> list[dict]:
    path = Path(SCENARIOS_DIR) / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_blue_truck_at_garage_logged(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-03T12:00:00",
            "zone": "garage",
            "lat": 18.5206,
            "lon": 73.8569,
            "altitude_m": 15,
            "battery_pct": 88,
            "description": "Blue Ford F150 spotted at garage",
        }
    ]
    process_frames(frames, db_path)
    rows = query_frames(db_path)
    assert len(rows) == 1
    assert rows[0]["zone"] == "garage"
    assert rows[0]["ts"] == "2026-12-03T12:00:00"
    det = rows[0]["detections"][0]
    assert det["type"] == "vehicle"
    assert det["subtype"] == "truck"
    assert det["color"] == "blue"
    assert det["model"] == "Ford F150"
    assert format_detection_log(det, rows[0]["zone"], rows[0]["ts"]) == "Blue Ford F150 spotted at garage, 12:00."


def test_person_at_gate_0001_raises_night_presence(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-04T00:01:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 76,
            "description": "A person in a dark hoodie standing at the gate",
        }
    ]
    process_frames(frames, db_path)
    alerts = get_all_alerts(db_path)
    assert len(alerts) == 1
    assert alerts[0]["rule"] == "Night presence"
    assert alerts[0]["severity"] == "Medium"
    assert len(alerts[0]["evidence_frame_ids"]) == 1


def test_same_person_at_gate_2min_night_raises_loitering(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-04T00:01:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 76,
            "description": "A person in a dark hoodie standing at the gate",
        },
        {
            "ts": "2026-12-04T00:04:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 74,
            "description": "A person in a dark hoodie standing at the gate",
        },
    ]
    process_frames(frames, db_path)
    alerts = get_all_alerts(db_path)
    rules = [a["rule"] for a in alerts]
    assert "Night presence" in rules
    assert "Loitering" in rules
    loiter = [a for a in alerts if a["rule"] == "Loitering"][0]
    assert loiter["severity"] == "High"
    assert len(loiter["evidence_frame_ids"]) == 2


def test_person_at_gate_1400_raises_nothing(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-03T14:00:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 85,
            "description": "A person in a blue shirt standing at the main gate",
        },
        {
            "ts": "2026-12-03T14:03:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 84,
            "description": "A person in a blue shirt standing at the main gate",
        },
    ]
    process_frames(frames, db_path)
    alerts = get_all_alerts(db_path)
    assert alerts == []


def test_second_matching_truck_entry_gives_visit_count_2(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-03T09:00:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 90,
            "description": "Blue Ford F150 truck entering through the main gate",
        },
        {
            "ts": "2026-12-03T09:10:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 88,
            "description": "Blue Ford F150 truck leaving the main gate",
        },
        {
            "ts": "2026-12-03T11:00:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 84,
            "description": "Blue Ford F150 truck entering again at the main gate",
        },
    ]
    process_frames(frames, db_path)
    entities = get_all_entities(db_path)
    trucks = [e for e in entities if e["type"] == "vehicle"]
    assert len(trucks) == 1
    assert trucks[0]["visits"] == 2
    assert "likely the same vehicle" in trucks[0]["label"]
    alerts = get_all_alerts(db_path)
    assert any(a["rule"] == "Repeat vehicle" and a["severity"] == "Info" for a in alerts)


def test_query_truck_returns_only_truck_frames(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = _load_scenario("normal_day")
    process_frames(frames, db_path)
    truck_rows = query_frames(db_path, subtype="truck")
    assert len(truck_rows) == 1
    assert "Ford F150" in truck_rows[0]["description"]


def test_repeated_frames_do_not_duplicate_alerts_inside_cooldown(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-04T00:01:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 76,
            "description": "Person standing at the gate",
        },
        {
            "ts": "2026-12-04T00:02:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 75,
            "description": "Person standing at the gate",
        },
        {
            "ts": "2026-12-04T00:05:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 74,
            "description": "Person standing at the gate",
        },
    ]
    process_frames(frames, db_path)
    alerts = get_all_alerts(db_path)
    night_presence_alerts = [a for a in alerts if a["rule"] == "Night presence"]
    assert len(night_presence_alerts) == 1


def test_third_repeat_vehicle_cooldown_and_after_cooldown(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-03T09:00:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 90,
            "description": "Blue Ford F150 truck entering main gate",
        },
        {
            "ts": "2026-12-03T10:00:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 88,
            "description": "Blue Ford F150 truck entering main gate",
        },
        {
            "ts": "2026-12-03T10:05:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 87,
            "description": "Blue Ford F150 truck entering main gate",
        },
        {
            "ts": "2026-12-03T10:20:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 85,
            "description": "Blue Ford F150 truck entering main gate",
        },
    ]
    process_frames(frames, db_path)
    alerts = [a for a in get_all_alerts(db_path) if a["rule"] == "Repeat vehicle"]
    # 10:00 triggers (visit 2), 10:05 suppressed by 10-min cooldown, 10:20 triggers (visit 4)
    assert len(alerts) == 2
    assert alerts[0]["ts"] == "2026-12-03T10:00:00"
    assert alerts[1]["ts"] == "2026-12-03T10:20:00"


def test_two_fully_unknown_vehicles_not_merged(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-03T09:00:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 90,
            "description": "A truck entering the main gate",
        },
        {
            "ts": "2026-12-03T11:00:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 85,
            "description": "A truck entering the main gate",
        },
    ]
    process_frames(frames, db_path)
    vehicles = [e for e in get_all_entities(db_path) if e["type"] == "vehicle"]
    assert len(vehicles) == 2
    assert get_all_alerts(db_path) == []


def test_unknown_vehicle_attribute_does_not_conflict_with_known(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-03T09:00:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 90,
            "description": "Blue truck entering the main gate",
        },
        {
            "ts": "2026-12-03T11:00:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 85,
            "description": "Blue Ford F150 truck entering the main gate",
        },
    ]
    process_frames(frames, db_path)
    vehicles = [e for e in get_all_entities(db_path) if e["type"] == "vehicle"]
    assert len(vehicles) == 1
    assert vehicles[0]["visits"] == 2


def test_person_continuity_across_midnight(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-03T23:59:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 14,
            "battery_pct": 78,
            "description": "A person in a dark hoodie standing at the gate",
        },
        {
            "ts": "2026-12-04T00:01:30",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 14,
            "battery_pct": 76,
            "description": "A person in a dark hoodie still standing at the gate",
        },
        {
            "ts": "2026-12-04T00:04:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 14,
            "battery_pct": 74,
            "description": "Person in dark hoodie pacing near the gate",
        },
    ]
    process_frames(frames, db_path)
    people = [e for e in get_all_entities(db_path) if e["type"] == "person"]
    assert len(people) == 1
    assert people[0]["first_seen"] == "2026-12-03T23:59:00"
    assert people[0]["last_seen"] == "2026-12-04T00:04:00"
    alerts = get_all_alerts(db_path)
    rules = {a["rule"] for a in alerts}
    assert "Loitering" in rules
    assert "Night presence" in rules


def test_invalid_model_json_falls_back_safely(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"

    def broken_analyzer(_frame):
        return {"bad_key": "not_detections"}, "model"

    frames = [
        {
            "ts": "2026-12-03T12:00:00",
            "zone": "garage",
            "lat": 18.5206,
            "lon": 73.8569,
            "altitude_m": 15,
            "battery_pct": 88,
            "description": "Blue Ford F150 spotted at garage",
        }
    ]
    process_frames(frames, db_path, analyzer_fn=broken_analyzer)
    rows = query_frames(db_path)
    assert len(rows) == 1
    assert rows[0]["source"] == "fallback"
    assert rows[0]["detections"][0]["model"] == "Ford F150"


def test_tricky_wording_negation_depiction_and_crouching(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    frames = [
        {
            "ts": "2026-12-03T13:00:00",
            "zone": "north fence",
            "lat": 18.5209,
            "lon": 73.8566,
            "altitude_m": 15,
            "battery_pct": 88,
            "description": "Someone crouching by the fence",
        },
        {
            "ts": "2026-12-03T13:05:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 87,
            "description": "No one at the gate",
        },
        {
            "ts": "2026-12-03T13:10:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 15,
            "battery_pct": 86,
            "description": "A poster of a man taped to the gate post",
        },
    ]
    process_frames(frames, db_path)
    rows = query_frames(db_path)
    assert len(rows) == 3
    # Frame 0: crouching -> person with action 'other'
    assert len(rows[0]["detections"]) == 1
    assert rows[0]["detections"][0]["type"] == "person"
    assert rows[0]["detections"][0]["action"] == "other"
    # Frame 1: "No one at the gate" -> 0 detections
    assert rows[1]["detections"] == []
    # Frame 2: "A poster of a man" -> 0 detections
    assert rows[2]["detections"] == []


def test_invalid_timestamps_and_missing_fields_rejected() -> None:
    with pytest.raises(IngestError):
        ingest_frames([{"ts": "12:00", "zone": "gate", "lat": 18.5, "lon": 73.8, "altitude_m": 10, "battery_pct": 80, "description": "test"}])
    with pytest.raises(IngestError):
        ingest_frames([{"ts": "2026-12-03T12:00:00", "zone": "gate", "lat": 18.5, "lon": 73.8, "altitude_m": 10, "description": "missing battery"}])
    with pytest.raises(IngestError):
        ingest_frames([{"ts": "2026-12-03T12:00:00", "zone": "gate", "lat": 18.5, "lon": 73.8, "altitude_m": 10, "battery_pct": 120, "description": "invalid battery"}])


def test_intrusion_and_fire_scenarios_link_evidence(tmp_path: Path) -> None:
    db_intrusion = tmp_path / "intrusion.db"
    process_frames(_load_scenario("intrusion"), db_intrusion)
    intrusion_alerts = get_all_alerts(db_intrusion)
    assert len(intrusion_alerts) >= 1
    assert intrusion_alerts[0]["rule"] == "Intrusion"
    assert intrusion_alerts[0]["severity"] == "Critical"
    assert len(intrusion_alerts[0]["evidence_frame_ids"]) >= 1

    db_fire = tmp_path / "fire.db"
    process_frames(_load_scenario("fire"), db_fire)
    fire_alerts = get_all_alerts(db_fire)
    assert len(fire_alerts) >= 1
    assert fire_alerts[0]["rule"] == "Fire or smoke"
    assert fire_alerts[0]["severity"] == "Critical"
    assert len(fire_alerts[0]["evidence_frame_ids"]) >= 1


def test_drone_safety_deduplication_resets_at_80_pct(tmp_path: Path) -> None:
    db_path = tmp_path / "battery.db"
    frames = _load_scenario("low_battery")
    process_frames(frames, db_path)
    alerts = get_all_alerts(db_path)
    battery_alerts = [a for a in alerts if a["rule"] == "Drone safety"]
    # 24% -> alert 1; 18% -> suppressed; 85% -> resets; 22% -> alert 2
    assert len(battery_alerts) == 2
    assert battery_alerts[0]["ts"] == "2026-12-03T15:00:00"
    assert battery_alerts[1]["ts"] == "2026-12-03T17:30:00"


def test_normal_day_scenario_raises_no_alerts(tmp_path: Path) -> None:
    db_path = tmp_path / "normal.db"
    process_frames(_load_scenario("normal_day"), db_path)
    assert get_all_alerts(db_path) == []
