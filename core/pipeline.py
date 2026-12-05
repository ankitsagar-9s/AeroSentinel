"""End-to-end processing pipeline: ingest -> analyze -> memory -> rules -> SQLite."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from core.analyzer import analyze_frame_description, keyword_analyze, validate_detection_payload
from core.db import get_connection, init_db, insert_detection, insert_frame
from core.ingest import FrameRecord, ingest_frames
from core.memory import ContextMemory, TrackedEntity
from core.rules import RuleEngine, assess_contextual_alerts_with_llm


AnalyzerFn = Callable[[FrameRecord], tuple[dict[str, list[dict[str, str]]], str]]


def default_analyzer(frame: FrameRecord) -> tuple[dict[str, list[dict[str, str]]], str]:
    """Default analyzer: cache -> Groq LLM (when configured) -> keyword fallback."""
    return analyze_frame_description(frame.description, use_llm=True)


def process_frames(
    raw_frames: list[dict[str, Any]],
    db_path: str | Path,
    analyzer_fn: AnalyzerFn | None = None,
    memory: ContextMemory | None = None,
    rule_engine: RuleEngine | None = None,
) -> dict[str, Any]:
    """Validate, analyze, track, evaluate rules, and persist frames into SQLite."""
    init_db(db_path)
    frames = ingest_frames(raw_frames)
    analyze = analyzer_fn or default_analyzer
    mem = memory if memory is not None else ContextMemory()
    engine = rule_engine if rule_engine is not None else RuleEngine()

    processed_frame_ids: list[int] = []
    created_alert_ids: list[int] = []

    with get_connection(db_path) as conn:
        for frame in frames:
            try:
                raw_payload, source = analyze(frame)
                payload = validate_detection_payload(raw_payload)
            except Exception:
                payload = keyword_analyze(frame.description)
                source = "fallback"

            frame_id = insert_frame(
                conn=conn,
                ts=frame.ts,
                zone=frame.zone,
                lat=frame.lat,
                lon=frame.lon,
                altitude_m=frame.altitude_m,
                battery_pct=frame.battery_pct,
                description=frame.description,
                source=source,
            )
            processed_frame_ids.append(frame_id)

            dets_with_entities: list[tuple[dict[str, str], TrackedEntity | None]] = []
            for det in payload["detections"]:
                entity, _ = mem.match_or_create(
                    conn=conn,
                    det=det,
                    frame_id=frame_id,
                    dt=frame.dt,
                    ts=frame.ts,
                    zone=frame.zone,
                )
                insert_detection(
                    conn=conn,
                    frame_id=frame_id,
                    entity_id=entity.id if entity is not None else None,
                    det_type=det["type"],
                    subtype=det["subtype"],
                    color=det["color"],
                    model=det["model"],
                    action=det["action"],
                )
                dets_with_entities.append((det, entity))

            alert_ids = engine.evaluate_frame(
                conn=conn,
                frame=frame,
                frame_id=frame_id,
                detections_with_entities=dets_with_entities,
            )
            created_alert_ids.extend(alert_ids)

        conn.commit()

    if analyzer_fn is None:
        ai_alert_ids = assess_contextual_alerts_with_llm(db_path)
        created_alert_ids.extend(ai_alert_ids)

    return {
        "frames_processed": len(processed_frame_ids),
        "frame_ids": processed_frame_ids,
        "alerts_created": len(created_alert_ids),
        "alert_ids": created_alert_ids,
    }
