"""Evidence-grounded session summary and follow-up Q&A using safe SQLite retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config import MODEL_CONFIG, get_api_key
from core.db import get_all_alerts, get_all_entities, query_frames
from core.llm import call_groq_chat, get_cached_value, make_cache_key, set_cached_value


def _deterministic_summary(frames: list[dict], alerts: list[dict], entities: list[dict]) -> str:
    if not frames:
        return "No frames have been processed in this session yet."
    start_t = frames[0]["ts"]
    end_t = frames[-1]["ts"]
    vehicles = sum(1 for e in entities if e["type"] == "vehicle")
    people = sum(1 for e in entities if e["type"] == "person")
    return (
        f"Between {start_t} and {end_t}, {len(frames)} simulated frames were analysed, "
        f"tracking {vehicles} vehicle(s) and {people} person track(s) with {len(alerts)} alert(s) raised."
    )


def generate_session_summary(db_path: str | Path, use_llm: bool = True) -> tuple[str, str]:
    """Return (one_sentence_summary, provenance) grounded in stored SQLite records."""
    frames = query_frames(db_path)
    alerts = get_all_alerts(db_path)
    entities = get_all_entities(db_path)
    fallback = _deterministic_summary(frames, alerts, entities)

    if not frames or not use_llm or not get_api_key("groq"):
        return fallback, "fallback"

    model_id = MODEL_CONFIG["video_reasoning"]["model"]
    evidence_lines = [
        f"Frame #{f['id']} ({f['ts']}, {f['zone']}): {f['description']}"
        for f in frames[:20]
    ]
    alert_lines = [f"Alert [{a['severity']}] {a['rule']}: {a['message']}" for a in alerts[:10]]
    prompt_payload = "\n".join(evidence_lines + alert_lines)
    cache_key = make_cache_key("session_summary", model_id, prompt_payload)
    cached = get_cached_value(cache_key)
    if isinstance(cached, str) and cached.strip():
        return cached, "cache"

    try:
        reply = call_groq_chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are AeroSentinel's security analyst. Write exactly ONE concise sentence "
                        "summarising the drone monitoring session based ONLY on the provided records. "
                        "Do not invent facts or claim biometric identity."
                    ),
                },
                {"role": "user", "content": prompt_payload},
            ],
            model=model_id,
            temperature=0.0,
            max_tokens=120,
        )
        if reply:
            set_cached_value(cache_key, reply)
            return reply, "model"
    except Exception:
        pass
    return fallback, "fallback"


def _retrieve_relevant_frames(question: str, db_path: str | Path) -> list[dict[str, Any]]:
    """Retrieve relevant frames using safe parameterised queries (never model-generated SQL)."""
    q = question.strip().lower()
    frames = query_frames(db_path)
    alerts = get_all_alerts(db_path)
    if not frames:
        return []

    if any(w in q for w in ("truck", "vehicle", "car", "van", "f150")):
        return query_frames(db_path, obj_type="vehicle")
    if any(w in q for w in ("midnight", "night", "dark", "late")):
        return [f for f in frames if int(f["ts"][11:13]) >= 22 or int(f["ts"][11:13]) < 5]
    if "gate" in q:
        return query_frames(db_path, zone="gate")
    if any(w in q for w in ("alert", "loiter", "intrusion", "fire", "smoke", "battery")):
        ev_ids = {fid for a in alerts for fid in a["evidence_frame_ids"]}
        return [f for f in frames if f["id"] in ev_ids]
    if any(
        w in q
        for w in ("object", "what", "seen", "video", "detected", "who", "suspicious", "activity", "unusual", "summary")
    ):
        return [f for f in frames if f["detections"]] or frames

    tokens = [t.strip("?!.,") for t in q.split() if len(t.strip("?!.,")) > 3]
    return [
        f
        for f in frames
        if any(tok in f["description"].lower() or tok in f["zone"].lower() for tok in tokens)
    ]


def _format_grounded_fallback(matched: list[dict[str, Any]], total_frames: int) -> str:
    if not matched:
        return (
            "The stored session records do not contain matching evidence to answer that question "
            f"(searched {total_frames} frames)."
        )
    lines = []
    for f in matched[:8]:
        det_labels = ", ".join(
            f"{d['color']} {d['model'] if d['model'] != 'unknown' else d['subtype']} ({d['action']})".replace("unknown ", "")
            for d in f["detections"]
        ) or "no objects detected"
        lines.append(f"- **Frame #{f['id']}** (`{f['ts']}`, `{f['zone']}`): {f['description']} — [{det_labels}]")
    return "Based on stored SQLite records:\n" + "\n".join(lines)


def _summarize_frame_detections(detections: list[dict[str, Any]]) -> str:
    """Compact detection counts per frame to avoid blowing LLM token/TPM limits."""
    if not detections:
        return "none"
    counts: dict[str, int] = {}
    for d in detections:
        name = d["model"] if d["model"] != "unknown" else d["subtype"]
        prefix = f"{d['color']} " if d["color"] != "unknown" else ""
        key = f"{prefix}{name} ({d['action']})"
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(f"{n}x {label}" if n > 1 else label for label, n in counts.items())


def answer_question(
    question: str,
    db_path: str | Path,
    use_llm: bool = True,
) -> tuple[str, str]:
    """Answer a follow-up question strictly from retrieved SQLite rows, citing Frame #IDs."""
    if not question.strip():
        return "Enter a question about the recorded frames, objects, zones, or alerts.", "fallback"

    all_frames = query_frames(db_path)
    if not all_frames:
        return "No frames are stored in the current session database.", "fallback"

    matched = _retrieve_relevant_frames(question, db_path)
    fallback_answer = _format_grounded_fallback(matched, len(all_frames))

    if not matched or not use_llm or not get_api_key("groq"):
        return fallback_answer, "fallback"

    alerts = get_all_alerts(db_path)
    entities = get_all_entities(db_path)
    model_id = MODEL_CONFIG["video_reasoning"]["model"]
    evidence_lines = [
        f"Frame #{f['id']} | ts={f['ts']} | zone={f['zone']} | battery={f['battery_pct']}% | "
        f"desc={f['description']} | detections={_summarize_frame_detections(f['detections'])}"
        for f in matched[:12]
    ]
    veh_count = sum(1 for e in entities if e["type"] == "vehicle")
    per_count = sum(1 for e in entities if e["type"] == "person")
    entity_summary = (
        f"Heuristic tracked entities in session: {veh_count} vehicle(s), {per_count} person track(s)."
    )
    alert_summary = (
        "Alerts raised: " + "; ".join(f"[{a['severity']}] {a['rule']}: {a['message']}" for a in alerts)
        if alerts
        else "Alerts raised: 0 (no security/safety rules triggered)."
    )
    evidence_block = "\n".join(evidence_lines) + "\n" + entity_summary + "\n" + alert_summary
    cache_key = make_cache_key("qa", model_id, f"{question.strip()}\n{evidence_block}")
    cached = get_cached_value(cache_key)
    if isinstance(cached, str) and cached.strip():
        return cached, "cache"

    try:
        reply = call_groq_chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are AeroSentinel's security analyst. Answer the user's question using ONLY "
                        "the provided SQLite frame records, tracked entity summary, and alert summary. "
                        "IMPORTANT: Consecutive frames often show the SAME vehicles or people—do NOT multiply "
                        "per-frame detections across frames (e.g. 3 cars seen in 15 frames is ~3 cars, NOT 45). "
                        "State both the per-frame observation and the heuristic tracked count, and always cite "
                        "relevant Frame #IDs (e.g. Frame #1). If the records cannot answer, state that clearly."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Question: {question}\n\nEvidence:\n{evidence_block}",
                },
            ],
            model=model_id,
            temperature=0.0,
            max_tokens=1024,
        )
        if reply:
            set_cached_value(cache_key, reply)
            return reply, "model"
    except Exception as exc:
        err_short = str(exc).splitlines()[0][:140]
        return f"_Note: LLM unavailable ({err_short}). Showing SQLite evidence:_\n\n{fallback_answer}", "fallback"
    return fallback_answer, "fallback"
