"""Deterministic alert rules, cooldown de-duplication, and evidence linking."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import sqlite3

from config import ALERT_THRESHOLDS, MODEL_CONFIG, get_api_key
from core.advisor import generate_recommendation
from core.db import get_all_alerts, insert_alert, query_frames
from core.ingest import FrameRecord
from core.llm import (
    call_groq_chat,
    extract_json_object,
    get_cached_value,
    make_cache_key,
    set_cached_value,
)
from core.memory import TrackedEntity


@dataclass
class AlertCandidate:
    rule: str
    severity: str
    entity_id: int | None
    cooldown_key: str
    message: str
    evidence_frame_ids: list[int]


def is_in_night_presence_window(dt: datetime) -> bool:
    """00:00 inclusive to 05:00 exclusive."""
    start_h = ALERT_THRESHOLDS["night_presence_start_hour"]
    end_h = ALERT_THRESHOLDS["night_presence_end_hour"]
    return start_h <= dt.hour < end_h


def is_in_loitering_night_window(dt: datetime) -> bool:
    """22:00 inclusive to 05:00 exclusive (crosses midnight)."""
    start_h = ALERT_THRESHOLDS["loitering_night_start_hour"]
    end_h = ALERT_THRESHOLDS["loitering_night_end_hour"]
    return dt.hour >= start_h or dt.hour < end_h


def is_gate_zone(zone: str) -> bool:
    return ALERT_THRESHOLDS["gate_keyword"] in zone.lower()


class RuleEngine:
    """Evaluates deterministic security and safety rules with cooldown and de-duplication."""

    def __init__(self) -> None:
        self.cooldown_seconds: int = ALERT_THRESHOLDS["alert_cooldown_seconds"]
        self.last_alert_times: dict[tuple[str, str], datetime] = {}
        self.battery_alert_active: bool = False

    def _can_emit(self, rule: str, cooldown_key: str, dt: datetime) -> bool:
        last_dt = self.last_alert_times.get((rule, cooldown_key))
        if last_dt is None:
            return True
        return (dt - last_dt).total_seconds() >= self.cooldown_seconds

    def _mark_emitted(self, rule: str, cooldown_key: str, dt: datetime) -> None:
        self.last_alert_times[(rule, cooldown_key)] = dt

    def evaluate_frame(
        self,
        conn: sqlite3.Connection,
        frame: FrameRecord,
        frame_id: int,
        detections_with_entities: list[tuple[dict[str, str], TrackedEntity | None]],
    ) -> list[int]:
        """Evaluate all rules for a frame and persist triggered alerts. Returns created alert IDs."""
        candidates: list[AlertCandidate] = []
        time_str = frame.ts[11:16] if len(frame.ts) >= 16 else frame.ts

        # 1. Drone safety (per-flight de-duplication, resets only at >= 80% battery)
        if frame.battery_pct >= ALERT_THRESHOLDS["battery_recovery_threshold_pct"]:
            self.battery_alert_active = False

        if frame.battery_pct < ALERT_THRESHOLDS["battery_low_threshold_pct"]:
            if not self.battery_alert_active:
                self.battery_alert_active = True
                candidates.append(
                    AlertCandidate(
                        rule="Drone safety",
                        severity="Warning",
                        entity_id=None,
                        cooldown_key="session:drone_battery",
                        message=f"Drone battery low ({frame.battery_pct:.0f}%) at {frame.zone}, {time_str}.",
                        evidence_frame_ids=[frame_id],
                    )
                )

        # 2. Detection-level rules
        for det, entity in detections_with_entities:
            det_type = det["type"]
            action = det["action"]
            entity_id = entity.id if entity is not None else None
            entity_key = f"entity:{entity_id}" if entity_id is not None else f"zone:{frame.zone.lower()}"

            # Fire or smoke (Critical, any time)
            if det_type == "hazard" and det["subtype"].lower() in ("fire", "smoke"):
                candidates.append(
                    AlertCandidate(
                        rule="Fire or smoke",
                        severity="Critical",
                        entity_id=entity_id,
                        cooldown_key=f"hazard:{det['subtype'].lower()}:{frame.zone.lower()}",
                        message=f"{det['subtype'].capitalize()} detected at {frame.zone}, {time_str}.",
                        evidence_frame_ids=[frame_id],
                    )
                )

            # Intrusion (Critical: climbing or forcing entry)
            if det_type == "person" and action in ("climbing", "forcing"):
                candidates.append(
                    AlertCandidate(
                        rule="Intrusion",
                        severity="Critical",
                        entity_id=entity_id,
                        cooldown_key=entity_key,
                        message=f"Intrusion ({action}) detected at {frame.zone}, {time_str}.",
                        evidence_frame_ids=list(entity.frame_ids) if entity else [frame_id],
                    )
                )

            # Night presence (Medium: person at gate 00:00-05:00)
            if det_type == "person" and is_gate_zone(frame.zone) and is_in_night_presence_window(frame.dt):
                candidates.append(
                    AlertCandidate(
                        rule="Night presence",
                        severity="Medium",
                        entity_id=entity_id,
                        cooldown_key=entity_key,
                        message=f"Person detected at {frame.zone}, {time_str}.",
                        evidence_frame_ids=[frame_id],
                    )
                )

            # Loitering (High: same person, same zone, >= 2 min during 22:00-05:00)
            if det_type == "person" and entity is not None and is_in_loitering_night_window(frame.dt):
                dwell_seconds = (entity.last_seen - entity.first_seen).total_seconds()
                if dwell_seconds >= ALERT_THRESHOLDS["loitering_min_dwell_seconds"]:
                    candidates.append(
                        AlertCandidate(
                            rule="Loitering",
                            severity="High",
                            entity_id=entity.id,
                            cooldown_key=f"entity:{entity.id}",
                            message=f"Person loitering at {frame.zone}, {time_str}.",
                            evidence_frame_ids=list(entity.frame_ids),
                        )
                    )

            # Repeat vehicle (Info: 2nd+ entering on same calendar date)
            if det_type == "vehicle" and action == "entering" and entity is not None:
                date_key = frame.dt.date().isoformat()
                day_visits = entity.visits_by_date.get(date_key, 0)
                if day_visits >= ALERT_THRESHOLDS["repeat_vehicle_min_visits"]:
                    candidates.append(
                        AlertCandidate(
                            rule="Repeat vehicle",
                            severity="Info",
                            entity_id=entity.id,
                            cooldown_key=f"entity:{entity.id}",
                            message=f"Repeat entry ({entity.label}) at {frame.zone}, {time_str}.",
                            evidence_frame_ids=list(entity.frame_ids),
                        )
                    )

        created_ids: list[int] = []
        for cand in candidates:
            if cand.rule != "Drone safety" and not self._can_emit(cand.rule, cand.cooldown_key, frame.dt):
                continue
            if cand.rule != "Drone safety":
                self._mark_emitted(cand.rule, cand.cooldown_key, frame.dt)
            recommendation = generate_recommendation(
                rule=cand.rule,
                message=cand.message,
                zone=frame.zone,
                ts=frame.ts,
            )
            alert_id = insert_alert(
                conn=conn,
                ts=frame.ts,
                rule=cand.rule,
                entity_id=cand.entity_id,
                severity=cand.severity,
                message=cand.message,
                recommendation=recommendation,
                evidence_frame_ids=cand.evidence_frame_ids,
            )
            created_ids.append(alert_id)
        return created_ids


AI_ALERT_PROMPT = """You are AeroSentinel's security alert analyst. Review the chronological drone frames and already-raised deterministic alerts.
Identify any ADDITIONAL genuine security/safety anomalies based on zone sensitivity (e.g. restricted gate, aircraft hangar, perimeter at night), unusual movement patterns, or escalating risk that deterministic rules did not already flag.
Return ONLY valid JSON:
{
  "alerts": [
    {
      "rule": "<short rule/pattern name, e.g. Restricted Zone Access, Suspicious Perimeter Activity>",
      "severity": "Critical|High|Medium|Warning|Info",
      "ts": "<ISO timestamp of primary frame>",
      "message": "<concise 1-sentence alert message>",
      "recommendation": "<concise actionable recommendation>",
      "evidence_frame_ids": [1, 2]
    }
  ]
}
If no additional alerts are warranted (e.g. normal daytime traffic or already covered), return {"alerts": []}."""


def assess_contextual_alerts_with_llm(db_path: str | object) -> list[int]:
    """Use Groq reasoning (with caching) to flag contextual/zone-sensitivity anomalies."""
    if not get_api_key("groq"):
        return []

    frames = query_frames(db_path)
    if not frames:
        return []

    existing_alerts = get_all_alerts(db_path)
    existing_ev = {fid for a in existing_alerts for fid in a["evidence_frame_ids"]}

    frame_summary = "\n".join(
        f"Frame #{f['id']} | ts={f['ts']} | zone={f['zone']} | bat={f['battery_pct']}% | "
        f"desc={f['description']} | dets={[(d['type'], d['subtype'], d['action']) for d in f['detections']]}"
        for f in frames[:25]
    )
    existing_summary = (
        "\n".join(f"Existing Alert: [{a['severity']}] {a['rule']} frames={a['evidence_frame_ids']}" for a in existing_alerts)
        or "None"
    )
    payload_str = f"Frames:\n{frame_summary}\n\nAlready Raised Deterministic Alerts:\n{existing_summary}"
    model_id = MODEL_CONFIG["video_reasoning"]["model"]
    cache_key = make_cache_key("ai_alerts", model_id, payload_str)

    parsed_alerts: list[dict] | None = None
    cached = get_cached_value(cache_key)
    if isinstance(cached, dict) and isinstance(cached.get("alerts"), list):
        parsed_alerts = cached["alerts"]
    else:
        try:
            raw = call_groq_chat(
                messages=[
                    {"role": "system", "content": AI_ALERT_PROMPT},
                    {"role": "user", "content": payload_str},
                ],
                model=model_id,
                temperature=0.0,
                max_tokens=1024,
            )
            obj = extract_json_object(raw)
            if isinstance(obj, dict) and isinstance(obj.get("alerts"), list):
                parsed_alerts = obj["alerts"]
                set_cached_value(cache_key, {"alerts": parsed_alerts})
        except Exception:
            return []

    if not parsed_alerts:
        return []

    valid_frame_ids = {f["id"] for f in frames}
    frame_ts_map = {f["id"]: f["ts"] for f in frames}
    allowed_sev = {"Critical", "High", "Medium", "Warning", "Info"}
    created: list[int] = []

    from core.db import get_connection

    with get_connection(db_path) as conn:
        for al in parsed_alerts:
            if not isinstance(al, dict):
                continue
            ev_ids = [int(fid) for fid in al.get("evidence_frame_ids", []) if int(fid) in valid_frame_ids]
            if not ev_ids:
                continue
            # Skip if all evidence frames are already covered by an existing alert
            if set(ev_ids).issubset(existing_ev):
                continue
            sev = str(al.get("severity", "Medium")).strip().capitalize()
            if sev not in allowed_sev:
                sev = "Medium"
            rule_name = f"AI: {str(al.get('rule', 'Contextual Anomaly')).strip()}"
            ts = str(al.get("ts") or frame_ts_map[ev_ids[0]])
            msg = str(al.get("message") or "Unusual activity detected by AI analyst.").strip()
            rec = str(al.get("recommendation") or "Inspect the linked evidence frames immediately.").strip()
            aid = insert_alert(
                conn=conn,
                ts=ts,
                rule=rule_name,
                entity_id=None,
                severity=sev,
                message=msg,
                recommendation=rec,
                evidence_frame_ids=ev_ids,
            )
            created.append(aid)
            existing_ev.update(ev_ids)
        conn.commit()
    return created
