"""Gemini Vision analysis for sampled video frames with caching and fallback."""

from __future__ import annotations

from datetime import datetime, timedelta
import hashlib
from pathlib import Path
import tempfile
from typing import Any

import cv2

from config import MODEL_CONFIG, VIDEO_CONFIG, get_api_key
from core.analyzer import keyword_analyze, validate_detection_payload
from core.ingest import FrameRecord
from core.llm import (
    extract_json_object,
    get_cached_value,
    retry_with_backoff,
    set_cached_value,
)

VISION_PROMPT = """Describe this drone security camera frame concisely in one sentence, infer the scene zone, and extract structured detections.
Return ONLY valid JSON with this exact structure:
{
  "description": "<one-sentence objective description of visible scene>",
  "zone": "<short scene location label, e.g. highway, main gate, driveway, perimeter, courtyard>",
  "detections": [
    {
      "type": "person|vehicle|animal|hazard",
      "subtype": "<e.g. person, truck, car, dog, fire, smoke, or unknown>",
      "color": "<visible color or clothing color, or unknown>",
      "model": "<vehicle model if clearly visible, else unknown>",
      "action": "standing|walking|entering|leaving|parked|climbing|forcing|other"
    }
  ]
}
Use "unknown" rather than guessing. Do not treat posters/photos as real people."""


def analyze_image_with_gemini(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    use_llm: bool = True,
) -> tuple[str, dict[str, list[dict[str, str]]], str, str]:
    """Analyse an image frame with Gemini Vision, returning (description, payload, provenance, inferred_zone)."""
    img_hash = hashlib.sha256(image_bytes).hexdigest()
    model_id = MODEL_CONFIG["video_vision"]["model"]
    cache_key = f"vision_v2:{model_id}:{img_hash}"
    cached = get_cached_value(cache_key)
    if isinstance(cached, dict) and "description" in cached and "detections" in cached:
        try:
            validated = validate_detection_payload({"detections": cached["detections"]})
            inferred_zone = str(cached.get("zone") or VIDEO_CONFIG["default_zone"]).strip()
            return str(cached["description"]), validated, "cache", inferred_zone
        except Exception:
            pass

    api_key = get_api_key("google")
    if not use_llm or not api_key:
        fallback_desc = "Sampled video frame (vision API unavailable; no detections extracted offline)."
        return fallback_desc, {"detections": []}, "fallback", VIDEO_CONFIG["default_zone"]

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)

        def _call(prompt_text: str) -> str:
            resp = client.models.generate_content(
                model=model_id,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt_text,
                ],
            )
            return (resp.text or "").strip()

        raw_text = retry_with_backoff(lambda: _call(VISION_PROMPT), max_attempts=3, base_delay_sec=1.0)
        for attempt in range(2):
            try:
                parsed: dict[str, Any] = extract_json_object(raw_text)
                desc = str(parsed.get("description") or "Sampled video frame").strip()
                inferred_zone = str(parsed.get("zone") or VIDEO_CONFIG["default_zone"]).strip()
                validated = validate_detection_payload({"detections": parsed.get("detections", [])})
                set_cached_value(
                    cache_key,
                    {
                        "description": desc,
                        "zone": inferred_zone,
                        "detections": validated["detections"],
                    },
                )
                return desc, validated, "model", inferred_zone
            except Exception as exc:
                if attempt == 0:
                    raw_text = retry_with_backoff(
                        lambda: _call(
                            f"{VISION_PROMPT}\nYour previous output failed validation ({exc}). Return ONLY valid JSON."
                        ),
                        max_attempts=2,
                        base_delay_sec=1.0,
                    )
                else:
                    raise
    except Exception as exc:
        err_short = str(exc).splitlines()[0][:140]
        fallback_desc = f"Sampled video frame (vision fallback: {err_short})."
        return fallback_desc, {"detections": []}, "fallback", VIDEO_CONFIG["default_zone"]


def extract_sampled_frames(
    video_bytes: bytes,
    filename: str,
    sample_interval_sec: float | None = None,
    max_frames: int | None = None,
    base_ts: datetime | None = None,
    zone: str | None = None,
) -> list[dict[str, Any]]:
    """Validate an MP4 clip, sample frames via OpenCV, and return frame dicts with simulated telemetry."""
    if not filename.lower().endswith(".mp4"):
        raise ValueError("Unsupported file type. Please upload an .mp4 video clip.")
    max_bytes = VIDEO_CONFIG["max_file_size_mb"] * 1024 * 1024
    if len(video_bytes) == 0 or len(video_bytes) > max_bytes:
        raise ValueError(
            f"Video size must be between 1 byte and {VIDEO_CONFIG['max_file_size_mb']} MB."
        )

    interval = sample_interval_sec or VIDEO_CONFIG["sample_interval_seconds"]
    limit = max_frames or VIDEO_CONFIG["max_sampled_frames"]
    start_dt = base_ts or datetime.now().replace(microsecond=0)
    zone_label = zone or VIDEO_CONFIG["default_zone"]

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    sampled: list[dict[str, Any]] = []
    cap = cv2.VideoCapture(str(tmp_path))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open MP4 video stream. Ensure the file is a valid MP4.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 24.0
        step_frames = max(1, int(round(fps * interval)))
        frame_idx = 0

        while len(sampled) < limit:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % step_frames == 0:
                ok, buf = cv2.imencode(".jpg", frame)
                if ok:
                    offset_sec = round(frame_idx / fps, 2)
                    ts_iso = (start_dt + timedelta(seconds=offset_sec)).isoformat(timespec="seconds")
                    sampled.append(
                        {
                            "ts": ts_iso,
                            "zone": zone_label,
                            "lat": VIDEO_CONFIG["default_lat"],
                            "lon": VIDEO_CONFIG["default_lon"],
                            "altitude_m": VIDEO_CONFIG["default_altitude_m"],
                            "battery_pct": max(
                                10.0,
                                VIDEO_CONFIG["default_battery_pct"] - len(sampled) * 1.5,
                            ),
                            "offset_sec": offset_sec,
                            "image_bytes": buf.tobytes(),
                        }
                    )
            frame_idx += 1
    finally:
        cap.release()
        tmp_path.unlink(missing_ok=True)

    if not sampled:
        raise ValueError("No readable video frames could be extracted from the MP4 clip.")
    return sampled


def process_video_bytes(
    video_bytes: bytes,
    filename: str,
    db_path: str | Path,
    sample_interval_sec: float | None = None,
    zone: str | None = None,
    use_llm: bool = True,
    memory: Any = None,
    rule_engine: Any = None,
) -> dict[str, Any]:
    """Sample MP4 frames, analyse with Gemini Vision (cached/fallback), and run shared pipeline."""
    from core.pipeline import process_frames

    extracted = extract_sampled_frames(
        video_bytes=video_bytes,
        filename=filename,
        sample_interval_sec=sample_interval_sec,
        zone=zone,
    )

    vision_results: dict[str, tuple[dict[str, list[dict[str, str]]], str]] = {}
    raw_frames: list[dict[str, Any]] = []

    for item in extracted:
        desc, payload, src, inferred_zone = analyze_image_with_gemini(
            item["image_bytes"],
            mime_type="image/jpeg",
            use_llm=use_llm,
        )
        effective_zone = zone.strip() if zone and zone.strip() else inferred_zone
        tagged_desc = f"[Video +{item['offset_sec']:.1f}s | simulated telemetry] {desc}"
        vision_results[tagged_desc] = (payload, src)
        raw_frames.append(
            {
                "ts": item["ts"],
                "zone": effective_zone,
                "lat": item["lat"],
                "lon": item["lon"],
                "altitude_m": item["altitude_m"],
                "battery_pct": item["battery_pct"],
                "description": tagged_desc,
            }
        )

    def _vision_analyzer(frame: FrameRecord) -> tuple[dict[str, list[dict[str, str]]], str]:
        return vision_results[frame.description]

    return process_frames(
        raw_frames=raw_frames,
        db_path=db_path,
        analyzer_fn=_vision_analyzer,
        memory=memory,
        rule_engine=rule_engine,
    )
