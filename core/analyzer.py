"""Frame description analyzer: schema validation and deterministic keyword fallback."""

from __future__ import annotations

import re
from typing import Any

from config import ALLOWED_ACTIONS, ALLOWED_TYPES, MODEL_CONFIG, get_api_key
from core.llm import (
    call_groq_chat,
    extract_json_object,
    get_cached_value,
    make_cache_key,
    set_cached_value,
)


COLORS = (
    "blue",
    "red",
    "white",
    "black",
    "silver",
    "gray",
    "grey",
    "green",
    "yellow",
    "dark",
    "brown",
    "orange",
)

VEHICLE_MODELS = (
    (r"\bford\s+f-?150\b", "Ford F150"),
    (r"\btoyota\s+camry\b", "Toyota Camry"),
    (r"\bhonda\s+civic\b", "Honda Civic"),
    (r"\bchevy\s+silverado\b", "Chevy Silverado"),
    (r"\btesla\s+model\s*3\b", "Tesla Model 3"),
)

VEHICLE_SUBTYPES = (
    (r"\b(?:pickup\s+)?truck\b", "truck"),
    (r"\bsuv\b", "suv"),
    (r"\bvan\b", "van"),
    (r"\bmotorcycle\b", "motorcycle"),
    (r"\b(?:sedan|car|vehicle)\b", "car"),
)

ANIMAL_SUBTYPES = (
    (r"\bdog\b", "dog"),
    (r"\bcat\b", "cat"),
    (r"\bdeer\b", "deer"),
    (r"\bbird\b", "bird"),
    (r"\banimal\b", "animal"),
)

PERSON_KEYWORDS_RE = re.compile(
    r"\b(?:person|man|woman|someone|somebody|individual|intruder|suspect|pedestrian|guard|worker|courier|driver|figure)\b",
    re.IGNORECASE,
)

NEGATION_PERSON_RE = re.compile(
    r"\b(?:no\s+one|nobody|no\s+person|no\s+people|no\s+intruder|empty\s+gate|nothing\s+at|clear\s+of\s+people)\b",
    re.IGNORECASE,
)

DEPICTION_PERSON_RE = re.compile(
    r"\b(?:poster|photo|photograph|picture|painting|statue|sign|billboard|cutout|mannequin)\s+(?:of|showing|with)\s+(?:a\s+|an\s+|the\s+)?(?:person|man|woman|someone|figure)\b",
    re.IGNORECASE,
)


def validate_detection_payload(payload: Any) -> dict[str, list[dict[str, str]]]:
    """Validate and normalise an analyzer JSON payload against the common schema."""
    if not isinstance(payload, dict) or "detections" not in payload:
        raise ValueError("Analyzer output must be a JSON object with a 'detections' key.")
    raw_dets = payload["detections"]
    if not isinstance(raw_dets, list):
        raise ValueError("'detections' must be a list.")

    normalised: list[dict[str, str]] = []
    for idx, item in enumerate(raw_dets):
        if not isinstance(item, dict):
            raise ValueError(f"Detection {idx} must be an object.")
        det_type = str(item.get("type", "")).strip().lower()
        if det_type not in ALLOWED_TYPES:
            raise ValueError(f"Detection {idx} has invalid type '{det_type}'.")

        raw_action = item.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            raise ValueError(f"Detection {idx} missing valid 'action'.")
        action = raw_action.strip().lower()
        if action not in ALLOWED_ACTIONS:
            action = "other"

        subtype = str(item.get("subtype") or "unknown").strip() or "unknown"
        color = str(item.get("color") or "unknown").strip().lower() or "unknown"
        model = str(item.get("model") or "unknown").strip() or "unknown"

        # Normalise if an LLM places a truck model like "Ford F150" in subtype instead of model
        if det_type == "vehicle" and "f150" in subtype.lower():
            if model == "unknown":
                model = "Ford F150"
            subtype = "truck"

        normalised.append(
            {
                "type": det_type,
                "subtype": subtype,
                "color": color,
                "model": model,
                "action": action,
            }
        )
    return {"detections": normalised}


def _extract_color(text: str) -> str:
    lowered = text.lower()
    for c in COLORS:
        if re.search(rf"\b{c}\b", lowered):
            return "gray" if c == "grey" else c
    return "unknown"


def _extract_person_action(text: str) -> str:
    lowered = text.lower()
    if re.search(r"\b(?:climbing|scaling|hopping\s+over)\b", lowered):
        return "climbing"
    if re.search(
        r"\b(?:forcing|prying|breaking\s+in|tampering|unauthorized|without\s+(?:visible\s+)?authorization|restricted\s+boundary|unsecured\s+(?:side\s+)?entrance|breaching|trespassing)\b",
        lowered,
    ):
        return "forcing"
    if re.search(r"\b(?:crouching|kneeling|hiding|sitting|ducking)\b", lowered):
        return "other"
    if re.search(r"\b(?:entering|arriving|walking\s+in|coming\s+in)\b", lowered):
        return "entering"
    if re.search(r"\b(?:leaving|exiting|walking\s+away|departing)\b", lowered):
        return "leaving"
    if re.search(r"\b(?:walking|pacing|strolling|running|moving)\b", lowered):
        return "walking"
    if re.search(r"\b(?:standing|waiting|loitering|lingering|stationary)\b", lowered):
        return "standing"
    return "other"


def _extract_vehicle_action(text: str) -> str:
    lowered = text.lower()
    if re.search(r"\b(?:entering|arriving|driving\s+in|pulling\s+in)\b", lowered):
        return "entering"
    if re.search(r"\b(?:leaving|exiting|driving\s+away|pulling\s+out|departing)\b", lowered):
        return "leaving"
    if re.search(r"\b(?:parked|stopped|idling|stationary)\b", lowered):
        return "parked"
    return "other"


def keyword_analyze(description: str) -> dict[str, list[dict[str, str]]]:
    """Deterministic keyword-based analyzer with negation and depiction guards."""
    text = description.strip()
    lowered = text.lower()
    detections: list[dict[str, str]] = []

    # 1. Hazards (fire / smoke)
    if re.search(r"\b(?:fire|flames|burning)\b", lowered):
        detections.append(
            {
                "type": "hazard",
                "subtype": "fire",
                "color": "unknown",
                "model": "unknown",
                "action": "other",
            }
        )
    elif re.search(r"\bsmoke\b", lowered):
        detections.append(
            {
                "type": "hazard",
                "subtype": "smoke",
                "color": "unknown",
                "model": "unknown",
                "action": "other",
            }
        )

    # 2. Vehicles
    vehicle_subtype = None
    for pattern, stype in VEHICLE_SUBTYPES:
        if re.search(pattern, lowered):
            vehicle_subtype = stype
            break

    vehicle_model = "unknown"
    for pattern, mname in VEHICLE_MODELS:
        if re.search(pattern, lowered):
            vehicle_model = mname
            if vehicle_subtype is None and "f150" in mname.lower():
                vehicle_subtype = "truck"
            elif vehicle_subtype is None:
                vehicle_subtype = "car"
            break

    if vehicle_subtype is not None and not re.search(r"\bno\s+(?:vehicle|truck|car)\b", lowered):
        detections.append(
            {
                "type": "vehicle",
                "subtype": vehicle_subtype,
                "color": _extract_color(text),
                "model": vehicle_model,
                "action": _extract_vehicle_action(text),
            }
        )

    # 3. People (guard against negations and depictions like "poster of a man")
    cleaned_for_person = DEPICTION_PERSON_RE.sub("", text)
    if PERSON_KEYWORDS_RE.search(cleaned_for_person) and not NEGATION_PERSON_RE.search(lowered):
        detections.append(
            {
                "type": "person",
                "subtype": "person",
                "color": _extract_color(cleaned_for_person),
                "model": "unknown",
                "action": _extract_person_action(cleaned_for_person),
            }
        )

    # 4. Animals
    for pattern, animal_type in ANIMAL_SUBTYPES:
        if re.search(pattern, lowered):
            detections.append(
                {
                    "type": "animal",
                    "subtype": animal_type,
                    "color": _extract_color(text),
                    "model": "unknown",
                    "action": "other",
                }
            )
            break

    return validate_detection_payload({"detections": detections})


def format_detection_log(det: dict[str, str], zone: str, ts: str) -> str:
    """Format a detection into a readable event log line, e.g. 'Blue Ford F150 spotted at garage, 12:00.'"""
    time_part = ts[11:16] if len(ts) >= 16 else ts
    parts: list[str] = []
    if det["color"] != "unknown":
        parts.append(det["color"].capitalize())
    if det["model"] != "unknown":
        parts.append(det["model"])
    elif det["subtype"] != "unknown":
        parts.append(det["subtype"].capitalize() if not parts else det["subtype"])
    else:
        parts.append(det["type"].capitalize() if not parts else det["type"])

    subject = " ".join(parts)
    if det["action"] in ("entering", "leaving", "parked", "climbing", "forcing"):
        verb = det["action"]
        return f"{subject} {verb} at {zone}, {time_part}."
    return f"{subject} spotted at {zone}, {time_part}."


ANALYZER_SYSTEM_PROMPT = """You are a drone security frame parser. Convert a frame description into structured JSON.
Return ONLY valid JSON matching:
{"detections": [{"type": "person|vehicle|animal|hazard", "subtype": "<string or unknown>", "color": "<string or unknown>", "model": "<string or unknown>", "action": "standing|walking|entering|leaving|parked|climbing|forcing|other"}]}
Rules:
- Use "unknown" rather than guessing.
- Never treat negated presence ("no one", "nobody", "empty") or depictions ("poster of a man", "photo") as real detections; return {"detections": []}.
- Map climbing a fence/wall to "climbing".
- Map forcing entry, unauthorized access, crossing a restricted boundary, or entering through an unsecured entrance without authorization to "forcing".
- Map other actions outside the enum (e.g. "crouching", "looking", "inspecting") to "other"."""


def analyze_frame_description(
    description: str,
    use_llm: bool = True,
) -> tuple[dict[str, list[dict[str, str]]], str]:
    """Analyse a frame description using cache -> Groq LLM (1 retry) -> keyword fallback."""
    model_id = MODEL_CONFIG["text_mode"]["model"]
    cache_key = make_cache_key("text_analyze", model_id, description.strip())
    cached = get_cached_value(cache_key)
    if isinstance(cached, dict):
        try:
            return validate_detection_payload(cached), "cache"
        except ValueError:
            pass

    if not use_llm or not get_api_key("groq"):
        return keyword_analyze(description), "fallback"

    messages = [
        {"role": "system", "content": ANALYZER_SYSTEM_PROMPT},
        {"role": "user", "content": f"Frame description: {description}"},
    ]
    try:
        raw_reply = call_groq_chat(messages=messages, model=model_id, temperature=0.0, max_tokens=300)
        for attempt in range(2):
            try:
                parsed = extract_json_object(raw_reply)
                validated = validate_detection_payload(parsed)
                set_cached_value(cache_key, validated)
                return validated, "model"
            except Exception as exc:
                if attempt == 0:
                    retry_messages = messages + [
                        {"role": "assistant", "content": raw_reply},
                        {
                            "role": "user",
                            "content": f"Invalid JSON/schema ({exc}). Return ONLY valid JSON matching the schema.",
                        },
                    ]
                    raw_reply = call_groq_chat(
                        messages=retry_messages,
                        model=model_id,
                        temperature=0.0,
                        max_tokens=300,
                    )
                else:
                    raise
    except Exception:
        pass
    return keyword_analyze(description), "fallback"
