"""Template-based and LLM-assisted alert recommendations."""

from __future__ import annotations

from config import MODEL_CONFIG, get_api_key
from core.llm import call_groq_chat, get_cached_value, make_cache_key, set_cached_value

RECOMMENDATION_TEMPLATES = {
    "Night presence": "Verify whether the person at the gate is authorised and monitor subsequent frames.",
    "Loitering": "Inspect live feed immediately and dispatch security or trigger an audio deterrent at the zone.",
    "Intrusion": "Escalate immediately to security response and lock down perimeter access points.",
    "Fire or smoke": "Trigger fire safety protocol immediately, verify source, and alert emergency services.",
    "Repeat vehicle": "Cross-check vehicle against expected visitor or delivery schedules.",
    "Drone safety": "Recall drone to dock immediately for recharging before battery reaches critical levels.",
}


def get_template_recommendation(rule: str) -> str:
    """Return a concise predefined recommendation for the given alert rule."""
    return RECOMMENDATION_TEMPLATES.get(
        rule,
        "Review the linked evidence frames and take appropriate property security action.",
    )


def generate_recommendation(
    rule: str,
    message: str,
    zone: str,
    ts: str,
    use_llm: bool = True,
) -> str:
    """Return an LLM-assisted recommendation when configured/cached, else deterministic template."""
    template = get_template_recommendation(rule)
    if not use_llm or not get_api_key("groq"):
        return template

    model_id = MODEL_CONFIG["video_reasoning"]["model"]
    cache_key = make_cache_key("advisor", model_id, f"{rule}|{message}|{zone}")
    cached = get_cached_value(cache_key)
    if isinstance(cached, str) and cached.strip():
        return cached

    try:
        reply = call_groq_chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Write ONE concise, practical property-security recommended action (max 25 words) "
                        "for the given drone alert. Do not invent facts."
                    ),
                },
                {"role": "user", "content": f"Rule: {rule}\nZone: {zone}\nTime: {ts}\nAlert: {message}"},
            ],
            model=model_id,
            temperature=0.0,
            max_tokens=80,
        )
        if reply:
            set_cached_value(cache_key, reply)
            return reply
    except Exception:
        pass
    return template
