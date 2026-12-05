"""Evaluation harness comparing Mode A (keyword+rules), Mode B (LLM+rules), and Mode C (LLM-direct)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import MODEL_CONFIG, get_api_key
from core.analyzer import analyze_frame_description, keyword_analyze
from core.db import get_all_alerts, query_frames
from core.llm import call_groq_chat, extract_json_object
from core.pipeline import process_frames


def _eval_mode_with_rules(cases: list[dict], use_llm: bool) -> dict:
    missed_alerts = 0
    false_alarms = 0
    missed_types = 0
    false_types = 0
    latencies_ms: list[float] = []
    sources: dict[str, int] = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, case in enumerate(cases):
            db_path = Path(tmpdir) / f"case_{i}.db"
            t0 = time.perf_counter()

            def _analyzer(frame):
                if not use_llm:
                    return keyword_analyze(frame.description), "fallback"
                return analyze_frame_description(frame.description, use_llm=True)

            process_frames([case["frame"]], db_path, analyzer_fn=_analyzer)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            rows = query_frames(db_path)
            src = rows[0]["source"] if rows else "unknown"
            sources[src] = sources.get(src, 0) + 1

            actual_types = {d["type"] for r in rows for d in r["detections"]}
            exp_types = set(case["expected_types"])
            missed_types += len(exp_types - actual_types)
            false_types += len(actual_types - exp_types)

            actual_rules = {a["rule"] for a in get_all_alerts(db_path)}
            exp_rules = set(case["expected_rules"])
            missed_alerts += len(exp_rules - actual_rules)
            false_alarms += len(actual_rules - exp_rules)

    return {
        "status": "completed",
        "cases": len(cases),
        "missed_types": missed_types,
        "false_types": false_types,
        "missed_alerts": missed_alerts,
        "false_alarms": false_alarms,
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "sources": sources,
    }


def _eval_mode_c_llm_direct(cases: list[dict]) -> dict:
    """Experimental comparison only: ask LLM to decide alert rules directly."""
    if not get_api_key("groq"):
        return {"status": "skipped (GROQ_API_KEY not configured)", "cases": len(cases)}

    model_id = MODEL_CONFIG["video_reasoning"]["model"]
    missed_alerts = 0
    false_alarms = 0
    invalid_outputs = 0
    latencies_ms: list[float] = []

    for case in cases:
        t0 = time.perf_counter()
        try:
            raw = call_groq_chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Decide which security alert rules fire for this single frame. "
                            "Return ONLY JSON: {\"rules\": [\"Night presence\"|\"Intrusion\"|\"Fire or smoke\"|\"Drone safety\"]}."
                        ),
                    },
                    {"role": "user", "content": json.dumps(case["frame"])},
                ],
                model=model_id,
                temperature=0.0,
                max_tokens=100,
            )
            parsed = extract_json_object(raw)
            actual_rules = set(parsed.get("rules", []))
        except Exception:
            invalid_outputs += 1
            actual_rules = set()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        exp_rules = set(case["expected_rules"])
        missed_alerts += len(exp_rules - actual_rules)
        false_alarms += len(actual_rules - exp_rules)

    return {
        "status": "completed",
        "cases": len(cases),
        "missed_alerts": missed_alerts,
        "false_alarms": false_alarms,
        "invalid_outputs": invalid_outputs,
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
    }


def main() -> None:
    cases_path = ROOT / "eval" / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    mode_a = _eval_mode_with_rules(cases, use_llm=False)
    mode_b = (
        _eval_mode_with_rules(cases, use_llm=True)
        if get_api_key("groq")
        else {"status": "skipped (GROQ_API_KEY not configured)", "cases": len(cases)}
    )
    mode_c = _eval_mode_c_llm_direct(cases)

    summary = {"mode_a_keyword_plus_rules": mode_a, "mode_b_llm_plus_rules": mode_b, "mode_c_llm_direct": mode_c}
    (ROOT / "eval" / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
