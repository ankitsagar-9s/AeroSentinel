"""Offline tests for Phase 3 LLM integration, caching, retry/fallback, and grounded Q&A."""

from __future__ import annotations

import json
from pathlib import Path

from core import analyzer, llm
from core.pipeline import process_frames
from core.qa import answer_question, generate_session_summary


def test_analyzer_retry_then_cache_and_fallback(monkeypatch, tmp_path: Path) -> None:
    cache_file = tmp_path / "llm_cache.json"
    monkeypatch.setattr(llm, "CACHE_FILE", cache_file)
    monkeypatch.setattr(analyzer, "get_api_key", lambda _p: "dummy-key")

    calls = {"count": 0}

    def fake_groq(messages, model, temperature=0.0, max_tokens=300):
        calls["count"] += 1
        if calls["count"] == 1:
            return "not valid json"
        return json.dumps(
            {
                "detections": [
                    {
                        "type": "vehicle",
                        "subtype": "truck",
                        "color": "blue",
                        "model": "Ford F150",
                        "action": "entering",
                    }
                ]
            }
        )

    monkeypatch.setattr(analyzer, "call_groq_chat", fake_groq)

    # First call: 1 invalid JSON -> 1 correction retry -> succeeds with provenance 'model'
    res1, src1 = analyzer.analyze_frame_description("Blue Ford F150 entering gate", use_llm=True)
    assert src1 == "model"
    assert calls["count"] == 2
    assert res1["detections"][0]["model"] == "Ford F150"

    # Second call with same description: hits cache without calling Groq
    res2, src2 = analyzer.analyze_frame_description("Blue Ford F150 entering gate", use_llm=True)
    assert src2 == "cache"
    assert calls["count"] == 2
    assert res2 == res1


def test_analyzer_falls_back_when_retry_also_fails(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(llm, "CACHE_FILE", tmp_path / "llm_cache.json")
    monkeypatch.setattr(analyzer, "get_api_key", lambda _p: "dummy-key")
    monkeypatch.setattr(analyzer, "call_groq_chat", lambda **_kw: "{bad json")

    res, src = analyzer.analyze_frame_description("Blue Ford F150 spotted at garage", use_llm=True)
    assert src == "fallback"
    assert res["detections"][0]["model"] == "Ford F150"


def test_qa_summary_and_grounded_answers_offline(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(llm, "CACHE_FILE", tmp_path / "llm_cache.json")
    db_path = tmp_path / "qa.db"
    frames = [
        {
            "ts": "2026-12-03T12:00:00",
            "zone": "garage",
            "lat": 18.5206,
            "lon": 73.8569,
            "altitude_m": 15,
            "battery_pct": 88,
            "description": "Blue Ford F150 spotted at garage",
        },
        {
            "ts": "2026-12-04T00:01:00",
            "zone": "main gate",
            "lat": 18.5201,
            "lon": 73.8564,
            "altitude_m": 14,
            "battery_pct": 76,
            "description": "A person in a dark hoodie standing at the gate",
        },
    ]
    process_frames(frames, db_path)

    summary, s_src = generate_session_summary(db_path, use_llm=False)
    assert s_src == "fallback"
    assert "2 simulated frames" in summary

    ans_truck, a_src = answer_question("Were there any trucks?", db_path, use_llm=False)
    assert a_src == "fallback"
    assert "Frame #1" in ans_truck
    assert "Ford F150" in ans_truck

    ans_missing, _ = answer_question("Were there any helicopters?", db_path, use_llm=False)
    assert "do not contain matching evidence" in ans_missing
