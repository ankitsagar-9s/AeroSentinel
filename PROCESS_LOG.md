# AeroSentinel — Process Log

This log records all engineering phases, prompts/tasks, files changed, commands/tests actually run, issues encountered, and resolutions.

---

## 2026-12-03 — Phase 1: Core System (No LLM)

- **Task:** Initialize project scaffold, configuration, SQLite schema/queries, ingestion/validation, deterministic keyword analyzer, heuristic context memory, deterministic alert rules, 7 required test scenarios, and offline `pytest` suite.
- **Environment check:** System `python` alias returned `Access is denied`; located `C:\Users\ankit\AppData\Local\Programs\Python\Python313\python.exe` (Python 3.13.1). Created local `.venv` and installed `requirements.txt` (Streamlit, Pandas, Plotly, python-dotenv, opencv-python-headless, groq, google-genai, pytest).
- **Files created:** `.gitignore`, `.env.example`, `requirements.txt`, `config.py`, `core/__init__.py`, `core/ingest.py`, `core/db.py`, `core/analyzer.py`, `core/memory.py`, `core/advisor.py`, `core/rules.py`, `core/pipeline.py`, 8 scenarios in `data/scenarios/` (`normal_day.json`, `repeat_vehicle.json`, `night_loitering.json`, `intrusion.json`, `fire.json`, `low_battery.json`, `tricky_wording.json`, `sample_demo.json`), `tests/conftest.py`, `tests/test_core.py`.
- **Commands/tests run:** `.\.venv\Scripts\python.exe -m pytest -v` -> **17 passed in 2.08s** (offline, no network).
- **Issues & resolutions:** Initial `pytest.exe` call lacked project root on `sys.path`; added `tests/conftest.py` to insert project root cleanly.

---

## 2026-12-03 — Phase 2: Dashboard (Streamlit)

- **Task:** Build dark security-operations dashboard in `app.py` with per-session SQLite isolation, Overview, Input/Monitor (with frame-by-frame simulated replay), Event Logs, Alert Centre (with evidence frame inspection), Frame Explorer/Search, Plotly Telemetry, AI Analyst placeholder (template summary + grounded search fallback), and Try It custom frame tester.
- **Files created:** `.streamlit/config.toml`, `app.py`.
- **Commands/tests run:** `.\.venv\Scripts\python.exe -m pytest tests/test_core.py -v` -> **17 passed in 1.74s**; `.\.venv\Scripts\python.exe -c "import app; print('app.py imported OK')"` -> exited 0 (`app.py imported OK`).
- **Issues & resolutions:** `streamlit run` in sandbox hit `PermissionError` on `C:\Users\ankit\.streamlit\credentials.toml` (outside workspace), and `AppTest` hung in sandbox. Verified `app.py` import/execution directly and kept `tests/` fast and deterministic. Deployment to Streamlit Community Cloud requires pushing to GitHub and connecting the repo in Streamlit Cloud.

---

## 2026-12-03 — Phase 3: LLM Integration & Grounded Q&A

- **Task:** Add Groq text analysis/reasoning (`openai/gpt-oss-20b`), Gemini vision helper (`gemini-2.5-flash-lite`), persistent JSON cache (`data/cache/`), schema validation with 1 correction retry + deterministic fallback, bounded exponential backoff, provenance indicators (`model`/`cache`/`fallback`), LLM-assisted alert recommendations with template fallback, and evidence-grounded session summary + Q&A (`core/qa.py`).
- **Files created/updated:** `core/llm.py`, `core/analyzer.py`, `core/advisor.py`, `core/rules.py`, `core/pipeline.py`, `core/qa.py`, `core/vision.py`, `app.py`, `tests/test_llm_and_qa.py`.
- **Commands/tests run:** `.\.venv\Scripts\python.exe -m pytest -v` -> **20 passed in 1.69s** (offline, mocked LLM retry/cache/fallback + Q&A).
- **Issues & resolutions:** Fixed `CACHE_FILE` default-arg binding in `core/llm.py` so tests can monkeypatch `CACHE_FILE` cleanly.

---

## 2026-12-03 — Phase 4: Experiment & Evaluation

- **Task:** Create 22 labelled evaluation cases (`eval/cases.json`) and evaluation harness (`eval/run_eval.py`) comparing Mode A (keyword + rules), Mode B (LLM analyzer + rules), and Mode C (LLM alert decisions, experimental only), recording real observed metrics without fabrication.
- **Files created/updated:** `eval/cases.json`, `eval/run_eval.py`, `eval/results.json`, `core/db.py`.
- **Commands/tests run:** `.\.venv\Scripts\python.exe eval\run_eval.py` -> Mode A: 22 cases, 0 missed types, 0 false types, 0 missed alerts, 0 false alarms, avg 21.98 ms. Modes B & C skipped (`GROQ_API_KEY not configured`).
- **Issues & resolutions:** `TemporaryDirectory` cleanup on Windows hit `WinError 32` because `sqlite3.Connection` context manager did not close connections; wrapped `get_connection` with `@contextmanager` + `conn.close()` in `finally`.

---

## 2026-12-03 — Phase 5: Video Input Pipeline

- **Task:** Implement MP4 validation and OpenCV frame sampling (`extract_sampled_frames`) in `core/vision.py`, wire `Upload video (MP4)` in `app.py` into the shared `process_frames` pipeline with simulated/default telemetry labelling, and add offline video pipeline tests (`tests/test_video.py`).
- **Files created/updated:** `core/vision.py`, `app.py`, `tests/test_video.py`.
- **Commands/tests run:** `.\.venv\Scripts\python.exe -m pytest -v` -> **22 passed in 2.14s** (offline).

---

## 2026-12-03 — Phase 6: Polish, Verify & Documentation

- **Task:** Finalize `README.md`, `REPORT_NOTES.md`, verify absence of secrets/API keys, and run final `pytest` and `eval/run_eval.py` checks.
- **Files created/updated:** `README.md`, `REPORT_NOTES.md`, `PROCESS_LOG.md`.
- **Commands/tests run:** `.\.venv\Scripts\python.exe -m pytest -v` -> 22 passed in 1.81s; `.\.venv\Scripts\python.exe eval\run_eval.py` -> Mode A 22/22 passed (avg 19.52 ms).

---

## 2026-12-03 — Live Video Fix: `gemini-2.5-flash-lite` -> `gemini-3.5-flash-lite`

- **Issue:** Uploaded MP4 (`139650-773417986_medium.mp4`) fell back to 0 detections because Google Gemini API returned `404 NOT_FOUND` for `gemini-2.5-flash-lite` ("This model models/gemini-2.5-flash-lite is no longer available to new users. Please update your code to use models/gemini-3.5-flash-lite").
- **Resolution:** Updated `config.py`, `.env.example`, `.env`, and `REPORT_NOTES.md` to `gemini-3.5-flash-lite`, and surfaced concise error reasons in `core/vision.py` fallback descriptions.

---

## 2026-12-04 — Groq `openai/gpt-oss-20b` Empty-Content Fix

- **Issue:** `AI Analyst` (`generate_session_summary` and `answer_question`) fell back to `fallback` because `openai/gpt-oss-20b` is a reasoning model and exhausted `max_tokens=120..300` on internal reasoning tokens, returning `content=""`.
- **Resolution:** Updated `call_groq_chat` in `core/llm.py` to enforce `max_tokens >= 1024` and `reasoning_effort="low"` for `gpt-oss` models, and raise on empty content. Verified live `model` responses for both session summary and grounded Q&A.

---

## 2026-12-04 — Fix 1-Frame Scenario Replay Slider Crash (`fire` / `intrusion`)

- **Issue:** Selecting a 1-frame scenario (`fire`, `intrusion`) raised `StreamlitInvalidMinMaxError` because `b4.slider("Frame", 0, max_idx, idx)` received `min_value=0, max_value=0`.
- **Resolution:** Guarded the slider in `app.py` with `if max_idx > 0:` and displayed `Frame 1 of 1` for single-frame scenarios.
