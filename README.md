# AeroSentinel — Drone Security Analyst Agent

A working prototype of a **Drone Security Analyst Agent** for docked property monitoring. AeroSentinel ingests simulated drone telemetry and frame descriptions (or sampled MP4 video frames), extracts structured detections, maintains lightweight heuristic continuity for vehicles and people, raises deterministic security/safety alerts with evidence and recommendations, indexes every frame in SQLite, and provides a dark security-operations Streamlit dashboard with search, telemetry charts, and evidence-grounded Q&A.

> **Note:** Works completely offline without API keys using the deterministic keyword analyzer, cached outputs, and bundled scenarios.

---

## Architecture

```text
Input (Text+Telemetry JSON or MP4 Video)
  └─> Ingestion & Validation (core/ingest.py, core/vision.py)
        └─> Analyzer: Cache -> Groq LLM / Gemini Vision -> Keyword Fallback (core/analyzer.py)
              └─> Heuristic Context Memory: Vehicles & Person Tracks (core/memory.py)
                    └─> Deterministic Rule Engine + Cooldowns (core/rules.py, core/advisor.py)
                          └─> Per-Session SQLite Storage & Indexes (core/db.py)
                                └─> Streamlit Ops Dashboard + Grounded Q&A (app.py, core/qa.py)
```

---

## Quick Start

1. **Create virtual environment & install dependencies**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Optional: Configure API keys**
   Copy `.env.example` to `.env` and add `GROQ_API_KEY` and/or `GEMINI_API_KEY`.
   Never commit `.env` or `.streamlit/secrets.toml`.

3. **Run automated tests (offline)**
   ```powershell
   python -m pytest -v
   ```

4. **Run the evaluation harness**
   ```powershell
   python eval\run_eval.py
   ```

5. **Launch the Streamlit dashboard**
   ```powershell
   streamlit run app.py
   ```

---

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (ensure `.env` is not committed; `.gitignore` excludes it).
2. In Streamlit Community Cloud, create a new app pointing to `app.py`.
3. Optionally add `GROQ_API_KEY` and `GEMINI_API_KEY` in **App Settings → Secrets** (or leave them unset to run in API-key-free fallback mode).
4. Open the public URL in a signed-out/incognito window to verify startup seeding, replay, alerts, search, telemetry, and Q&A.
