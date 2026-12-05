# AeroSentinel — Report & Walkthrough Notes

## 1. Feature Specification
- **Property-owner value:** Surfaces what needs immediate attention (intrusions, night loitering, fire/smoke, repeat vehicles, low drone battery) and lets the owner search or ask questions about property events without watching hours of footage.
- **Three key requirements:**
  1. Convert every frame and telemetry record into a structured, timestamped, searchable SQLite row.
  2. Identify objects and activities, maintain cross-frame continuity, and raise deterministic rule-based alerts with evidence and recommended actions.
  3. Provide a dark security-operations dashboard for replay, alert inspection, indexed search, telemetry visualisation, session summary, and frame-grounded Q&A.

## 2. Architecture
```mermaid
flowchart LR
    A["Input: Text+Telemetry or MP4"] --> B["Ingest & OpenCV Sampler"]
    B --> C["Analyzer (Cache / Groq / Gemini / Keyword Fallback)"]
    C --> D["Context Memory (Vehicles & Person Tracks)"]
    D --> E["Deterministic Rule Engine + Cooldowns"]
    E --> F["Per-Session SQLite (frames, entities, detections, alerts)"]
    F --> G["Dashboard: Replay, Alerts, Search, Plotly, Grounded Q&A"]
```

## 3. Model & Tool Choices
- **Text Extraction & Reasoning:** `groq` (`openai/gpt-oss-20b`) with JSON schema validation, 1 correction retry, content-addressed caching (`data/cache/llm_cache.json`), and deterministic keyword fallback.
- **Video Vision:** `google-genai` (`gemini-3.5-flash-lite` — updated from `gemini-2.5-flash-lite` after Gemini API returned `404 NOT_FOUND` for new users) on OpenCV-sampled frames (1 frame every 2s, capped at 12 frames) with simulated/default telemetry when no telemetry stream is attached.
- **Storage & UI:** Per-session SQLite (`frames(ts)` and `detections(type, subtype)` indexed, parameterised SQL only), Streamlit + custom dark CSS, Plotly telemetry charts, Pandas tables.

## 4. Indexing & Grounded Q&A
- Every frame is stored individually in `frames` with `ts`, `zone`, `lat`, `lon`, `altitude_m`, `battery_pct`, `description`, and `source` (`model`, `cache`, or `fallback`).
- `detections` links every object to its `frame_id` and heuristic `entity_id`.
- `alert_frames` links every alert to its supporting `frame_id`s.
- Follow-up Q&A (`core/qa.py`) retrieves rows using safe parameterised queries (`query_frames`, `get_all_alerts`), never executes LLM-generated SQL, and cites `Frame #ID`s.

## 5. Testing & Evaluation (Observed Results)
- **Automated suite (`python -m pytest -v`):** 22/22 tests passed offline covering ingestion validation, midnight-crossing person continuity, vehicle unknown-attribute rules, 10-minute alert cooldown, battery 80% reset, negation/depiction guards, LLM retry/cache/fallback, grounded Q&A, and OpenCV MP4 sampling.
- **22-Case Evaluation (`eval/run_eval.py`):**
  - **Mode A (Keyword + Deterministic Rules):** 22/22 cases completed offline; 0 missed types, 0 false types, 0 missed alerts, 0 false alarms, avg latency 21.98 ms.
  - **Mode B (LLM + Rules) & Mode C (LLM Direct):** Skipped during offline build (`GROQ_API_KEY` not configured in environment).

## 6. Limitations (Stated Plainly)
- All telemetry and text scenarios are simulated; MP4 uploads pair sampled frames with simulated default telemetry.
- Entity matching is heuristic (zone + time gap + non-conflicting attributes), not biometric or license-plate recognition.
- Sampled video frames (1 per 2s) can miss sub-second events.
- Keyword fallback handles common phrasing, negations, and depictions, but novel phrasing relies on the LLM when configured.

## 7. Scaling to Production (Design Only)
- **Ingestion:** Message queue (Kafka/PubSub) for telemetry and frame metadata from many concurrent drones.
- **Compute:** Parallel stateless vision workers consuming sampled frames with rate-limited model pools.
- **Storage:** PostgreSQL for shared multi-tenant records + object storage (S3/GCS) for raw video and extracted frames.
- **Search & Edge:** Vector index (pgvector/Qdrant) for semantic frame search, plus edge filtering on the drone dock to upload only frames with motion/anomalies.
