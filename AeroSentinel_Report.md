# AeroSentinel — Prototype Report

**Drone security analyst for docked property monitoring**  
**Prepared:** 4 December 2026

## Summary

AeroSentinel is a prototype that turns simulated drone observations or sampled MP4 video into searchable event records and rule-based security alerts. It combines language-model-assisted perception with deterministic safety rules, lightweight entity continuity, SQLite storage, and a Streamlit operations dashboard. The current evaluation is offline and scenario-based; it does not establish field detection accuracy.

## Approach and design

**Flow:** Text + telemetry JSON / MP4 → validation and frame sampling → cached model analysis or keyword fallback → heuristic entity tracking → deterministic alert rules → SQLite evidence store → Streamlit dashboard, search, and grounded Q&A.

The shared processing pipeline validates each record, extracts structured person, vehicle, animal, or hazard detections, associates likely repeat observations, evaluates alert rules, and stores frames, detections, entities, and supporting alert evidence. The dashboard supports replay, alert review, telemetry charts, indexed search, and answers tied to frame IDs.

## Assumptions and tool choices

- Scenario descriptions and telemetry stand in for live drone feeds. Video uploads are sampled at two-second intervals, up to 12 frames, and use default simulated telemetry when no telemetry stream is attached.
- Gemini 3.5 Flash Lite is configured for video-frame vision; Groq `openai/gpt-oss-20b` is configured for text extraction, summaries, and Q&A. A content-addressed cache and deterministic keyword analyzer keep the prototype usable without API keys.
- We chose a hybrid design: models interpret descriptions or images, while explicit rules decide alerts. This makes thresholds and cooldowns inspectable and keeps core scenarios runnable offline. CLIP and BLIP are not used in this prototype.
- Entity continuity is heuristic (zone, time gap, and non-conflicting visible attributes), not identity recognition. SQLite is suitable for a single-user prototype; Streamlit and Plotly provide a quick dashboard and telemetry views.

## Testing and results

The recorded offline suite passed **22/22 tests**, covering input validation, model-output retry/cache/fallback, grounded Q&A, negation and depicted-person wording, person continuity across midnight, vehicle matching, alert cooldowns, battery recovery, emergency scenarios, and synthetic MP4 sampling.

The evaluation harness completed **22/22 labelled cases** in keyword-plus-rules mode: 0 missed detection types, 0 false types, 0 missed alerts, and 0 false alarms on this fixture set; mean latency was **19.52 ms**. LLM-backed comparison modes were skipped because no Groq key was configured for that run. These scores describe the curated cases only, not performance on unseen footage.

Examples from the test scenarios:

- **Restricted-area entry:** the fixture describes a person crossing an unsecured restricted boundary and entering a hangar; the expected result is a **Critical Intrusion** alert with linked evidence frames and a security-response recommendation.
- **Fire:** the fixture progresses from haze to smoke and visible flames; the expected result is a **Critical Fire or smoke** alert with evidence and an immediate-response recommendation.
- **Battery:** a 24% reading triggers a drone-safety alert; a repeated low reading is suppressed, recovery to 85% resets the condition, and a later 22% reading triggers again.
- **Normal day:** routine staff and vehicles produce no alerts in the corresponding fixture.

These are simulated descriptions and expected rule outcomes, not independent visual validation of the incidents.

## AI tool use and learning

The process log records staged implementation and debugging of the analyzer, model integrations, video pipeline, tests, and documentation. It does not identify a named AI coding assistant or preserve a specific prompt-and-edit attribution, so this report does not assign authorship to a particular tool. Within the prototype, Gemini and Groq are optional runtime models; cached results and keyword rules provide fallbacks. New areas exercised include multimodal VLM integration, structured model outputs, OpenCV video sampling, and evidence-grounded Q&A.

## Limitations and next steps

The prototype uses simulated telemetry and hand-authored text scenarios; video sampling can miss events between frames, and heuristic matching can merge or split entities incorrectly. Before operational use, test with consented, representative footage and synchronized real telemetry; measure precision, recall, latency, and false-alert rates on held-out examples; tune prompts and thresholds; and add human review for critical alerts. With more time, improve temporal video analysis and tracking, test both configured model paths, and evaluate reliability under low light, occlusion, and novel scenes.
