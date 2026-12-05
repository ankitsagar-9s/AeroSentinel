"""Offline tests for Phase 5 OpenCV video sampling and shared pipeline integration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core import llm
from core.db import query_frames
from core.vision import extract_sampled_frames, process_video_bytes


def _make_synthetic_mp4(path: Path, num_frames: int = 30, fps: int = 10) -> bytes:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (160, 120))
    for i in range(num_frames):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 8) % 255
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def test_video_sampling_and_pipeline_offline(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(llm, "CACHE_FILE", tmp_path / "llm_cache.json")
    mp4_bytes = _make_synthetic_mp4(tmp_path / "clip.mp4", num_frames=30, fps=10)
    db_path = tmp_path / "video.db"

    sampled = extract_sampled_frames(mp4_bytes, "clip.mp4", sample_interval_sec=1.0)
    # 30 frames at 10 fps = 3 seconds -> frames at 0s, 1s, 2s = 3 sampled frames
    assert len(sampled) == 3
    assert sampled[0]["offset_sec"] == 0.0

    res = process_video_bytes(mp4_bytes, "clip.mp4", db_path, sample_interval_sec=1.0, use_llm=False)
    assert res["frames_processed"] == 3
    rows = query_frames(db_path)
    assert len(rows) == 3
    assert rows[0]["source"] == "fallback"
    assert "simulated telemetry" in rows[0]["description"]


def test_video_rejects_invalid_extension_and_empty() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_sampled_frames(b"123", "clip.avi")
    with pytest.raises(ValueError, match="Video size"):
        extract_sampled_frames(b"", "clip.mp4")
