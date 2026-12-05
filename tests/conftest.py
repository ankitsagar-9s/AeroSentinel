"""Pytest configuration ensuring project root is on sys.path and tests run strictly offline."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _force_offline_tests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Ensure all tests run offline without reading live .env keys or shared cache."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from core import llm

    monkeypatch.setattr(llm, "CACHE_FILE", tmp_path / "test_llm_cache.json")
