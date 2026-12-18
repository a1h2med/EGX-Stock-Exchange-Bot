"""Offline unit tests for the EGX33 universe JSON loader."""

import json
from pathlib import Path

import pytest

from scanner.config import load_universe

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_shipped_egx33_file_loads() -> None:
    universe = load_universe(PROJECT_ROOT / "config" / "egx33_t0.json")
    assert len(universe) == 34
    assert {"TMGH", "ETEL", "ADIB", "FAIT"} <= universe
    assert "FAITA" not in universe


def test_symbols_are_normalized(tmp_path: Path) -> None:
    f = tmp_path / "u.json"
    f.write_text(json.dumps({"symbols": [" tmgh ", "ETEL", "etel"]}), encoding="utf-8")
    assert load_universe(f) == frozenset({"TMGH", "ETEL"})


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        json.dumps({"symbols": []}),
        json.dumps({"tickers": ["TMGH"]}),
        json.dumps({"symbols": ["TMGH", 123]}),
        json.dumps({"symbols": ["EGX:TMGH"]}),
    ],
)
def test_invalid_universe_files_rejected(tmp_path: Path, content: str) -> None:
    f = tmp_path / "u.json"
    f.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_universe(f)


def test_missing_universe_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_universe(tmp_path / "nope.json")
