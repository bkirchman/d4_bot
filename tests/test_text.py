from __future__ import annotations

import copy
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.text import ReadStatus, TextResult
from framework.interfaces import StampedFrame
from d4_bot.state import GameState
from d4_bot.text import (
    VocabularyMatcher,
    build_text_reader,
    load_text_config,
    load_vocabulary,
    make_health_suppressor,
    parse_target_bar,
)


@pytest.fixture
def config_data() -> dict[str, Any]:
    return yaml.safe_load((REPO_ROOT / "configs" / "text.yaml").read_text(encoding="utf-8"))


def _write_config(path: Path, data: dict[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "text.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_shipped_text_config_and_vocabulary() -> None:
    config = load_text_config(REPO_ROOT / "configs", "s09")
    assert (config.policy.max_reads_per_second, config.policy.stall_budget_ms, config.vocabulary_match_threshold) == (2.0, 50.0, 0.8)
    assert dict(config.profiles)["plain"] == (("grayscale", {}),)
    assert dict(config.profiles)["colored_line"] == (
        ("channel", {"index": 2}), ("upscale", {"factor": 3}), ("otsu", {}),
    )
    assert dict(config.profiles)["digits"] == (("grayscale", {}),)
    assert {name: (region.roi, region.allowlist) for name, region in config.regions.items()} == {
        "target_bar": ((660, 10, 600, 100), None),
        "zone": ((1655, 8, 150, 30), None),
        "difficulty": ((1760, 288, 105, 28), None),
        "timer": ((1715, 380, 65, 26), "0123456789:"),
    }
    assert config.regions["target_bar"].profile == config.profiles["plain"]
    assert config.regions["zone"].profile == config.profiles["plain"]
    assert config.regions["difficulty"].profile == config.profiles["plain"]
    assert config.regions["timer"].profile == config.profiles["digits"]
    assert load_vocabulary(REPO_ROOT / "configs" / "vocab" / "affixes.yaml") == ("Shock Lance", "Reprisal", "Berserker")
    assert load_vocabulary(REPO_ROOT / "configs" / "vocab" / "zones.yaml") == ("Overrun Halls", "Seared Basin", "Dismal Foothills")
    assert load_vocabulary(REPO_ROOT / "configs" / "vocab" / "waypoints.yaml") == ("Wejinhani",)
    with pytest.raises(FrozenInstanceError):
        config.policy = config.policy
    with pytest.raises(TypeError):
        config.regions["new"] = config.regions["zone"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda c: c.pop("policy"), "policy"),
        (lambda c: c["policy"].pop("max_reads_per_second"), "max_reads_per_second"),
        (lambda c: c["policy"].update(max_reads_per_second=0), "max_reads_per_second"),
        (lambda c: c["policy"].update(stall_budget_ms="bad"), "stall_budget_ms"),
        (lambda c: c.pop("vocabulary_match_threshold"), "vocabulary_match_threshold"),
        (lambda c: c.update(vocabulary_match_threshold=float("nan")), "vocabulary_match_threshold"),
        (lambda c: c.pop("profiles"), "profiles"),
        (lambda c: c["profiles"]["plain"][0].pop("name"), "name"),
        (lambda c: c["profiles"]["plain"][0].pop("params"), "params"),
        (lambda c: c["profiles"]["plain"][0].update(name="missing"), "profiles.plain"),
        (lambda c: c["profiles"]["colored_line"][0].update(params={"index": 5}), "profiles.colored_line"),
        (lambda c: c.pop("regions"), "regions"),
        (lambda c: c["regions"]["zone"].pop("roi"), "roi"),
        (lambda c: c["regions"]["zone"].update(roi=[1, 2, 3]), "roi"),
        (lambda c: c["regions"]["zone"].update(roi=[1, 2, 3, 0]), "roi"),
        (lambda c: c["regions"]["zone"].update(roi=[1, 2, True, 4]), "roi"),
        (lambda c: c["regions"]["zone"].pop("profile"), "profile"),
        (lambda c: c["regions"]["zone"].update(profile="missing"), "profile"),
        (lambda c: c["regions"]["zone"].update(allowlist=2), "allowlist"),
    ],
)
def test_invalid_config(tmp_path: Path, config_data: dict[str, Any], mutate, message: str) -> None:
    data = copy.deepcopy(config_data)
    mutate(data)
    _write_config(tmp_path, data)
    with pytest.raises(ValueError, match=message):
        load_text_config(tmp_path, "test")


def test_nested_season_override(tmp_path: Path, config_data: dict[str, Any]) -> None:
    _write_config(tmp_path, config_data)
    path = tmp_path / "seasons" / "test" / "overrides.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump({"text": {
        "policy": {"max_reads_per_second": 3.0},
        "regions": {"timer": {"allowlist": "12"}},
    }}), encoding="utf-8")
    config = load_text_config(tmp_path, "test")
    assert config.policy.max_reads_per_second == 3.0
    assert config.policy.stall_budget_ms == 50.0
    assert config.regions["timer"].allowlist == "12"
    assert config.regions["timer"].roi == (1715, 380, 65, 26)
    path.write_text("text: invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="text"):
        load_text_config(tmp_path, "test")


def test_vocabulary_matching() -> None:
    matcher = VocabularyMatcher(("Shock Lance", "Reprisal", "Berserker"), 0.8)
    assert matcher.match("Shock Lance") == "Shock Lance"
    assert matcher.match("  SHOCK   lance  ") == "Shock Lance"
    assert matcher.match("Reprisai") == "Reprisal"
    assert matcher.match("unknown thing") is None
    assert matcher.match("") is None
    assert VocabularyMatcher(("Reprisal",), 1.0).match("Reprisai") is None
    with pytest.raises(ValueError, match="threshold"):
        VocabularyMatcher(("Reprisal",), 1.1)
    with pytest.raises(ValueError, match="unique"):
        VocabularyMatcher(("A B", "a  b"), 0.8)


def test_invalid_vocabulary(tmp_path: Path) -> None:
    path = tmp_path / "vocab.yaml"
    path.write_text("- Valid\n- ''\n", encoding="utf-8")
    with pytest.raises(ValueError, match="vocab.yaml"):
        load_vocabulary(path)


def _result(text: str | None, status: ReadStatus = ReadStatus.READ) -> TextResult:
    return TextResult("target_bar", text, 0.9 if text is not None else None, 10, status, None, False, 8 if text is not None else None)


def test_parse_target_bar() -> None:
    matcher = VocabularyMatcher(("Shock Lance", "Reprisal", "Berserker"), 0.8)
    parsed = parse_target_bar(_result("Arctic Bear\nShock Lance\nReprisal\nBerserker"), matcher)
    assert (parsed.name, parsed.affixes, parsed.unmatched) == ("Arctic Bear", ("Shock Lance", "Reprisal", "Berserker"), ())
    assert (parsed.raw, parsed.status, parsed.frame_id, parsed.source_frame_id) == (
        "Arctic Bear\nShock Lance\nReprisal\nBerserker", ReadStatus.READ, 10, 8,
    )
    boss = parse_target_bar(_result("WANDERING DEATH DEATH GIVEN LIFE"), matcher)
    assert (boss.name, boss.affixes, boss.unmatched) == ("WANDERING DEATH DEATH GIVEN LIFE", (), ())
    unknown = parse_target_bar(_result("\nBear\n  unfamiliar affix  \n\n"), matcher)
    assert (unknown.name, unknown.unmatched) == ("Bear", ("  unfamiliar affix  ",))
    for text in ("", " \n ", None):
        empty = parse_target_bar(_result(text, ReadStatus.SUPPRESSED), matcher)
        assert (empty.name, empty.affixes, empty.unmatched, empty.raw, empty.status) == (None, (), (), text, ReadStatus.SUPPRESSED)
        assert empty.source_frame_id == (8 if text is not None else None)


@pytest.mark.parametrize(("status", "expected"), [("UNKNOWN", False), ("OK", False), ("LOW", True), ("OCCLUDED", False)])
def test_health_suppressor(status: str, expected: bool) -> None:
    state = GameState(0, 0.0, False, 0, health_status=status)
    assert make_health_suppressor(lambda: state)() is expected
    assert make_health_suppressor(lambda: None)() is False


def test_reader_end_to_end_and_source_frame() -> None:
    config = load_text_config(REPO_ROOT / "configs", "s09")
    matcher = VocabularyMatcher(load_vocabulary(REPO_ROOT / "configs" / "vocab" / "affixes.yaml"), config.vocabulary_match_threshold)

    class Engine:
        calls = 0

        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            self.calls += 1
            assert image.shape == (100, 600)
            assert allowlist is None
            return "Arctic Bear\nShock Lance", 0.95

    engine = Engine()
    state = GameState(0, 0.0, False, 0, health_status="OK")
    reader = build_text_reader(config, engine, suppress=make_health_suppressor(lambda: state), clock=lambda: 0.0)
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)
    read = reader.read(StampedFrame(10, 0.0, image), "target_bar")
    cached = reader.read(StampedFrame(11, 0.0, image), "target_bar")
    state = replace(state, health_status="LOW")
    suppressed = reader.read(StampedFrame(12, 0.0, image), "target_bar")
    assert [r.status for r in (read, cached, suppressed)] == [ReadStatus.READ, ReadStatus.CACHED, ReadStatus.SUPPRESSED]
    assert [r.source_frame_id for r in (read, cached, suppressed)] == [10, 10, 10]
    parsed = parse_target_bar(suppressed, matcher)
    assert (parsed.name, parsed.affixes, parsed.frame_id, parsed.source_frame_id, parsed.status) == (
        "Arctic Bear", ("Shock Lance",), 12, 10, ReadStatus.SUPPRESSED,
    )
    assert engine.calls == 1
