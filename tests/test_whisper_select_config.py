from dataclasses import replace
from pathlib import Path

import pytest

from d4_bot.whisper_select_config import load_whisper_select_config

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_and_season_layer(tmp_path):
    base = (ROOT / "configs" / "whisper_select.yaml").read_text(encoding="utf-8")
    (tmp_path / "whisper_select.yaml").write_text(base, encoding="utf-8")
    season = tmp_path / "seasons" / "test"
    season.mkdir(parents=True)
    (season / "overrides.yaml").write_text("whisper_select:\n  max_visits: 7\n", encoding="utf-8")
    config = load_whisper_select_config(tmp_path, "test")
    assert config.max_visits == 7
    assert config.title_prefix == "Cull"


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_survey_threshold(value):
    config = load_whisper_select_config(ROOT / "configs", "s14")
    with pytest.raises(ValueError):
        replace(config, survey_stop_after_accepts=value)


@pytest.mark.parametrize(("field", "value"), [
    ("title_prefix", ""), ("objective_pattern", "["), ("require_expiry", 1),
    ("max_visits", 0), ("field_agree_reads", True),
    ("min_expiry_minutes", float("nan")), ("read_timeout_seconds", 0),
    ("select_command", ""),
    ("pin_confirm_seconds", 0), ("walk_radius_px", float("inf")),
])
def test_invalid_config(field, value):
    config = load_whisper_select_config(ROOT / "configs", "s14")
    with pytest.raises(ValueError):
        replace(config, **{field: value})


def test_unknown_keys_are_ignored(tmp_path):
    base = (ROOT / "configs" / "whisper_select.yaml").read_text(encoding="utf-8")
    (tmp_path / "whisper_select.yaml").write_text(
        base + "  select_retries: 99\n  select_confirm_seconds: 99\n  unknown: true\n", encoding="utf-8")
    assert load_whisper_select_config(tmp_path, "test") == load_whisper_select_config(ROOT / "configs", "s14")
