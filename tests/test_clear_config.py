from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from d4_bot.clear_config import load_clear_config


ROOT = Path(__file__).resolve().parents[1]


def test_shipped_clear_config() -> None:
    config = load_clear_config(ROOT / "configs", "s09")
    assert (config.respawn_wait_seconds, config.pursue_stop_radius_px, config.silenced_confirm_reads) == (20, 30, 3)
    assert config.travel.travel_timeout_seconds == 300
    assert config.navigation_overrides["stuck_window_seconds"] == 1.5
    assert config.seed_walk_max_seconds == 12
    assert config.seed_walk_enabled is False
    assert config.objective_fresh_seconds == 5
    assert config.travel.record_output_dir == config.record_output_dir == "frames/clear_run"


@pytest.mark.parametrize("key,value", [
    ("respawn_wait_seconds", 0), ("respawn_wait_seconds", float("nan")), ("respawn_wait_seconds", True),
    ("pursue_stop_radius_px", -1), ("pursue_stop_radius_px", True), ("pursue_stop_radius_px", 1.5),
    ("silenced_confirm_reads", 0), ("silenced_confirm_reads", True), ("record_output_dir", "  "),
    ("travel", None),
    ("max_wall_exclusions", -1), ("navigation_overrides", {"stuck_window_seconds": 0}),
    ("seed_walk_max_seconds", 0), ("seed_walk_max_seconds", float("inf")),
    ("seed_walk_enabled", 0), ("seed_walk_enabled", 1), ("seed_walk_enabled", "false"),
    ("objective_fresh_seconds", 0), ("objective_fresh_seconds", float("nan")),
    ("objective_fresh_seconds", True),
    ("navigation_overrides", {"recovery_reapproach_offsets_degrees": [180]}),
])
def test_clear_config_rejects_invalid_values(key: str, value: object) -> None:
    config = load_clear_config(ROOT / "configs", "s09")
    with pytest.raises(ValueError, match=key):
        replace(config, **{key: value})


def test_loader_merges_clear_season_overrides_and_validates_travel(tmp_path: Path) -> None:
    values = yaml.safe_load((ROOT / "configs" / "clear.yaml").read_text())
    (tmp_path / "clear.yaml").write_text(yaml.safe_dump(values))
    folder = tmp_path / "seasons" / "test"
    folder.mkdir(parents=True)
    (folder / "overrides.yaml").write_text("clear:\n  respawn_wait_seconds: 7\n  travel:\n    max_combat_timeouts: 4\n")
    config = load_clear_config(tmp_path, "test")
    assert config.respawn_wait_seconds == 7 and config.travel.max_combat_timeouts == 4
    del values["clear"]["travel"]["history_capacity"]
    (tmp_path / "clear.yaml").write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="history_capacity"):
        load_clear_config(tmp_path, "test")
