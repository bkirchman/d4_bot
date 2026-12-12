from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import StampedFrame

from d4_bot.state import GameState
from d4_bot.survival import SurvivalConfig, SurvivalReflex, load_survival_config


def _reflex(
    *, cooldown: float = 5.0, left_world: float | None = 3.0, potion: str | None = "potion",
) -> SurvivalReflex:
    commands = CommandRegistry()
    commands.register("potion", lambda: {"potion": True})
    return SurvivalReflex(commands, potion, cooldown, left_world)


def _frame(timestamp: float, frame_id: int = 0) -> StampedFrame:
    return StampedFrame(frame_id, timestamp, None)


def _state(mode: str = "IN_WORLD", *, low: bool = False) -> GameState:
    return GameState(
        frame_id=0, timestamp=0.0, character_moving=False,
        character_moving_frame_id=0, screen_mode=mode, health_low=low,
    )


def test_clear_left_world_does_not_clear_death() -> None:
    reflex = _reflex(left_world=1)
    reflex.check_terminal(_frame(0), _state("UNKNOWN"))
    assert reflex.check_terminal(_frame(1), _state("UNKNOWN")) == "left_world"
    reflex.clear_left_world()
    assert reflex.check_terminal(_frame(2), _state()) is None
    assert reflex.check_terminal(_frame(3), _state("DEATH")) == "character_dead"
    with pytest.raises(ValueError):
        reflex.clear_left_world()


@pytest.mark.parametrize("contents", ["left_world_seconds: 3.0\n", "survival:\n  left_world_seconds: 3.0\n"])
def test_load_survival_config_valid_file(tmp_path: Path, contents: str) -> None:
    (tmp_path / "survival.yaml").write_text(contents, encoding="utf-8")
    assert load_survival_config(tmp_path, "s09") == SurvivalConfig(3.0)


@pytest.mark.parametrize("sectioned", [False, True], ids=["flat", "sectioned"])
def test_load_survival_config_season_override(tmp_path: Path, sectioned: bool) -> None:
    (tmp_path / "survival.yaml").write_text("left_world_seconds: 3.0\n", encoding="utf-8")
    season = tmp_path / "seasons" / "test_season"
    season.mkdir(parents=True)
    contents = "survival:\n  left_world_seconds: 4.5\n" if sectioned else "left_world_seconds: 4.5\n"
    (season / "overrides.yaml").write_text(contents, encoding="utf-8")
    assert load_survival_config(tmp_path, "test_season").left_world_seconds == 4.5
    assert load_survival_config(tmp_path, "other_season").left_world_seconds == 3.0


def test_load_survival_config_missing_file_names_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as error:
        load_survival_config(tmp_path, "s09")
    assert str(tmp_path / "survival.yaml") in str(error.value)


@pytest.mark.parametrize("contents", ["", "{}\n", "survival: {}\n"])
def test_load_survival_config_missing_key(tmp_path: Path, contents: str) -> None:
    (tmp_path / "survival.yaml").write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="left_world_seconds"):
        load_survival_config(tmp_path, "s09")


@pytest.mark.parametrize("value", ["0", "-1", "true", "false", ".nan", ".inf", "-.inf", "null", "'3'", "[]", "{}"])
def test_load_survival_config_rejects_invalid_seconds(tmp_path: Path, value: str) -> None:
    (tmp_path / "survival.yaml").write_text(f"left_world_seconds: {value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="left_world_seconds"):
        load_survival_config(tmp_path, "s09")


@pytest.mark.parametrize("value", [0, -1, True, False, float("nan"), float("inf"), float("-inf"), None, "3", [], {}])
def test_survival_config_rejects_invalid_seconds(value: float) -> None:
    with pytest.raises(ValueError, match="left_world_seconds"):
        SurvivalConfig(value)


def test_survival_config_is_frozen_and_slotted() -> None:
    config = SurvivalConfig(3.0)
    with pytest.raises(FrozenInstanceError):
        setattr(config, "left_world_seconds", 4.0)
    assert not hasattr(config, "__dict__")


@pytest.mark.parametrize("value", [-1, True, False, float("nan"), float("inf"), float("-inf"), None, "1"])
def test_reflex_rejects_invalid_cooldown(value: float) -> None:
    with pytest.raises(ValueError, match="potion_cooldown_seconds"):
        _reflex(cooldown=value)


@pytest.mark.parametrize("value", [0, -1, True, False, float("nan"), float("inf"), float("-inf"), "3"])
def test_reflex_rejects_invalid_left_world_seconds(value: float) -> None:
    with pytest.raises(ValueError, match="left_world_seconds"):
        _reflex(left_world=value)


def test_reflex_rejects_unknown_potion_command() -> None:
    with pytest.raises(ValueError, match="missing"):
        _reflex(potion="missing")


def test_check_terminal_death() -> None:
    reflex = _reflex()
    assert reflex.terminal_reason is None
    assert reflex.not_in_world_since is None
    assert reflex.check_terminal(_frame(0.0), _state("DEATH")) == "character_dead"
    assert reflex.terminal_reason == "character_dead"


@pytest.mark.parametrize("mode", ["MENU_OTHER", "MAP", "UNKNOWN"])
def test_left_world_terminal_at_exact_threshold(mode: str) -> None:
    reflex = _reflex(left_world=3.0)
    # Deliberately use frame timestamps rather than the state's timestamp.
    state = _state(mode)
    assert reflex.check_terminal(_frame(10.0), state) is None
    assert reflex.not_in_world_since == 10.0
    assert reflex.check_terminal(_frame(13.0 - 1 / 60), state) is None
    assert reflex.check_terminal(_frame(13.0), state) == "left_world"
    assert reflex.terminal_reason == "left_world"


def test_left_world_streak_continues_across_non_world_modes() -> None:
    reflex = _reflex()
    assert reflex.check_terminal(_frame(10), _state("MENU_OTHER")) is None
    assert reflex.check_terminal(_frame(11), _state("MAP")) is None
    assert reflex.check_terminal(_frame(12), _state("UNKNOWN")) is None
    assert reflex.not_in_world_since == 10
    assert reflex.check_terminal(_frame(13), _state("MENU_OTHER")) == "left_world"


def test_in_world_interrupts_and_restarts_left_world_streak() -> None:
    reflex = _reflex()
    assert reflex.check_terminal(_frame(10.0), _state("MAP")) is None
    assert reflex.check_terminal(_frame(13.0 - 1 / 60), _state()) is None
    assert reflex.not_in_world_since is None
    assert reflex.check_terminal(_frame(13.0), _state("UNKNOWN")) is None
    assert reflex.not_in_world_since == 13.0
    assert reflex.check_terminal(_frame(16.0 - 1 / 60), _state("MAP")) is None
    assert reflex.check_terminal(_frame(16.0), _state("MENU_OTHER")) == "left_world"


def test_death_during_left_world_streak_takes_priority_and_resets_timer() -> None:
    reflex = _reflex()
    reflex.check_terminal(_frame(10), _state("MAP"))
    assert reflex.check_terminal(_frame(13), _state("DEATH")) == "character_dead"
    assert reflex.not_in_world_since is None


@pytest.mark.parametrize("mode", ["MAP", "MENU_OTHER", "UNKNOWN"])
def test_expected_absence_resets_timer_and_expires(mode: str) -> None:
    reflex = _reflex(left_world=3)
    reflex.check_terminal(_frame(0), _state(mode))
    reflex.expect_absence_until(10)
    assert reflex.expected_absence_until == 10
    for timestamp in (1, 5, 9.99):
        assert reflex.check_terminal(_frame(timestamp), _state(mode)) is None
        assert reflex.not_in_world_since is None
    assert reflex.check_terminal(_frame(10), _state(mode)) is None
    assert reflex.not_in_world_since == 10
    assert reflex.check_terminal(_frame(12.99), _state(mode)) is None
    assert reflex.check_terminal(_frame(13), _state(mode)) == "left_world"


def test_expected_absence_death_takes_priority() -> None:
    reflex = _reflex()
    reflex.expect_absence_until(100)
    assert reflex.check_terminal(_frame(10), _state("DEATH")) == "character_dead"


def test_clear_expected_absence_restores_normal_rule() -> None:
    reflex = _reflex(left_world=3)
    reflex.expect_absence_until(100)
    assert reflex.check_terminal(_frame(5), _state("MAP")) is None
    reflex.clear_expected_absence()
    assert reflex.expected_absence_until is None
    assert reflex.check_terminal(_frame(6), _state("MAP")) is None
    assert reflex.check_terminal(_frame(9), _state("MAP")) == "left_world"


@pytest.mark.parametrize("value", [True, float("nan"), float("inf"), "10"])
def test_expected_absence_rejects_invalid_deadline(value: float) -> None:
    with pytest.raises(ValueError, match="deadline"):
        _reflex().expect_absence_until(value)


@pytest.mark.parametrize("mode", ["MENU_OTHER", "MAP", "UNKNOWN"])
def test_left_world_disabled_when_none(mode: str) -> None:
    reflex = _reflex(left_world=None)
    assert reflex.check_terminal(_frame(0), _state(mode)) is None
    assert reflex.check_terminal(_frame(1000), _state(mode)) is None
    assert reflex.not_in_world_since is None
    assert reflex.check_terminal(_frame(1001), _state("DEATH")) == "character_dead"


@pytest.mark.parametrize("reason", ["character_dead", "left_world"])
def test_terminal_reason_is_sticky(reason: str) -> None:
    reflex = _reflex()
    mode = "DEATH" if reason == "character_dead" else "MAP"
    reflex.check_terminal(_frame(0), _state(mode))
    assert reflex.check_terminal(_frame(3), _state(mode)) == reason
    for next_mode in ("IN_WORLD", "DEATH", "MAP"):
        assert reflex.check_terminal(_frame(4), _state(next_mode)) == reason
        assert reflex.terminal_reason == reason


def test_maybe_potion_drinks_on_low_health_with_frame_metadata_and_counts() -> None:
    reflex = _reflex()
    assert reflex.potions_used == 0
    assert reflex.maybe_potion(_frame(0), _state()) is None
    action = reflex.maybe_potion(_frame(1, frame_id=42), _state(low=True))
    assert action is not None
    assert (action.frame_id, action.timestamp, action.payload) == (42, 1, {"potion": True})
    assert reflex.potions_used == 1
    assert reflex.maybe_potion(_frame(2), _state()) is None
    assert reflex.potions_used == 1


def test_maybe_potion_respects_exact_cooldown_and_counts_only_emissions() -> None:
    reflex = _reflex(cooldown=5)
    state = _state(low=True)
    assert reflex.maybe_potion(_frame(0), state) is not None
    assert reflex.maybe_potion(_frame(5 - 1 / 60), state) is None
    assert reflex.potions_used == 1
    assert reflex.maybe_potion(_frame(5), state) is not None
    assert reflex.potions_used == 2
    assert reflex.maybe_potion(_frame(10), state) is not None
    assert reflex.potions_used == 3


def test_maybe_potion_zero_cooldown_allows_consecutive_drinks() -> None:
    reflex = _reflex(cooldown=0)
    assert reflex.maybe_potion(_frame(0), _state(low=True)) is not None
    assert reflex.maybe_potion(_frame(0), _state(low=True)) is not None
    assert reflex.potions_used == 2


def test_maybe_potion_disabled_without_command() -> None:
    reflex = _reflex(potion=None)
    for timestamp in (0, 5, 10):
        assert reflex.maybe_potion(_frame(timestamp), _state(low=True)) is None
    assert reflex.potions_used == 0


@pytest.mark.parametrize("name", ["potions_used", "terminal_reason", "not_in_world_since"])
def test_reflex_properties_are_read_only(name: str) -> None:
    reflex = _reflex()
    with pytest.raises(AttributeError):
        setattr(reflex, name, 1)


@pytest.mark.parametrize("season", [None, "s09"], ids=["hardware-season", "explicit-season"])
def test_run_combat_loads_survival_override_reports_header_and_exits_left_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, season: str | None,
) -> None:
    from test_run_combat import Stack, runner

    stack = Stack(tmp_path, monkeypatch, mode=lambda _: "MAP", config={"idle_clear_seconds": 100.0})
    season_name = season or str(runner.load_hardware_config(stack.config_dir)["active_season"])
    season_dir = stack.config_dir / "seasons" / season_name
    season_dir.mkdir(parents=True)
    (season_dir / "overrides.yaml").write_text("survival:\n  left_world_seconds: 1.0\n", encoding="utf-8")

    args = ["--skip-opener"]
    if season is not None:
        args.extend(("--season", season))
    assert stack.run(*args) == 4
    output = stack.stdout.getvalue()
    assert "left_world_seconds=1" in output
    assert "TERMINAL status=left_world" in output
    assert stack.closed[-2:] == ["output", "capture"]
