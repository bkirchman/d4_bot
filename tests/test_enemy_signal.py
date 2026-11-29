from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.detection import BorderedBarResult
from framework.interfaces import StampedFrame

from d4_bot.enemy import EnemyConfig, load_enemy_config
from d4_bot.health import load_health_config
from d4_bot.state import GameStateUpdater, diff


class _TargetBarDetector:
    def __init__(self, evaluations: list[tuple[bool | None, int | None]]) -> None:
        self._evaluations = list(evaluations)
        self._index = 0
        self.last_inference_frame_id: int | None = None

    def update(self, frame: StampedFrame) -> BorderedBarResult | None:
        present, evaluation_id = self._evaluations[min(self._index, len(self._evaluations) - 1)]
        self._index += 1
        self.last_inference_frame_id = evaluation_id
        if present is None:
            return None
        return BorderedBarResult(present, None, None, None)


def _update(
    evaluations: list[tuple[bool | None, int | None]], enemy_config: EnemyConfig | None = None,
) -> list:
    detector = _TargetBarDetector(evaluations)
    updater = GameStateUpdater(
        {"target_bar_presence": detector},
        load_health_config(REPO_ROOT / "configs", "s09"),
        enemy_config,
    )
    return [
        updater.update(StampedFrame(frame_id=index, timestamp=float(index), frame=np.zeros((1, 1, 3))))
        for index in range(1, len(evaluations) + 1)
    ]


def test_enemy_present_uses_shipped_debounce_thresholds() -> None:
    config = load_enemy_config(REPO_ROOT / "configs", "s09")
    positive = [(True, 100 + index) for index in range(config.enter_evaluations)]
    states = _update(positive, config)
    assert all(not state.enemy_present for state in states[:-1])
    assert states[-1].enemy_present
    assert states[-1].enemy_present_frame_id == positive[-1][1]

    negative = [(False, 200 + index) for index in range(config.exit_evaluations)]
    states = _update(positive + negative, config)
    assert all(not state.enemy_present for state in states[:config.enter_evaluations - 1])
    assert all(state.enemy_present for state in states[config.enter_evaluations - 1:-1])
    assert not states[-1].enemy_present


def test_repeated_ticks_with_same_evaluation_id_do_not_advance_streak() -> None:
    config = load_enemy_config(REPO_ROOT / "configs", "s09")
    states = _update([(True, 10), (True, 10), (True, 11)], config)
    assert [state.enemy_present for state in states] == [False, False, True]
    assert [state.enemy_present_frame_id for state in states] == [10, 10, 11]


def test_missing_presence_or_evaluation_id_does_not_change_enemy_signal() -> None:
    config = load_enemy_config(REPO_ROOT / "configs", "s09")
    states = _update(
        [(True, 10), (None, None), (None, 10), (True, None), (True, 11)],
        config,
    )
    assert [state.enemy_present for state in states] == [False, False, False, False, True]
    assert [state.enemy_present_frame_id for state in states] == [10, 10, 10, 10, 11]


def test_missing_target_bar_detector_does_not_change_enemy_signal() -> None:
    config = load_enemy_config(REPO_ROOT / "configs", "s09")
    updater = GameStateUpdater({}, load_health_config(REPO_ROOT / "configs", "s09"), config)
    state = updater.update(StampedFrame(frame_id=1, timestamp=1.0, frame=np.zeros((1, 1, 3))))
    assert state.target_bar_present is None
    assert state.target_bar_frame_id is None
    assert state.enemy_present is False
    assert state.enemy_present_frame_id is None


def test_enemy_appeared_diff_is_emitted_once() -> None:
    config = load_enemy_config(REPO_ROOT / "configs", "s09")
    states = _update([(True, 10), (True, 11), (True, 12)], config)
    assert [diff(previous, current).enemy_appeared for previous, current in zip(states, states[1:])] == [
        True, False,
    ]


def test_enemy_config_none_keeps_enemy_signal_disabled() -> None:
    states = _update([(True, 10), (True, 11), (True, 12)])
    assert all(not state.enemy_present for state in states)
    assert all(state.enemy_present_frame_id is None for state in states)


def test_enemy_config_loads_shipped_defaults() -> None:
    config = load_enemy_config(REPO_ROOT / "configs", "s09")
    assert isinstance(config, EnemyConfig)
    assert (config.enter_evaluations, config.exit_evaluations) == (2, 3)


def _write_enemy_config(config_dir: Path, values: dict[str, object]) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    values = {"nearby_enter_evaluations": 2, "nearby_exit_evaluations": 3, **values}
    (config_dir / "enemy.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")


@pytest.mark.parametrize("key", ["enter_evaluations", "exit_evaluations"])
def test_enemy_config_missing_required_key(tmp_path: Path, key: str) -> None:
    values = {"enter_evaluations": 2, "exit_evaluations": 3}
    del values[key]
    _write_enemy_config(tmp_path, values)
    with pytest.raises(ValueError, match=f"missing required key '{key}'"):
        load_enemy_config(tmp_path, "test")


@pytest.mark.parametrize("key", ["enter_evaluations", "exit_evaluations"])
@pytest.mark.parametrize("value", ["not an integer", None, 1.5, 0, -1, True])
def test_enemy_config_rejects_invalid_values(tmp_path: Path, key: str, value: object) -> None:
    values: dict[str, object] = {"enter_evaluations": 2, "exit_evaluations": 3}
    values[key] = value
    _write_enemy_config(tmp_path, values)
    with pytest.raises(ValueError, match=key):
        load_enemy_config(tmp_path, "test")


def test_enemy_season_override_replaces_values_and_must_be_mapping(tmp_path: Path) -> None:
    _write_enemy_config(tmp_path, {"enter_evaluations": 2, "exit_evaluations": 3})
    override_path = tmp_path / "seasons" / "test" / "overrides.yaml"
    override_path.parent.mkdir(parents=True)
    override_path.write_text(
        yaml.safe_dump({"enemy": {"enter_evaluations": 4, "exit_evaluations": 5}}),
        encoding="utf-8",
    )
    assert load_enemy_config(tmp_path, "test") == EnemyConfig(4, 5, 2, 3)

    override_path.write_text(yaml.safe_dump({"enemy": ["not", "a", "mapping"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="season override 'enemy' must be a mapping"):
        load_enemy_config(tmp_path, "test")
