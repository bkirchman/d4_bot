from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest
import yaml

from framework.interfaces import StampedFrame
from d4_bot.combat.config import load_combat_config
from d4_bot.detectors import build_detectors, load_rois, load_season_overrides
from d4_bot.detectors.minimap_enemy_dots import ClusterBearing, MinimapEnemyDotsResult
from d4_bot.enemy import load_enemy_config
from d4_bot.health import load_health_config
from d4_bot.processors.combat import CombatProcessor, CombatState
from d4_bot.state import GameState, GameStateUpdater, diff
from test_travel_processor import COMMANDS, COMBAT_CONFIG, CONFIG_DIR, HEALTH, LOADOUT


CONFIG = replace(COMBAT_CONFIG, far_stall_window_seconds=2, stall_window_seconds=2,
                 engagement_timeout_seconds=1000)


def dots(distance=40):
    cluster = None if distance is None else ClusterBearing(distance, 0, distance, 1)
    return MinimapEnemyDotsResult(1, 1, True, {}, nearest_cluster=cluster)


class Rig:
    def __init__(self, latency=0, episodic=True, fps=60):
        self.processor = CombatProcessor(None, diff, COMMANDS, LOADOUT, CONFIG, latency,
                                         HEALTH.potion_cooldown_s, False,
                                         standalone_survival=not episodic, episodic=episodic)
        self.services = {"capture": SimpleNamespace(fps=fps)}

    def tick(self, i, t, result, read=None, bar=False, fill=None):
        state = GameState(i, t, False, i, screen_mode="IN_WORLD", enemy_present=bar,
                          enemy_present_frame_id=i, enemy_nearby=True,
                          enemy_nearby_frame_id=i if read is None else read,
                          minimap_enemy_dots=result, target_bar_fill_px=fill,
                          target_bar_fill_frame_id=i if fill is not None else None)
        self.processor.step(StampedFrame(i, t, None), state, self.services)


def test_far_dot_stalls_and_records_bearing_without_timeout():
    rig = Rig()
    rig.tick(0, 0, dots(30))
    rig.tick(1, 1.99, dots(30))
    assert rig.processor.episode_active
    rig.tick(2, 2, dots(30))
    assert rig.processor.last_episode_result == "stalled"
    assert rig.processor.combat_state == CombatState.IDLE
    assert (rig.processor.counters.stalls, rig.processor.bar_stalls, rig.processor.far_dot_stalls) == (1, 0, 1)
    assert rig.processor.counters.combat_timeouts == 0
    assert rig.processor.last_stall_bearing == (30, 0)
    assert rig.processor.last_stall_kind == "far_dot"


@pytest.mark.parametrize("reset", [dots(29.99), dots(None), None])
def test_near_or_missing_dot_restarts_window(reset):
    rig = Rig()
    rig.tick(0, 0, dots())
    rig.tick(1, 1.9, reset)
    rig.tick(2, 2, dots())
    rig.tick(3, 3.99, dots())
    assert rig.processor.counters.stalls == 0
    rig.tick(4, 4, dots())
    assert rig.processor.far_dot_stalls == 1


def test_bar_present_resets_far_window():
    rig = Rig()
    rig.tick(0, 0, dots())
    rig.tick(1, 1.9, dots(), bar=True)
    rig.tick(2, 2, dots())
    rig.tick(3, 3.99, dots())
    assert rig.processor.counters.stalls == 0
    rig.tick(4, 4, dots())
    assert rig.processor.far_dot_stalls == 1


def test_bar_stall_records_cluster_and_kind():
    rig = Rig()
    rig.tick(0, 0, dots(40), bar=True, fill=318)
    rig.tick(1, 2, dots(40), bar=True, fill=318)
    assert (rig.processor.bar_stalls, rig.processor.far_dot_stalls) == (1, 0)
    assert rig.processor.last_stall_bearing == (40, 0)
    assert rig.processor.last_stall_kind == "bar"


def test_bar_stall_without_cluster_records_unknown_bearing():
    rig = Rig()
    rig.tick(0, 0, None, bar=True, fill=318)
    rig.tick(1, 2, None, bar=True, fill=318)
    assert rig.processor.bar_stalls == 1
    assert rig.processor.last_stall_bearing is None


def test_pre_latency_and_repeated_reads_do_not_advance():
    rig = Rig(latency=2)
    rig.tick(10, 0, dots(), read=10)
    rig.tick(11, 5, dots(), read=11)
    rig.tick(12, 6, dots(), read=12)
    rig.tick(13, 9, dots(), read=12)
    assert rig.processor.counters.stalls == 0
    rig.tick(14, 9, dots(), read=14)
    assert rig.processor.far_dot_stalls == 1


@pytest.mark.parametrize("fps", [60, 90, 120])
def test_far_window_uses_timestamps_at_different_fps(fps):
    rig = Rig(fps=fps)
    rig.tick(0, 0, dots())
    rig.tick(1, 1.99, dots())
    assert rig.processor.counters.stalls == 0
    rig.tick(2, 2, dots())
    assert rig.processor.far_dot_stalls == 1


@pytest.mark.parametrize("episodic,result", [(True, None), (False, dots())])
def test_absent_detector_and_standalone_are_inert(episodic, result):
    rig = Rig(episodic=episodic)
    rig.tick(0, 0, result)
    rig.tick(1, 10, result)
    assert rig.processor.combat_state == CombatState.ATTACKING
    assert rig.processor.counters.stalls == 0


@pytest.mark.parametrize("key", ["far_dot_px", "far_stall_window_seconds"])
@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf"), "1", None])
def test_far_config_rejects_invalid_values(key, value):
    with pytest.raises(ValueError, match=key):
        replace(CONFIG, **{key: value})


@pytest.mark.parametrize("key", ["far_dot_px", "far_stall_window_seconds"])
def test_far_config_keys_required(tmp_path, key):
    values = yaml.safe_load((CONFIG_DIR / "combat.yaml").read_text(encoding="utf-8"))
    del values["combat"][key]
    (tmp_path / "combat.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_combat_config(tmp_path, "s09")


@pytest.mark.parametrize("frame_id", [1100, 1400])
def test_recorded_clear_frames_through_state_updater(frame_id):
    root = Path(__file__).resolve().parents[1]
    folder = root / "frames" / "clear_run_02" / "frames"
    paths = [folder / f"frame_{i:08d}.jpg" for i in range(frame_id - 20, frame_id + 1)]
    if not all(path.exists() for path in paths):
        pytest.skip("recorded clear frames are not present")
    configs = root / "configs"
    detectors = build_detectors(configs / "detectors", load_rois(configs / "rois.yaml"),
                                load_season_overrides(configs, "s09"),
                                include=["minimap_enemy_dots", "target_bar_presence"])
    updater = GameStateUpdater(detectors, load_health_config(configs, "s09"),
                               load_enemy_config(configs, "s09"))
    for i, path in zip(range(frame_id - 20, frame_id + 1), paths):
        image = cv2.imread(str(path))
        assert image is not None
        state = updater.update(StampedFrame(i, i / 60, image))
    assert state.enemy_present is False
    assert state.minimap_enemy_dots is not None
    assert state.minimap_enemy_dots.nearest_cluster is not None
    assert state.minimap_enemy_dots.nearest_cluster.distance >= 30
