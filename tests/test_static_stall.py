from dataclasses import replace
from types import SimpleNamespace

import pytest
import yaml

from framework.interfaces import StampedFrame
from d4_bot.combat.config import load_combat_config
from d4_bot.detectors.minimap_enemy_dots import ClusterBearing, MinimapEnemyDotsResult
from d4_bot.processors.combat import CombatProcessor, CombatState
from d4_bot.processors.travel import TravelMode, TravelProcessor
from d4_bot.processors.clear import ClearProcessor
from d4_bot.state import GameState, diff
from test_clear import CONFIG as CLEAR_CONFIG
from test_pursuit_exclusion import mode, state
from test_travel_processor import COMMANDS, COMBAT_CONFIG, CONFIG_DIR, HEALTH, LOADOUT, TRAVEL, Rig as TravelRig


CONFIG = replace(COMBAT_CONFIG, static_stall_window_seconds=2, static_distance_tolerance_px=4,
                 static_count_tolerance=1, far_stall_window_seconds=100, engagement_timeout_seconds=1000)
SERVICES = {"capture": SimpleNamespace(fps=60)}


def dots(distance=20, count=2):
    cluster = None if distance is None else ClusterBearing(distance, 0, distance, 1)
    return MinimapEnemyDotsResult(count, count, count > 0, {}, nearest_cluster=cluster)


class Rig:
    def __init__(self, *, latency=0, episodic=True, fps=60, config=CONFIG):
        self.processor = CombatProcessor(None, diff, COMMANDS, LOADOUT, config, latency,
                                         HEALTH.potion_cooldown_s, False,
                                         standalone_survival=not episodic, episodic=episodic)
        self.services = {"capture": SimpleNamespace(fps=fps)}

    def tick(self, i, t, result, *, read=None, bar=False, fill=None):
        s = GameState(i, t, False, i, screen_mode="IN_WORLD", enemy_present=bar,
                      enemy_present_frame_id=i, enemy_nearby=True,
                      enemy_nearby_frame_id=i if read is None else read,
                      minimap_enemy_dots=result, target_bar_fill_px=fill,
                      target_bar_fill_frame_id=i if fill is not None else None)
        self.processor.step(StampedFrame(i, t, None), s, self.services)


def test_static_stall_records_kind_bearing_and_not_timeout():
    rig = Rig()
    rig.tick(0, 0, dots())
    rig.tick(1, 1.99, dots(24, 3))
    assert rig.processor.counters.stalls == 0
    rig.tick(2, 2, dots(24, 3))
    assert rig.processor.last_episode_result == "stalled"
    assert rig.processor.last_stall_kind == "static_dots"
    assert rig.processor.last_stall_bearing == (24, 0)
    assert (rig.processor.static_stalls, rig.processor.far_dot_stalls, rig.processor.bar_stalls) == (1, 0, 0)
    assert rig.processor.counters.stalls == 1
    assert rig.processor.counters.combat_timeouts == 0
    assert not rig.processor.episode_active


@pytest.mark.parametrize("changed", [dots(24.01, 2), dots(20, 4), dots(15.99, 2), dots(20, 0)])
def test_change_past_tolerance_restarts(changed):
    rig = Rig()
    rig.tick(0, 0, dots())
    rig.tick(1, 1.9, changed)
    rig.tick(2, 2, dots())
    assert rig.processor.counters.stalls == 0
    rig.tick(3, 4, dots())
    assert rig.processor.static_stalls == 1


def test_slow_drift_compared_to_first_read():
    rig = Rig()
    for i, t, distance in [(0, 0, 20), (1, 1, 22), (2, 1.9, 24), (3, 2, 25)]:
        rig.tick(i, t, dots(distance))
    assert rig.processor.static_stalls == 0
    rig.tick(4, 4, dots(25))
    assert rig.processor.static_stalls == 1


@pytest.mark.parametrize("missing", [None, dots(None), dots(20, 0)])
def test_missing_or_zero_dots_resets(missing):
    rig = Rig()
    rig.tick(0, 0, dots())
    rig.tick(1, 1.9, missing)
    rig.tick(2, 2, dots())
    rig.tick(3, 3.99, dots())
    assert rig.processor.counters.stalls == 0
    rig.tick(4, 4, dots())
    assert rig.processor.static_stalls == 1


def test_bar_present_resets_static_window():
    rig = Rig()
    rig.tick(0, 0, dots())
    rig.tick(1, 1.9, dots(), bar=True)
    rig.tick(2, 2, dots())
    rig.tick(3, 3.99, dots())
    assert rig.processor.counters.stalls == 0
    rig.tick(4, 4, dots())
    assert rig.processor.static_stalls == 1


def test_pre_latency_and_repeated_or_older_reads_ignored():
    rig = Rig(latency=2)
    rig.tick(10, 0, dots(), read=10)
    rig.tick(11, 5, dots(), read=11)
    rig.tick(12, 6, dots(), read=12)
    rig.tick(13, 9, dots(29), read=12)
    rig.tick(14, 9, None, read=11)
    assert rig.processor.counters.stalls == 0
    rig.tick(15, 9, dots(), read=15)
    assert rig.processor.static_stalls == 1


@pytest.mark.parametrize("fps", [60, 90, 120])
def test_static_window_uses_timestamps(fps):
    rig = Rig(fps=fps)
    rig.tick(0, 0, dots())
    rig.tick(1, 1.99, dots())
    assert rig.processor.static_stalls == 0
    rig.tick(2, 2, dots())
    assert rig.processor.static_stalls == 1


@pytest.mark.parametrize("episodic,result", [(True, None), (False, dots())])
def test_missing_detector_and_standalone_are_inert(episodic, result):
    rig = Rig(episodic=episodic)
    rig.tick(0, 0, result)
    rig.tick(1, 10, result)
    assert rig.processor.combat_state == CombatState.ATTACKING
    assert rig.processor.counters.stalls == 0


def test_far_watchdog_independent_of_static_changes():
    rig = Rig(config=replace(CONFIG, far_stall_window_seconds=2))
    rig.tick(0, 0, dots(40))
    rig.tick(1, 1, dots(45, 4))
    rig.tick(2, 2, dots(50, 6))
    assert rig.processor.last_stall_kind == "far_dot"
    assert (rig.processor.far_dot_stalls, rig.processor.static_stalls) == (1, 0)


def test_static_watchdog_independent_of_far_window_resets():
    rig = Rig(config=replace(CONFIG, far_stall_window_seconds=2, static_stall_window_seconds=3))
    for i, t, distance in [(0, 0, 29), (1, 1, 31), (2, 2, 29), (3, 3, 31)]:
        rig.tick(i, t, dots(distance))
    assert rig.processor.last_stall_kind == "static_dots"
    assert (rig.processor.far_dot_stalls, rig.processor.static_stalls) == (0, 1)


def test_bar_watchdog_independent_of_static():
    rig = Rig(config=replace(CONFIG, stall_window_seconds=2))
    rig.tick(0, 0, dots(20), bar=True, fill=318)
    rig.tick(1, 2, dots(20), bar=True, fill=318)
    assert rig.processor.last_stall_kind == "bar"
    assert (rig.processor.bar_stalls, rig.processor.static_stalls) == (1, 0)


@pytest.mark.parametrize("key", ["static_stall_window_seconds", "static_distance_tolerance_px",
                                  "static_count_tolerance", "minimap_sample_ticks", "minimap_sample_cap"])
@pytest.mark.parametrize("value", [-1, True, float("nan"), float("inf"), "1", None])
def test_config_rejects_invalid_values(key, value):
    with pytest.raises(ValueError, match=key):
        replace(CONFIG, **{key: value})


@pytest.mark.parametrize("key", ["static_stall_window_seconds", "minimap_sample_ticks", "minimap_sample_cap"])
def test_positive_config_rejects_zero(key):
    with pytest.raises(ValueError, match=key):
        replace(CONFIG, **{key: 0})


@pytest.mark.parametrize("key", ["static_count_tolerance", "minimap_sample_ticks", "minimap_sample_cap"])
def test_integer_config_rejects_fraction(key):
    with pytest.raises(ValueError, match=key):
        replace(CONFIG, **{key: 1.5})


@pytest.mark.parametrize("key", ["static_stall_window_seconds", "static_distance_tolerance_px",
                                  "static_count_tolerance", "minimap_sample_ticks", "minimap_sample_cap"])
def test_config_keys_required(tmp_path, key):
    values = yaml.safe_load((CONFIG_DIR / "combat.yaml").read_text(encoding="utf-8"))
    del values["combat"][key]
    (tmp_path / "combat.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_combat_config(tmp_path, "s09")


@pytest.mark.parametrize("clear", [False, True])
def test_static_stall_notifies_and_suppresses_travel_and_clear(clear):
    rig = TravelRig(combat_config=replace(CONFIG, stall_ignore_seconds=5),
                    travel=replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=0))
    pursue = mode() if clear else rig.non_fight
    calls = []
    if not clear:
        pursue.note_stall = lambda bearing, timestamp: calls.append((bearing, timestamp))
    travel = TravelProcessor(None, pursue, rig.combat, rig.survival,
                             replace(TRAVEL, min_navigate_dwell_ticks=0, reengage_cooldown_ticks=0), 0)
    processor = ClearProcessor(None, travel, CLEAR_CONFIG) if clear else travel
    for i, t in [(0, 0), (1, 2)]:
        s = state(i, t, [(20, 0, "red")], enemy=True)
        processor.step(StampedFrame(i, t, None), s, SERVICES)
    assert rig.combat.last_stall_kind == "static_dots"
    assert travel.mode == TravelMode.NAVIGATE
    if clear:
        assert pursue.pursuit_exclusions == 1
        assert not pursue.targetable_red(state(2, 3, [(20, 0, "red")], enemy=True), 3)
    else:
        assert calls == [((20, 0), 2)]
    s = state(2, 3, [(20, 0, "red")], enemy=True)
    processor.step(StampedFrame(2, 3, None), s, SERVICES)
    assert travel.mode == TravelMode.NAVIGATE
    s = state(3, 3.1, [(20, 0, "red")], enemy=True, health="LOW")
    processor.step(StampedFrame(3, 3.1, None), s, SERVICES)
    assert travel.mode == TravelMode.FIGHT
