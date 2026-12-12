from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import pytest
import yaml

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.interact_label import InteractLabelDetector, InteractLabelResult
from d4_bot.detectors.minimap_crow import MinimapCrowResult
from d4_bot.state import GameState
from d4_bot.turnin_walk import WalkState, load_walk_config, next_walk_action
from framework.interfaces import Action, StampedFrame
from turnin_test_helpers import TEST_CREEP_CONFIG, TEST_WALK_SEGMENTS, use_test_walk_segments


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


def config():
    cfg = load_walk_config(CONFIG / "turnin.yaml", CONFIG / "buttons.yaml")
    return replace(cfg, mode="timed", segments=TEST_WALK_SEGMENTS, creep=replace(cfg.creep, enabled=False))


def test_shipped_turnin_config_walk_segments_validate() -> None:
    config = load_walk_config(CONFIG / "turnin.yaml", CONFIG / "buttons.yaml")
    assert config.segments
    assert all(-180 <= segment.heading_deg <= 180 and segment.seconds > 0 for segment in config.segments)


@pytest.mark.parametrize("speed", [0.6, 1.6])
def test_crow_walk_at_different_speeds(speed):
    cfg = replace(load_walk_config(CONFIG / "turnin.yaml", CONFIG / "buttons.yaml"), settle_seconds=0)
    walk = WalkState()
    x, y = -100.0, 15.0
    pending = None
    reached = set()
    for frame in range(6000):
        t = frame / 60
        if pending and t >= pending[0]:
            _, px, py, duration = pending
            x -= px / 100 * 32 * speed * duration / 1000
            y -= py / 100 * 32 * speed * duration / 1000
            pending = None
        crow = MinimapCrowResult(x, y, .9, frame)
        snapshot = GameState(frame, t, False, frame, minimap_crow=crow)
        action, walk = next_walk_action(snapshot, walk, cfg, 6, 3)
        reached.add(walk.segment_index)
        if walk.phase == "creep":
            break
        assert walk.phase not in ("walk_blocked", "icon_lost", "crow_icon_missing")
        if isinstance(action, Action):
            assert pending is None
            p = action.payload
            pending = (t + p["move_duration"] / 1000, p["move_x"], p["move_y"], p["move_duration"])
    assert walk.phase == "creep" and set(range(1, len(cfg.checkpoints) + 1)) <= reached
    fresh = walk.last_command_frame_id + 9
    action, walk = next_walk_action(state(fresh, t + 1, fresh), walk, cfg, 6, 3)
    assert isinstance(action, Action) and walk.phase == "arrived"


def test_crow_stall_tries_both_offsets_then_fails():
    cfg = replace(load_walk_config(CONFIG / "turnin.yaml", CONFIG / "buttons.yaml"),
                  settle_seconds=0, progress_window_seconds=.5)
    walk = WalkState()
    vectors = set()
    for i in range(200):
        s = GameState(i, i / 20, False, i, minimap_crow=MinimapCrowResult(-100, 15, .9, i))
        action, walk = next_walk_action(s, walk, cfg, 2, 1)
        if isinstance(action, Action) and action.payload["move_x"]:
            vectors.add((action.payload["move_x"], action.payload["move_y"]))
        if walk.phase == "walk_blocked":
            break
    assert walk.phase == "walk_blocked" and len(vectors) == 3


def test_crow_missing_and_freshness_guards():
    cfg = replace(load_walk_config(CONFIG / "turnin.yaml", CONFIG / "buttons.yaml"),
                  settle_seconds=0, icon_lost_seconds=.5)
    walk = WalkState()
    _, walk = next_walk_action(state(0, 0), walk, cfg, 3, 2)
    action, walk = next_walk_action(state(10, .5), walk, cfg, 3, 2)
    assert isinstance(action, Action) and walk.phase == "crow_icon_missing"
    walk = WalkState()
    s = GameState(10, 0, False, 10, minimap_crow=MinimapCrowResult(-100, 15, .9, 10))
    action, walk = next_walk_action(s, walk, cfg, 3, 2)
    assert isinstance(action, Action)
    stale = GameState(15, .3, False, 15, minimap_crow=MinimapCrowResult(-90, 15, .9, 14))
    assert next_walk_action(stale, walk, cfg, 3, 2)[0] is None
    action, walk = next_walk_action(state(30, .6), walk, cfg, 3, 2)
    assert isinstance(action, Action) and walk.phase == "icon_lost"


@pytest.mark.parametrize(("key", "value"), [
    ("mode", "unknown"), ("checkpoints", []), ("checkpoints", [{"dx": 0, "dy": 0, "radius_px": 0}]),
    ("min_progress_px", 0), ("progress_window_seconds", -1), ("icon_lost_seconds", float("nan")),
])
def test_invalid_crow_walk_config(tmp_path, key, value):
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text())
    data["walk"][key] = value
    path = tmp_path / "turnin.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        load_walk_config(path, CONFIG / "buttons.yaml")


def test_crow_at_center_without_label_eventually_fails():
    cfg = replace(load_walk_config(CONFIG / "turnin.yaml", CONFIG / "buttons.yaml"),
                  settle_seconds=0, progress_window_seconds=.5)
    walk = WalkState(phase="creep", arrival_start_timestamp=0, arrival_start_frame_id=0,
                     creep_start_timestamp=0)
    for i in range(100):
        s = GameState(i, i / 10, False, i, minimap_crow=MinimapCrowResult(0, 0, .9, i))
        _, walk = next_walk_action(s, walk, cfg, 0)
        if walk.phase == "walk_blocked":
            break
    assert walk.phase == "walk_blocked"


def state(frame: int, timestamp: float, read: int | None = None, present: bool = True) -> GameState:
    label = InteractLabelResult(present, 820 if present else None, 122 if present else None, 0.9, read) if read is not None else None
    return GameState(frame, timestamp, False, frame, interact_label=label, interact_label_frame_id=read)


def test_settle_segment_sequence_and_not_found() -> None:
    cfg = config()
    walk = WalkState()
    result, walk = next_walk_action(state(0, 0), walk, cfg, 3)
    assert result is None and walk.phase == "settle"
    result, walk = next_walk_action(state(1, 2.9), walk, cfg, 3)
    assert result is None
    result, walk = next_walk_action(state(2, 3.0), walk, cfg, 3)
    assert isinstance(result, Action) and result.payload == {"move_x": -87, "move_y": 50, "move_duration": 200}
    assert walk.segment_index == 0 and walk.last_command_frame_id == 2
    result, walk = next_walk_action(state(3, 4.0), walk, cfg, 3)
    assert isinstance(result, Action) and result.payload == {"move_x": -87, "move_y": 50, "move_duration": 200}
    result, walk = next_walk_action(state(4, 4.21), walk, cfg, 3)
    assert isinstance(result, Action) and result.payload == {"move_x": -100, "move_y": 0, "move_duration": 200}
    result, walk = next_walk_action(state(5, 5.42), walk, cfg, 3)
    assert isinstance(result, Action) and result.payload == {"move_x": -91, "move_y": -42, "move_duration": 200}
    result, walk = next_walk_action(state(6, 6.53), walk, cfg, 3)
    assert isinstance(result, Action) and result.payload == {"move_x": 0, "move_y": 0, "move_duration": 400}
    assert walk.phase == "extra"
    result, walk = next_walk_action(state(7, 8.52), walk, cfg, 3)
    assert result is None
    result, walk = next_walk_action(state(8, 8.54), walk, cfg, 3)
    assert result == "not_found"
    assert next_walk_action(state(9, 9), walk, cfg, 3)[0] == "not_found"


def test_fresh_label_stops_before_reporting_arrived() -> None:
    cfg = config()
    _, walk = next_walk_action(state(0, 0), WalkState(), cfg, 3)
    action, walk = next_walk_action(state(10, 3.0), walk, cfg, 3)
    assert isinstance(action, Action)
    action, walk = next_walk_action(state(12, 3.05, 12), walk, cfg, 3)
    assert action is None and walk.phase == "walk"
    action, walk = next_walk_action(state(13, 3.1, 13), walk, cfg, 3)
    assert isinstance(action, Action) and action.payload == {"move_x": 0, "move_y": 0, "move_duration": 400}
    assert walk.phase == "arrived"
    assert next_walk_action(state(14, 3.3), walk, cfg, 3)[0] == "arrived"


def test_settle_label_freshness_and_absent_reads() -> None:
    cfg = config()
    _, walk = next_walk_action(state(10, 0, 9), WalkState(), cfg, 3)
    outcome, walk = next_walk_action(state(11, 0.5, 10, False), walk, cfg, 3)
    assert outcome is None
    outcome, walk = next_walk_action(state(12, 1, 11), walk, cfg, 3)
    assert isinstance(outcome, Action) and walk.phase == "arrived"


def test_recorded_waypoint_prompt_does_not_arrive() -> None:
    path = ROOT / "frames" / "wl_w3_tree_turnin" / "frames" / "frame_00000970.jpg"
    if not path.exists():
        pytest.skip("recorded waypoint frame not available")
    frame = cv2.imread(str(path))
    detector = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {},
                               include=["interact_label"])["interact_label"]
    assert isinstance(detector, InteractLabelDetector)
    result = detector.update(StampedFrame(0, 0, frame))
    assert result is not None and not result.present
    snapshot = GameState(0, 0, False, 0, interact_label=result, interact_label_frame_id=0)
    outcome, walk = next_walk_action(snapshot, WalkState(), config(), 0)
    assert outcome is None and walk.phase == "settle"


def test_freshness_resets_for_each_movement_segment() -> None:
    cfg = config()
    _, walk = next_walk_action(state(0, 0), WalkState(), cfg, 3)
    _, walk = next_walk_action(state(10, 3), walk, cfg, 3)
    _, walk = next_walk_action(state(20, 4.21), walk, cfg, 3)
    outcome, walk = next_walk_action(state(22, 4.3, 19), walk, cfg, 3)
    assert outcome is None
    outcome, walk = next_walk_action(state(23, 4.4, 23), walk, cfg, 3)
    assert isinstance(outcome, Action) and walk.phase == "arrived"


def test_freshness_uses_latest_burst_and_label_wins_at_resend_boundary() -> None:
    cfg = config()
    _, walk = next_walk_action(state(0, 0), WalkState(), cfg, 3)
    _, walk = next_walk_action(state(10, 3), walk, cfg, 3)
    action, walk = next_walk_action(state(16, 3.1), walk, cfg, 3)
    assert isinstance(action, Action) and walk.last_command_frame_id == 16
    action, walk = next_walk_action(state(18, 3.15, 18), walk, cfg, 3)
    assert action is None
    action, walk = next_walk_action(state(19, 3.2, 19), walk, cfg, 3)
    assert isinstance(action, Action) and action.payload == {"move_x": 0, "move_y": 0, "move_duration": 400}
    assert walk.phase == "arrived"


def test_burst_cadence_uses_last_actual_issue_and_segment_end_takes_precedence() -> None:
    cfg = config()
    _, walk = next_walk_action(state(0, 0), WalkState(), cfg, 0)
    action, walk = next_walk_action(state(1, 3.0), walk, cfg, 0)
    assert isinstance(action, Action)
    action, walk = next_walk_action(state(2, 3.09), walk, cfg, 0)
    assert action is None
    action, walk = next_walk_action(state(3, 3.13), walk, cfg, 0)
    assert isinstance(action, Action) and walk.last_issue_timestamp == 3.13
    action, walk = next_walk_action(state(4, 3.22), walk, cfg, 0)
    assert action is None
    action, walk = next_walk_action(state(5, 3.23), walk, cfg, 0)
    assert isinstance(action, Action)
    action, walk = next_walk_action(state(6, 4.2), walk, cfg, 0)
    assert isinstance(action, Action) and action.payload == {"move_x": -100, "move_y": 0, "move_duration": 200}
    assert walk.segment_index == 1 and walk.segment_start_timestamp == 4.2


def test_stale_mismatched_and_future_reads_ignored() -> None:
    cfg = config()
    _, walk = next_walk_action(state(0, 0), WalkState(), cfg, 3)
    _, walk = next_walk_action(state(10, 3), walk, cfg, 3)
    for snapshot in (state(14, 3.05, 12), state(14, 3.05, 15),
                     replace(state(14, 3.05, 13), interact_label_frame_id=14)):
        assert next_walk_action(snapshot, walk, cfg, 3)[0] is None


@pytest.mark.parametrize("fps", [30, 60])
def test_fps_independent_route_and_no_a(fps: int) -> None:
    cfg = config()
    walk = WalkState()
    commands = []
    outcome = None
    for frame in range(fps * 12):
        outcome, walk = next_walk_action(state(frame, frame / fps), walk, cfg, 3)
        if isinstance(outcome, Action):
            commands.append(outcome.payload)
            assert all(not key.startswith("button_") for key in outcome.payload)
        if outcome == "not_found":
            break
    assert outcome == "not_found"
    assert [(p["move_x"], p["move_y"]) for p in commands] == (
        [(-87, 50)] * 12 + [(-100, 0)] * 12 + [(-91, -42)] * 11 + [(0, 0)]
    )
    assert [p["move_duration"] for p in commands] == [200] * 35 + [400]
    assert 8.5 <= frame / fps <= 8.7


@pytest.mark.parametrize(("key", "value"), [
    ("segments", []), ("segments", None), ("segments", [1]), ("settle_seconds", -1),
    ("extra_seconds", float("nan")), ("extra_seconds", True), ("stick_magnitude", 0),
    ("stick_magnitude", 101), ("steering_command", "press_a"), ("steering_command", "missing"),
    ("burst_ms", 0), ("burst_ms", True), ("burst_ms", 200.0), ("burst_ms", 2147483648),
    ("resend_seconds", 0), ("resend_seconds", True), ("resend_seconds", float("nan")),
    ("resend_seconds", 0.2), ("resend_seconds", float("inf")),
])
def test_invalid_walk_config(tmp_path: Path, key: str, value: object) -> None:
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text(encoding="utf-8"))
    use_test_walk_segments(data)
    data["walk"][key] = value
    path = tmp_path / "turnin.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_walk_config(path, CONFIG / "buttons.yaml")


@pytest.mark.parametrize(("key", "value"), [
    ("heading_deg", -181), ("heading_deg", 181), ("heading_deg", True), ("heading_deg", float("nan")),
    ("seconds", 0), ("seconds", -1), ("seconds", 0.0001), ("seconds", float("inf")),
])
def test_invalid_segment_config(tmp_path: Path, key: str, value: object) -> None:
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text(encoding="utf-8"))
    use_test_walk_segments(data)
    data["walk"]["segments"][0][key] = value
    path = tmp_path / "turnin.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_walk_config(path, CONFIG / "buttons.yaml")


@pytest.mark.parametrize("key", ["segments", "settle_seconds", "extra_seconds", "stick_magnitude", "steering_command",
                                 "burst_ms", "resend_seconds"])
def test_required_walk_config(tmp_path: Path, key: str) -> None:
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text(encoding="utf-8"))
    use_test_walk_segments(data)
    del data["walk"][key]
    path = tmp_path / "turnin.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_walk_config(path, CONFIG / "buttons.yaml")


@pytest.mark.parametrize("key", ["heading_deg", "seconds"])
def test_required_segment_keys(tmp_path: Path, key: str) -> None:
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text(encoding="utf-8"))
    use_test_walk_segments(data)
    del data["walk"]["segments"][0][key]
    path = tmp_path / "turnin.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_walk_config(path, CONFIG / "buttons.yaml")


@pytest.mark.parametrize("latency", [-1, True, 1.5])
def test_invalid_latency(latency: int) -> None:
    with pytest.raises(ValueError, match="latency_frames"):
        next_walk_action(state(0, 0), WalkState(), config(), latency)


def test_nonmonotonic_timestamp_rejected() -> None:
    _, walk = next_walk_action(state(0, 5), WalkState(), config(), 0)
    with pytest.raises(ValueError, match="timestamp"):
        next_walk_action(state(1, 4), walk, config(), 0)


def creep_config():
    cfg = config()
    return replace(cfg, creep=TEST_CREEP_CONFIG)


def start_creep():
    cfg = creep_config()
    walk = WalkState()
    for frame, timestamp in ((0, 0), (10, 3), (20, 4.2), (30, 5.4)):
        _, walk = next_walk_action(state(frame, timestamp), walk, cfg, 3)
    action, walk = next_walk_action(state(40, 6.5), walk, cfg, 3)
    return cfg, action, walk


def test_creep_starts_after_last_segment_with_one_burst() -> None:
    cfg, action, walk = start_creep()
    assert isinstance(action, Action)
    assert action.payload == {"move_x": -98, "move_y": -17, "move_duration": 100}
    assert walk.phase == "creep" and walk.creep_step_count == 1
    for frame, timestamp in ((41, 6.55), (42, 6.7), (43, 6.84)):
        action, walk = next_walk_action(state(frame, timestamp), walk, cfg, 3)
        assert action is None and walk.creep_step_count == 1
    action, walk = next_walk_action(state(44, 6.85), walk, cfg, 3)
    assert isinstance(action, Action) and action.payload["move_duration"] == 100
    assert walk.creep_step_count == 2


@pytest.mark.parametrize("later", [False, True])
def test_creep_arrives_on_fresh_read_in_first_or_later_window(later: bool) -> None:
    cfg, _, walk = start_creep()
    if later:
        _, walk = next_walk_action(state(50, 6.85), walk, cfg, 3)
        frame, timestamp = 53, 6.9
    else:
        frame, timestamp = 43, 6.55
    action, walk = next_walk_action(state(frame, timestamp, frame), walk, cfg, 3)
    assert isinstance(action, Action) and action.payload == {
        "move_x": 0, "move_y": 0, "move_duration": cfg.neutral_duration_ms,
    }
    assert walk.phase == "arrived"
    assert next_walk_action(state(frame + 1, timestamp + 0.1), walk, cfg, 3)[0] == "arrived"


def test_creep_ignores_stale_read_and_waits_for_latency() -> None:
    cfg, _, walk = start_creep()
    action, walk = next_walk_action(state(42, 6.9, 42), walk, cfg, 3)
    assert action is None and walk.creep_step_count == 1
    action, walk = next_walk_action(state(43, 6.91, 42), walk, cfg, 3)
    assert isinstance(action, Action) and walk.creep_step_count == 2
    action, walk = next_walk_action(state(46, 7.0, 45), walk, cfg, 3)
    assert action is None and walk.phase == "creep"


def test_creep_exhausted_neutral_precedes_terminal_value() -> None:
    cfg, _, walk = start_creep()
    action, walk = next_walk_action(state(100, 9.5), walk, cfg, 3)
    assert isinstance(action, Action) and action.payload == {
        "move_x": 0, "move_y": 0, "move_duration": cfg.neutral_duration_ms,
    }
    assert walk.phase == "creep_exhausted"
    assert next_walk_action(state(101, 9.6, 101), walk, cfg, 3)[0] == "creep_exhausted"


def test_creep_cap_rejects_late_label_but_accepts_label_before_cap() -> None:
    cfg, _, walk = start_creep()
    before, before_state = next_walk_action(state(100, 9.49, 100), walk, cfg, 3)
    assert isinstance(before, Action) and before_state.phase == "arrived"
    at_cap, capped = next_walk_action(state(100, 9.5, 100), walk, cfg, 3)
    assert isinstance(at_cap, Action) and capped.phase == "creep_exhausted"
    assert next_walk_action(state(101, 9.51), capped, cfg, 3)[0] == "creep_exhausted"


@pytest.mark.parametrize("fps", [30, 60])
def test_creep_fps_independent_windows_and_cap(fps: int) -> None:
    cfg = replace(creep_config(), settle_seconds=0)
    cfg = replace(cfg, segments=(replace(cfg.segments[0], seconds=0.1),))
    walk = WalkState()
    bursts = []
    neutral = []
    for frame in range(fps * 5):
        action, walk = next_walk_action(state(frame, frame / fps), walk, cfg, 3)
        if isinstance(action, Action):
            if action.payload["move_duration"] == cfg.creep.burst_ms:
                bursts.append(frame / fps)
            elif action.payload["move_x"] == action.payload["move_y"] == 0:
                neutral.append(frame / fps)
        if action == "creep_exhausted":
            break
    assert action == "creep_exhausted"
    assert len(bursts) == 9
    assert all(0.35 - 1e-9 <= b - a <= 0.35 + 1 / fps + 1e-9 for a, b in zip(bursts, bursts[1:]))
    assert neutral == [pytest.approx(3.1)]
    assert walk.creep_step_count == 9


@pytest.mark.parametrize(("key", "value"), [
    ("enabled", 1), ("enabled", None), ("heading_deg", -181), ("heading_deg", 181),
    ("heading_deg", True), ("heading_deg", float("nan")), ("heading_deg", float("inf")),
    ("burst_ms", 0), ("burst_ms", 2147483648), ("burst_ms", True), ("burst_ms", 100.0),
    ("observe_seconds", 0), ("observe_seconds", -1), ("observe_seconds", True),
    ("observe_seconds", float("nan")), ("observe_seconds", float("inf")),
    ("max_seconds", 0), ("max_seconds", -1), ("max_seconds", True),
    ("max_seconds", float("nan")), ("max_seconds", float("inf")),
])
def test_invalid_creep_config(tmp_path: Path, key: str, value: object) -> None:
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text(encoding="utf-8"))
    data["walk"]["creep"][key] = value
    path = tmp_path / "turnin.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_walk_config(path, CONFIG / "buttons.yaml")


@pytest.mark.parametrize("key", ["enabled", "heading_deg", "burst_ms", "observe_seconds", "max_seconds"])
def test_required_creep_config_keys(tmp_path: Path, key: str) -> None:
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text(encoding="utf-8"))
    del data["walk"]["creep"][key]
    path = tmp_path / "turnin.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match=key):
        load_walk_config(path, CONFIG / "buttons.yaml")


@pytest.mark.parametrize("value", [None, [], False])
def test_creep_config_requires_mapping(tmp_path: Path, value: object) -> None:
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text(encoding="utf-8"))
    data["walk"]["creep"] = value
    path = tmp_path / "turnin.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="creep"):
        load_walk_config(path, CONFIG / "buttons.yaml")


def test_creep_config_block_is_required(tmp_path: Path) -> None:
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text(encoding="utf-8"))
    del data["walk"]["creep"]
    path = tmp_path / "turnin.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="creep"):
        load_walk_config(path, CONFIG / "buttons.yaml")


def test_creep_config_accepts_boundaries(tmp_path: Path) -> None:
    data = yaml.safe_load((CONFIG / "turnin.yaml").read_text(encoding="utf-8"))
    path = tmp_path / "turnin.yaml"
    for heading in (-180, 180):
        for duration in (1, 2147483647):
            data["walk"]["creep"].update(heading_deg=heading, burst_ms=duration)
            path.write_text(yaml.safe_dump(data), encoding="utf-8")
            creep = load_walk_config(path, CONFIG / "buttons.yaml").creep
            assert creep.heading_deg == heading and creep.burst_ms == duration
