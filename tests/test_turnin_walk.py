from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import pytest
import yaml

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.interact_label import InteractLabelDetector, InteractLabelResult
from d4_bot.state import GameState
from d4_bot.turnin_walk import WalkState, load_walk_config, next_walk_action
from framework.interfaces import Action, StampedFrame
from turnin_test_helpers import TEST_WALK_SEGMENTS, use_test_walk_segments


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"


def config():
    return replace(load_walk_config(CONFIG / "turnin.yaml", CONFIG / "buttons.yaml"), segments=TEST_WALK_SEGMENTS)


def test_shipped_turnin_config_walk_segments_validate() -> None:
    config = load_walk_config(CONFIG / "turnin.yaml", CONFIG / "buttons.yaml")
    assert config.segments
    assert all(-180 <= segment.heading_deg <= 180 and segment.seconds > 0 for segment in config.segments)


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
