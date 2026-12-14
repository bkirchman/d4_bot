from types import SimpleNamespace

from framework.interfaces import StampedFrame
from d4_bot.processors.whisper_travel import WhisperToWaypoint


def test_walk_closes_then_waits_for_fresh_world():
    class Survival:
        def expect_absence_until(self, timestamp):
            pass
        def clear_expected_absence(self):
            pass
    class Commands:
        def get(self, name):
            assert name == "press_b"
            return lambda: {"button_2": 1}
    class Select:
        allow_select = True
        outcome = None
        record = {"travel_mode": "walk"}
        latency_frames = 2
        map_pan_config = SimpleNamespace(loop_margin_frames=1)
        survival = Survival()
        commands = Commands()
        def step(self, frame, state, services):
            self.outcome = "selected"
    waypoint = SimpleNamespace(stop_after_dialog=False, record={}, town=SimpleNamespace(confirm_timeout_seconds=5))
    pair = WhisperToWaypoint(Select(), waypoint)
    def tick(i, mode="MAP", read=None):
        return pair.step(StampedFrame(i, i / 10, None),
                         SimpleNamespace(screen_mode=mode, screen_mode_frame_id=i if read is None else read), {})
    tick(0)
    assert tick(1).payload == {"button_2": 1}
    assert pair.last_press_kind == "direct_walk_close"
    tick(4, "IN_WORLD", 3)
    assert pair.outcome is None
    tick(5, "IN_WORLD")
    assert pair.outcome == "walk"

def test_seed_bearing_from_far_positions():
    import pytest
    def pair(select_record, waypoint_record):
        select = SimpleNamespace(record=select_record)
        return WhisperToWaypoint(select, SimpleNamespace(record=waypoint_record))
    teleport = pair({"travel_mode": "teleport", "whisper_far": [918.0, 540.0]}, {"travel_far": [905.0, 613.0]})
    assert teleport.seed_bearing == (13.0, -73.0)
    assert teleport.record["seed_length"] == pytest.approx(74.15, abs=0.01)
    walk = pair({"travel_mode": "walk", "whisper_far": [918.0, 540.0], "player_far": [900.0, 560.0]},
                {"travel_far": [0.0, 0.0]})
    assert walk.seed_bearing == (18.0, -20.0)
    assert pair({"travel_mode": "teleport", "whisper_far": [1.0, 1.0]}, {"travel_far": None}).seed_bearing is None
    assert pair({"travel_mode": "walk", "whisper_far": None, "player_far": [1.0, 1.0]}, {}).seed_bearing is None
    assert pair(None, {}).record["seed_bearing"] is None
