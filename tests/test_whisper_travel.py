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
