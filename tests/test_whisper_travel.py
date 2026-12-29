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


def test_wait_for_choice_then_shortcut():
    import io
    import json
    from pathlib import Path
    from d4_bot.planner import WhisperChoice
    from d4_bot.processors.whisper_select import WhisperSelectSkill, WhisperSelectState
    from d4_bot.whisper_select_config import load_whisper_select_config
    from map_sim import MapSimulator
    from test_whisper_select import hover

    sim = MapSimulator()
    config = load_whisper_select_config(Path(__file__).resolve().parents[1] / "configs", "s14")
    log = io.StringIO()
    survey = WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag,
                                allow_select=True, survey_stop_after_accepts=1, log_stream=log)
    survey.outcome = "surveyed"
    survey.survey = [{"index": 0, "position_far": [918, 540], "title": "Cull A", "visited": True,
                      "accepted": True}]
    survey._survey_index = 0
    survey._fresh_from = 10
    survey._select_fresh_from = 10
    survey.record = {"title": "Cull A", "travel_mode": "walk"}
    survey.visits = 2
    survey.rejects = [{"reason": "expiry_unread"}]
    class Planner:
        calls = 0
        def choose_whisper(self, result):
            self.calls += 1
            return None if self.calls < 3 else WhisperChoice(0, "first_accepted")
    planner = Planner()
    def factory(*, target):
        return WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag,
                                  allow_select=True, target=target)
    pair = WhisperToWaypoint(survey, SimpleNamespace(stop_after_dialog=False, record={}),
                             planner=planner, select_factory=factory)
    def tick(i, card):
        return pair.step(StampedFrame(i, i / 10, None),
                         SimpleNamespace(map_hover=card, screen_mode="MAP", screen_mode_frame_id=i,
                                         map_icons=None), {})
    assert tick(10, hover(10, title="Cull A")) is None
    assert tick(11, hover(11, title="Cull A")) is None
    assert pair.select is survey and sim.survival.expected_absence_until > 1.1
    assert tick(12, hover(12, title=" CULL  A ")) is None
    assert pair.select.state == WhisperSelectState.SELECT
    assert pair.select.visits == 2 and pair.select.rejects == survey.rejects
    assert tick(13, hover(13, title="Cull A")).payload["button_1"] == 1
    assert json.loads(log.getvalue()) == {"event": "whisper_choice", "index": 0,
                                          "reason": "first_accepted", "candidates": 1}


def test_choice_of_non_hovered_candidate_repans(monkeypatch):
    from pathlib import Path
    from d4_bot.planner import RulePlanner
    from d4_bot.processors.whisper_select import WhisperSelectSkill, WhisperSelectState
    from d4_bot.whisper_select_config import load_whisper_select_config
    from map_sim import MapSimulator
    from d4_bot.processors import whisper_select as module
    from test_whisper_select import hover, icon, step

    sim = MapSimulator()
    config = load_whisper_select_config(Path(__file__).resolve().parents[1] / "configs", "s14")
    survey = WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag,
                                allow_select=True, survey_stop_after_accepts=2)
    survey.outcome = "surveyed"
    survey.survey = [{"index": 0, "position_far": [700, 500], "title": "Cull A", "accepted": True},
                     {"index": 1, "position_far": [918, 540], "title": "Cull B", "accepted": True}]
    survey._survey_index = 1
    survey.visits = 2
    def factory(*, target):
        return WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag,
                                  allow_select=True, target=target)
    pair = WhisperToWaypoint(survey, SimpleNamespace(stop_after_dialog=False, record={}),
                             planner=RulePlanner(), select_factory=factory)
    pair.step(StampedFrame(10, 1, None), SimpleNamespace(map_hover=hover(10, title="Cull B")), {})
    assert pair.select.state == WhisperSelectState.VISIT
    assert pair.select.target["title"] == "Cull A"
    assert pair.select.reject_positions == [(918, 540)]
    class Child:
        outcome = None
        level_taps = sim.config.far_zoom_taps
        rescued = False
        target_position = tuple(sim.config.reticle_center)
        def __init__(self, commands, cfg, survival, latency, kind, selector, **kwargs):
            assert kwargs["reject_positions"] == ((918, 540),)
            self.selector = selector
        def step(self, frame, state, services):
            chosen = self.selector((icon("whisper_fight", 850, 500), icon("whisper_fight", 700, 500)))
            assert (chosen.cx, chosen.cy) == (700, 500)
            self.outcome = "on_target"
        def _fresh_from(self):
            return 11
    monkeypatch.setattr(module, "MapPanSkill", Child)
    step(pair.select, 11)
    step(pair.select, 12, h=hover(12, title="Cull A"))
    step(pair.select, 13, h=hover(13, title="Cull A"))
    assert step(pair.select, 14, h=hover(14, title="Cull A")).payload["button_1"] == 1
    assert pair.select.visits == 3


def test_choice_none_finishes_and_clears_absence():
    from d4_bot.planner import WhisperChoice

    class Survival:
        deadline = None
        def expect_absence_until(self, deadline):
            self.deadline = deadline
        def clear_expected_absence(self):
            self.deadline = None
    survival = Survival()
    survey = SimpleNamespace(allow_select=True, outcome="surveyed", survey=[{"accepted": True}],
                             evidence_path=None, survival=survival, map_pan_config=SimpleNamespace(max_seconds=10),
                             config=SimpleNamespace(read_timeout_seconds=1), log_stream=None,
                             step=lambda *args: None)
    planner = SimpleNamespace(choose_whisper=lambda result: WhisperChoice(None, "none"))
    pair = WhisperToWaypoint(survey, SimpleNamespace(stop_after_dialog=False), planner=planner,
                             select_factory=lambda **kwargs: None)
    assert pair.step(StampedFrame(1, 1, None), SimpleNamespace(), {}) is None
    assert pair.outcome == "no_whisper_found" and survival.deadline is None
