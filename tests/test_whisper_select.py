from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from framework.interfaces import StampedFrame
from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.map_legend import MapLegendResult
from d4_bot.detectors.map_icons import Candidate, MapIconsResult
from d4_bot.detectors.phase_gate import PhaseGate
from d4_bot.processors import whisper_select as module
from d4_bot.processors.whisper_select import WhisperSelectSkill, WhisperSelectState, decide
from d4_bot.state import GameState
from d4_bot.whisper_select_config import load_whisper_select_config
from map_sim import MapSimulator

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def sim():
    return MapSimulator()


@pytest.fixture
def config():
    return load_whisper_select_config(ROOT / "configs", "s14")


def icon(kind, x, y, occluded=False):
    return Candidate(kind, "plain", x, y, 1.0, occluded)


def hover(i, title="Cull the Fallen", objective="Slay Fallen: 0/100",
          expiry="Whisper expires in 12 Minutes", kind="whisper", ambiguous=False):
    return MapHoverResult(True, 1, kind, (0, 0, 1, 1), 1, 0, 1, 1, ambiguous,
                          title, objective, expiry, i)


def step(skill, i, *, h=None, icons=(), timestamp=None, screen="MAP", pin="pinned", pin_id=None):
    timestamp = i / 10 if timestamp is None else timestamp
    frame = StampedFrame(i, timestamp, None)
    state = GameState(i, timestamp, False, i, screen_mode=screen, screen_mode_frame_id=i,
                      map_hover=h, map_hover_frame_id=h.frame_id if h else None,
                      map_legend=MapLegendResult(pin, i if pin_id is None else pin_id),
                      map_icons=MapIconsResult(tuple(icons), i), map_icons_frame_id=i)
    return skill.step(frame, state, {"capture": SimpleNamespace(fps=30)})


def make_skill(sim, config, allow=False):
    return WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag, allow_select=allow)


@pytest.mark.parametrize(("title", "objective", "expiry", "accepted", "reason", "minutes"), [
    ("Cull the Fallen", "Slay the Fallen: 0/100", "Whisper expires in 12 Minutes", True, "accepted", 12),
    (" Cull  the Fallen ", "SLAY  the Fallen : 0 / 100", "Whisper expires in 1 Hour", True, "accepted", 60),
    ("Cull A", "S l a y the Fallen : 0 / 100", "8 Minutes", True, "accepted", 8),
    ("Cull A", "Slay A: 0/1", "Whisper expires in 45 Seconds", False, "expiry_short", .75),
    ("Other", "Slay A: 0/1", "8 Minutes", False, "title", 8),
    ("Cull A", "Collect A: 0/1", "8 Minutes", False, "objective", 8),
    ("Cull A", "Slay A: 0/1", None, False, "expiry_unread", None),
    ("Cull A", "Slay the Blood Maiden: 0/1", "Whisper expires in 45Minutes", True, "accepted", 45),
])
def test_decide_table(config, title, objective, expiry, accepted, reason, minutes):
    assert decide(title, objective, expiry, config) == (accepted, reason, minutes)


def test_optional_expiry(config):
    assert decide("Cull A", "Slay A: 0/1", None, replace(config, require_expiry=False)) == (True, "accepted", None)


@pytest.mark.parametrize("expiry,minutes", [
    ("Whisper expires in Minutes", None),
    ("Whisper expires in Hour Minutes", 60),
    ("Whisper expires in Hour 1 Minute", 61),
    ("Whisper expires in 56 Minutes", 56),
    ("Whisper expires in 2 Hours 5 Minutes", 125),
    ("1 Minute", 1), ("7 Minutes", 7), ("45 Seconds", .75),
    ("Minutes", None), (" HOUR  MINUTES ", 60), ("2Hours 5Minutes", 125),
])
def test_live_expiry_parsing(config, expiry, minutes):
    accepted = minutes is not None and minutes >= config.min_expiry_minutes
    reason = "accepted" if accepted else "expiry_unread" if minutes is None else "expiry_short"
    assert decide("Cull A", "Slay A: 0/1", expiry, config) == (accepted, reason, minutes)


@pytest.mark.parametrize("later_digits", [True, False])
def test_digitless_expiry_reader_does_not_agree_before_timeout(sim, config, later_digits):
    import itertools
    import numpy as np
    from framework.contrib.text import ReadPolicy, TextReader, TextRegion

    class Engine:
        def __init__(self):
            self.values = iter(["Whisper expires in Minutes"] * 6 + ["Whisper expires in 56 Minutes"] * 2)

        def read(self, image, allowlist):
            return next(self.values), 1.0

    clock = itertools.count()
    reader = TextReader(Engine(), {"expiry": TextRegion("expiry", (0, 0, 1, 1), ())},
                        ReadPolicy(2, 50), clock=lambda: float(next(clock)))
    skill = make_skill(sim, replace(config, max_visits=1))
    skill.visits = 1
    skill._start_read(StampedFrame(0, 0, None))
    for i in range(1, 7):
        reading = reader.read(StampedFrame(i, i / 10, np.full((1, 1, 3), i, dtype=np.uint8)), "expiry")
        step(skill, i, h=hover(i, expiry=reading.text))
        assert skill.state == WhisperSelectState.READ
        assert "expiry" not in skill._agreed
    if later_digits:
        for i in (7, 8):
            reading = reader.read(StampedFrame(i, i / 10, np.full((1, 1, 3), i, dtype=np.uint8)), "expiry")
            step(skill, i, h=hover(i, expiry=reading.text))
        assert skill.outcome == "accepted_dry"
        assert skill.record["expiry_minutes"] == 56
    else:
        step(skill, 50, timestamp=config.read_timeout_seconds)
        assert skill.outcome == "no_whisper_found"
        assert skill.rejects[0]["reason"] == "expiry_unread"


def test_digitless_hour_expiry_can_agree(sim, config):
    skill = make_skill(sim, config)
    skill._start_read(StampedFrame(0, 0, None))
    for i in (1, 2):
        step(skill, i, h=hover(i, expiry="Whisper expires in Hour Minutes"))
    assert skill.outcome == "accepted_dry"
    assert skill.record["expiry_minutes"] == 60


def test_ranking_same_read_and_no_travel(sim, config):
    skill = make_skill(sim, config)
    a, b = icon("whisper_fight", 10, 0), icon("whisper_fight", 50, 0)
    candidates = (a, b, icon("waypoint", 52, 0), icon("city", 10, 0, True))
    skill._selection_state = GameState(1, 0, False, 1, map_icons=MapIconsResult(candidates, 1), map_icons_frame_id=1)
    assert skill._rank((a, b)) == b
    assert skill._cost == 2
    skill._selection_state = replace(skill._selection_state, map_icons=MapIconsResult((a, b), 2), map_icons_frame_id=2)
    assert skill._rank((a, b)) == a
    assert skill._cost is None
    skill._selection_state = replace(skill._selection_state, map_icons_frame_id=1)
    assert skill._rank((a, b)) is None


def test_visit_reject_shift_and_max_visits(monkeypatch, sim, config):
    chosen = [icon("whisper_fight", 900, 500), icon("whisper_fight", 800, 450)]
    passed = []
    class Child:
        def __init__(self, commands, cfg, survival, latency, kind, selector, **kwargs):
            passed.append(kwargs["reject_positions"])
            self.selector = selector
            self.outcome = None
            self.level_taps = sim.config.far_zoom_taps
            self.rescued = False
            self.target_position = tuple(sim.config.reticle_center)
        def step(self, frame, state, services):
            self.selector((chosen[len(passed) - 1],))
            self.outcome = "on_target"
        def _fresh_from(self):
            return 0
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, replace(config, max_visits=2))
    center = tuple(sim.config.reticle_center)
    step(skill, 0, icons=(chosen[0],))
    step(skill, 1, h=hover(1, kind="other"))
    assert skill.reject_positions == [center]
    step(skill, 2, icons=(chosen[1],))
    assert passed[1] == (center,)
    assert skill.reject_positions == [(center[0] + center[0] - 800, center[1] + center[1] - 450)]
    step(skill, 3, h=hover(3, kind="waypoint"))
    assert skill.outcome == "no_whisper_found"
    assert [r["reason"] for r in skill.rejects] == ["card_changed", "card_changed"]
    assert sim.survival.expected_absence_until is None


def test_failed_visit_is_rejected_then_next_selected(monkeypatch, sim, config):
    passed = []
    chosen = [icon("whisper_fight", 800, 500), icon("whisper_fight", 850, 500)]

    class Child:
        outcome = None
        level_taps = sim.config.far_zoom_taps
        rescued = False
        target_position = (700.0, 500.0)
        def __init__(self, commands, cfg, survival, latency, kind, selector, **kwargs):
            self.index = len(passed)
            passed.append(kwargs["reject_positions"])
            self.selector = selector
        def step(self, frame, state, services):
            self.selector((chosen[self.index],))
            if self.index == 1:
                self.target_position = tuple(sim.config.reticle_center)
            self.outcome = "wrong_card" if self.index == 0 else "on_target"
        def _fresh_from(self):
            return 0

    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, replace(config, max_visits=2), True)
    step(skill, 0, h=hover(0, title="Cull Missed"))
    assert skill.reject_positions == [(700, 500)]
    assert skill.rejects[0]["reason"] == "pan_wrong_card"
    assert skill.rejects[0]["title"] == "Cull Missed"
    step(skill, 1)
    assert passed[1] == ((700, 500),)
    step(skill, 2, h=hover(2))
    step(skill, 3, h=hover(3))
    step(skill, 4, h=hover(4))
    step(skill, 4 + sim.lag + sim.config.loop_margin_frames)
    step(skill, 5 + sim.lag + sim.config.loop_margin_frames)
    assert skill.outcome == "selected"
    event = next(e for e in skill.logs if e["event"] == "visit_failed")
    assert event["child_outcome"] == "wrong_card" and event["reject_count"] == 1


@pytest.mark.parametrize("outcome", ["wrong_card", "target_lost", "no_progress", "pan_timeout"])
def test_failed_rescued_visit_scales_rejects(monkeypatch, sim, config, outcome):
    chosen = icon("whisper_fight", 800, 500)
    class Child:
        level_taps = 4
        target_position = (700.0, 500.0)
        outcome = None
        def __init__(self, commands, cfg, survival, latency, kind, selector, **kwargs):
            self.selector = selector
        def step(self, frame, state, services):
            self.selector((chosen,))
            self.outcome = outcome
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, config)
    skill.reject_positions = [(500.0, 400.0)]
    step(skill, 0)
    ratio = 1 / math.prod(sim.config.zoom_in_expected_ratios[sim.config.far_zoom_taps:4])
    cx, cy = sim.config.reticle_center
    pos_far = (cx + (700 - cx) * ratio, cy + (500 - cy) * ratio)
    assert skill.reject_positions[0] == pytest.approx((500 + pos_far[0] - 800,
                                                       400 + pos_far[1] - 500))
    assert skill.reject_positions[1] == pytest.approx(pos_far)
    assert skill.rejects[0]["title"] is None


@pytest.mark.parametrize(("outcome", "expected"), [("zoom_failed", "pan_failed"), ("map_lost", "map_lost")])
def test_fatal_pan_outcome(monkeypatch, sim, config, outcome, expected):
    class Child:
        def __init__(self, *args, **kwargs):
            self.outcome = None
        def step(self, frame, state, services):
            self.outcome = outcome
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, config)
    step(skill, 0)
    assert skill.outcome == expected


def test_all_wrong_cards_exhaust_visits(monkeypatch, sim, config):
    class Child:
        outcome = None
        level_taps = sim.config.far_zoom_taps
        target_position = (700.0, 500.0)
        def __init__(self, *args, **kwargs):
            self.selector = kwargs["selector"]
        def step(self, frame, state, services):
            self.selector((icon("whisper_fight", 700, 500),))
            self.outcome = "wrong_card"
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, replace(config, max_visits=2))
    step(skill, 0)
    step(skill, 1)
    assert skill.outcome == "no_whisper_found"
    assert [r["reason"] for r in skill.rejects] == ["pan_wrong_card"] * 2


def test_failed_visit_uses_chosen_when_tracking_unknown(monkeypatch, sim, config):
    class Child:
        outcome = None
        level_taps = sim.config.far_zoom_taps + 1
        target_position = None
        def __init__(self, *args, **kwargs):
            self.selector = kwargs["selector"]
        def step(self, frame, state, services):
            self.selector((icon("whisper_fight", 700, 500),))
            self.outcome = "target_lost"
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, config)
    step(skill, 0)
    assert skill.reject_positions == [(700, 500)]


def test_failed_visit_without_position_is_bounded(monkeypatch, sim, config):
    class Child:
        outcome = None
        level_taps = sim.config.far_zoom_taps
        target_position = None
        def __init__(self, *args, **kwargs):
            pass
        def step(self, frame, state, services):
            self.outcome = "target_lost"
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, replace(config, max_visits=1))
    step(skill, 0)
    assert skill.outcome == "no_whisper_found"
    assert skill.reject_positions == []
    assert skill.rejects[0]["position"] is None


def test_rescued_card_reject_scales_previous_positions(sim, config):
    skill = make_skill(sim, config)
    skill.visits = 1
    skill._chosen = (800, 500)
    skill._zoom_level_taps = 4
    skill.reject_positions = [(700, 500)]
    skill._start_read(StampedFrame(0, 0, None))
    step(skill, 1, h=hover(1, kind="other"))
    cx, cy = sim.config.reticle_center
    assert skill.reject_positions[0] == (700, 500)
    assert skill.reject_positions[1] == (cx, cy)


def test_rescued_on_target_then_reject_scales_previous_positions(monkeypatch, sim, config):
    class Child:
        outcome = None
        level_taps = 4
        rescued = True
        target_position = (930.0, 552.0)
        def __init__(self, commands, cfg, survival, latency, kind, selector, **kwargs):
            self.selector = selector
        def step(self, frame, state, services):
            self.selector((icon("whisper_fight", 800, 500),))
            self.outcome = "on_target"
        def _fresh_from(self):
            return 0
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, config)
    skill.reject_positions = [(700, 500)]
    cx, cy = sim.config.reticle_center
    step(skill, 0)
    step(skill, 1, h=hover(1, kind="other"))
    ratio = 1 / math.prod(sim.config.zoom_in_expected_ratios[sim.config.far_zoom_taps:4])
    pos_far = (cx + 12 * ratio, cy + 12 * ratio)
    assert skill.reject_positions[0] == pytest.approx((700 + pos_far[0] - 800,
                                                       500 + pos_far[1] - 500))
    assert skill.reject_positions[1] == pytest.approx(pos_far)


def test_loop_02_reject_drift_stays_in_far_coordinates(monkeypatch, sim, config):
    chosen = [(931, 681), (909, 398)]
    positions = [(920, 551), (918, 528)]
    passed = []
    class Child:
        outcome = None
        level_taps = 2
        def __init__(self, commands, cfg, survival, latency, kind, selector, **kwargs):
            self.index = len(passed)
            passed.append(kwargs["reject_positions"])
            self.selector = selector
            self.target_position = positions[self.index] if self.index < 2 else None
        def step(self, frame, state, services):
            if self.index < 2:
                self.selector((icon("whisper_fight", *chosen[self.index]),))
                self.outcome = "no_progress"
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, replace(config, max_visits=4))
    step(skill, 0)
    step(skill, 1)
    step(skill, 2)
    philios = passed[2][0]
    assert math.dist(philios, (929, 681)) < 40


def test_rescued_pan_level_is_in_record_and_select_log(monkeypatch, sim, config):
    class Child:
        outcome = None
        level_taps = 4
        rescued = True
        target_position = tuple(sim.config.reticle_center)

        def __init__(self, commands, cfg, survival, latency, kind, selector, **kwargs):
            self.selector = selector

        def step(self, frame, state, services):
            self.selector((icon("whisper_fight", 900, 500),))
            self.outcome = "on_target"

        def _fresh_from(self):
            return 1

    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, config, True)
    step(skill, 0)
    step(skill, 1, h=hover(1))
    step(skill, 2, h=hover(2))
    assert skill.record["zoom_level_taps"] == 4 and skill.record["rescued"] is True
    assert step(skill, 3, h=hover(3)).payload["button_1"] == 1
    entry = next(entry for entry in skill.logs if entry["event"] == "a_press")
    assert entry["zoom_level_taps"] == 4 and entry["rescued"] is True


def test_unrescued_near_level_record_and_selection_order(monkeypatch, sim, config):
    class Child:
        outcome = None
        level_taps = sim.config.far_zoom_taps + 1
        rescued = False
        target_position = (930, 540)
        def __init__(self, commands, cfg, survival, latency, kind, selector, **kwargs):
            self.selector = selector
        def step(self, frame, state, services):
            self.selector((icon("whisper_fight", 900, 500),))
            self.outcome = "on_target"
        def _fresh_from(self):
            return 1
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = make_skill(sim, config, True)
    assert step(skill, 0) is None
    assert step(skill, 1, h=hover(1)) is None
    assert step(skill, 2, h=hover(2)) is None
    assert skill.record["zoom_level_taps"] == 2 and skill.record["rescued"] is False
    assert step(skill, 3, h=hover(3)).payload["button_1"] == 1
    assert step(skill, 3 + sim.lag + sim.config.loop_margin_frames) is None
    step(skill, 4 + sim.lag + sim.config.loop_margin_frames)
    assert skill.outcome == "selected"


def test_agreement_and_timeout(sim, config):
    skill = make_skill(sim, config)
    skill.visits = 1
    skill._chosen = (100, 100)
    skill._fresh_from = 5
    skill._start_read(StampedFrame(0, 0, None))
    step(skill, 1, h=hover(1))
    step(skill, 5, h=hover(5, title="CULL  A"))
    step(skill, 6, h=hover(6, title="cull a"))
    assert skill.outcome == "accepted_dry"
    assert skill.record["title"] == "cull a"
    assert not any(e["event"] == "a_press" for e in skill.logs)

    skill = make_skill(sim, replace(config, max_visits=1))
    skill.visits = 1
    skill._chosen = (100, 100)
    skill._start_read(StampedFrame(0, 0, None))
    step(skill, 1, h=hover(1, expiry=None))
    step(skill, 2, h=hover(2, expiry=None))
    step(skill, 50, h=None, timestamp=5)
    assert skill.outcome == "no_whisper_found"
    assert skill.rejects[0]["reason"] == "expiry_unread"


def test_accepted_record_uses_last_fresh_travel_read(sim, config):
    skill = make_skill(sim, config)
    skill.visits = 1
    skill._chosen = (100, 100)
    skill._fresh_from = 5
    skill._start_read(StampedFrame(0, 0, None))
    center = sim.config.reticle_center
    travel = icon("waypoint", center[0] + 3, center[1] + 4)
    step(skill, 5, h=hover(5), icons=(travel,))
    state = GameState(6, .6, False, 6, screen_mode="MAP", screen_mode_frame_id=6, map_hover=hover(6))
    skill.step(StampedFrame(6, .6, None), state, {"capture": SimpleNamespace(fps=30)})
    assert skill.record["nearest_travel_kind"] == "waypoint"
    assert skill.record["nearest_travel_distance"] == 5
    assert "favors" not in skill.record


def test_map_lost_uses_distinct_fresh_screen_reads(sim, config):
    skill = make_skill(sim, config)
    skill._fresh_from = 5
    skill._start_read(StampedFrame(0, 0, None))
    for i in range(1, 5):
        step(skill, i, screen="IN_WORLD")
    assert skill.outcome is None
    for i in range(5, 5 + sim.config.map_lost_reads):
        step(skill, i, screen="IN_WORLD")
    assert skill.outcome == "map_lost"


def ready_select(sim, config):
    skill = make_skill(sim, config, True)
    skill.visits = 1
    skill._chosen = (0, 0)
    skill._fresh_from = 4
    skill._select_fresh_from = 4
    skill._start_read(StampedFrame(0, 0, None))
    step(skill, 4, h=hover(4))
    step(skill, 5, h=hover(5))
    assert skill.state == WhisperSelectState.SELECT
    return skill


@pytest.mark.parametrize("bad", [
    hover(3), hover(6, kind="waypoint"), hover(6, title="Cull Another"), hover(6, ambiguous=True),
])
def test_select_guard(sim, config, bad):
    skill = ready_select(sim, config)
    skill._last_hover = bad
    skill._last_hover_id = bad.frame_id
    action = step(skill, 6)
    assert action is None
    assert skill.state == WhisperSelectState.READ


def test_verify_waits_for_capture_without_reading_changed_card(sim, config):
    skill = ready_select(sim, config)
    skill.phase_gate = PhaseGate()
    action = step(skill, 6, h=hover(6))
    assert action.payload["button_1"] == 1
    gate = 6 + sim.lag + sim.config.loop_margin_frames
    assert skill._fresh_from == gate
    assert not skill.phase_gate.active
    old_hover = skill._last_hover
    for i in range(7, gate):
        assert step(skill, i, h=hover(i, title="Ritual: Atanos")) is None
        assert skill.state == WhisperSelectState.VERIFY
        assert skill.outcome is None
    assert skill._presses == 1
    assert step(skill, gate, h=hover(gate, title="Ritual: Atanos")) is None
    assert step(skill, gate + 1) is None
    assert skill.outcome == "selected"
    assert skill.record["pinned_by"] == "auto"
    assert skill._last_hover is old_hover
    assert skill.phase_gate.active
    assert [entry["presses"] for entry in skill.logs if entry["event"] == "select_done"] == [1]
    for i in range(gate + 1, gate + 5):
        assert step(skill, i, h=hover(i, title="Ritual: Atanos")) is None
    assert skill._presses == 1


def test_pin_guard_presses_x_once_and_confirms(sim, config):
    skill = ready_select(sim, config)
    assert step(skill, 6).payload["button_1"] == 1
    gate = skill._fresh_from
    assert step(skill, gate, pin="unpinned") is None
    assert step(skill, gate + 1, pin="unpinned", pin_id=gate) is None
    assert step(skill, gate + 2, pin="unpinned").payload["button_0"] == 1
    fresh = skill._fresh_from
    assert step(skill, fresh, pin="pinned") is None
    assert step(skill, fresh + 1, pin="pinned") is None
    assert skill.outcome == "selected"
    assert skill.record["pinned_by"] == "x"


def test_pin_guard_timeout_never_presses_x_twice(sim, config):
    skill = ready_select(sim, config)
    step(skill, 6)
    gate = skill._fresh_from
    step(skill, gate, pin="unpinned")
    assert step(skill, gate + 1, pin="unpinned").payload["button_0"] == 1
    fresh = skill._fresh_from
    step(skill, fresh, pin="unpinned")
    step(skill, fresh + 1, pin="unpinned")
    step(skill, fresh + 30, pin="unpinned")
    assert skill.outcome == "pin_not_confirmed"
    assert skill._pin_presses == 1


def test_walk_decision_uses_far_distances(sim, config):
    skill = ready_select(sim, config)
    center = sim.config.reticle_center
    skill._start_read(StampedFrame(0, 0, None))
    skill._fresh_from = 4
    skill._last_icons = None
    skill._on_target_far = tuple(center)
    skill.player_far = (center[0] + 100, center[1])
    icons = (icon("waypoint", center[0] + 300, center[1]),)
    step(skill, 4, h=hover(4), icons=icons)
    step(skill, 5, h=hover(5), icons=icons)
    assert skill.record["travel_mode"] == "walk"
    assert skill.record["d_player"] == 100
    assert skill.record["d_travel"] == 300


def test_teleport_decision_when_waypoint_closer(sim, config):
    skill = ready_select(sim, config)
    center = sim.config.reticle_center
    skill._start_read(StampedFrame(0, 0, None))
    skill._fresh_from = 4
    skill._last_icons = None
    skill._on_target_far = tuple(center)
    skill.player_far = (center[0] + 400, center[1])
    icons = (icon("waypoint", center[0] + 100, center[1]),)
    step(skill, 4, h=hover(4), icons=icons)
    step(skill, 5, h=hover(5), icons=icons)
    assert skill.record["travel_mode"] == "teleport"


def test_walk_when_no_travel_points_are_visible(sim, config):
    skill = ready_select(sim, config)
    center = sim.config.reticle_center
    skill._start_read(StampedFrame(0, 0, None))
    skill._fresh_from = 4
    skill._last_icons = None
    skill.player_far = (center[0] + 400, center[1])
    step(skill, 4, h=hover(4))
    step(skill, 5, h=hover(5))
    assert skill.record["travel_mode"] == "walk"
    assert skill.record["d_travel"] is None


def test_real_pan_child_simulation(config):
    sim = MapSimulator((600, 0), phase_gate=True)
    sim.card_text["target"] = ("Cull the Fallen", "Slay Fallen: 0/100", "Whisper expires in 12 Minutes")
    skill = make_skill(sim, config)
    sim.skill = skill
    skill.phase_gate = sim.phase_gate
    assert sim.run() == "accepted_dry"
    assert skill.record["expiry_minutes"] == 12
    assert all(not any(key.startswith("button_") for key in action.payload) for _, action in sim.actions)


def test_survey_ranking_shift_and_evidence_once(sim, config, tmp_path, monkeypatch):
    import cv2
    import numpy as np

    skill = WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag,
                               allow_select=True, survey_stop_after_accepts=2, evidence_dir=tmp_path)
    first, second = icon("whisper_fight", 100, 200), icon("whisper_fight", 400, 200)
    icons = (first, second, icon("waypoint", 390, 200))
    skill._selection_frame = StampedFrame(7, 0, np.zeros((1080, 1920, 3), dtype=np.uint8))
    skill._selection_state = GameState(7, 0, False, 7, map_icons=MapIconsResult(icons, 7), map_icons_frame_id=7)
    writes = []
    write = cv2.imwrite
    monkeypatch.setattr(cv2, "imwrite", lambda path, image: writes.append(path) or write(path, image))
    assert skill._rank((first, second)) == second
    assert [(c["index"], c["position_far"], c["cost"]) for c in skill.survey] == [
        (0, [400, 200], 10), (1, [100, 200], 290)]
    assert cv2.imread(str(skill.evidence_path)).shape[:2] == (540, 960)
    skill._move_rejects((410, 220))
    assert [c["position_far"] for c in skill.survey] == [[410, 220], [110, 220]]
    skill._rank((first,))
    assert len(writes) == 1


def test_target_title_mismatch_does_not_select(sim, config):
    skill = WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag,
                               allow_select=True, target={"position_far": [1, 1], "title": "Cull A"})
    skill._start_read(StampedFrame(0, 0, None))
    step(skill, 1, h=hover(1, title="Cull B"))
    assert step(skill, 2, h=hover(2, title="Cull B")) is None
    assert skill.outcome == "select_not_confirmed"


def test_survey_keeps_accepted_cards_and_stops_at_max_visits(monkeypatch, sim, config):
    positions = [icon("whisper_fight", 700, 500), icon("whisper_fight", 800, 500)]
    class Child:
        outcome = None
        level_taps = sim.config.far_zoom_taps
        rescued = False
        target_position = tuple(sim.config.reticle_center)
        def __init__(self, commands, cfg, survival, latency, kind, selector, **kwargs):
            self.selector = selector
        def step(self, frame, state, services):
            self.selector(tuple(c for c in state.map_icons.candidates if c.kind == "whisper_fight"))
            self.outcome = "on_target"
        def _fresh_from(self):
            return 0
    monkeypatch.setattr(module, "MapPanSkill", Child)
    skill = WhisperSelectSkill(sim.commands, replace(config, max_visits=2), sim.config, sim.survival, sim.lag,
                               allow_select=True, survey_stop_after_accepts=3)
    step(skill, 0, icons=(*positions, icon("waypoint", 700, 505)))
    step(skill, 1, h=hover(1))
    step(skill, 2, h=hover(2))
    assert skill.outcome is None and skill.survey[0]["accepted"]
    moved_second = skill.survey[1]["position_far"]
    step(skill, 3, icons=(icon("whisper_fight", *moved_second),))
    step(skill, 4, h=hover(4, title="Not a Cull"))
    step(skill, 5, h=hover(5, title="Not a Cull"))
    assert skill.outcome == "surveyed"
    assert [candidate["accepted"] for candidate in skill.survey] == [True, False]
    assert skill.survey[1]["reason"] == "title"
    assert len(skill.rejects) == 1


def test_survey_evidence_with_real_sim(config, tmp_path):
    sim = MapSimulator((600, 0), phase_gate=True)
    sim.card_text["target"] = ("Cull the Fallen", "Slay Fallen: 0/100", "Whisper expires in 12 Minutes")
    skill = WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag, allow_select=True,
                               phase_gate=sim.phase_gate, survey_stop_after_accepts=1, evidence_dir=tmp_path)
    sim.skill = skill
    assert sim.run() == "surveyed"
    assert skill.evidence_path.exists()
    assert list(tmp_path.iterdir()) == [skill.evidence_path]
    assert all(not any(key.startswith("button_") for key in action.payload) for _, action in sim.actions)


@pytest.mark.parametrize("target", [(600, 0), (350, 150)])
def test_survey_rule_selection_matches_legacy_sim(config, target):
    from d4_bot.planner import RulePlanner
    from d4_bot.processors.whisper_travel import WhisperToWaypoint

    def run(split):
        sim = MapSimulator(target, phase_gate=True)
        sim.card_text["target"] = ("Cull the Fallen", "Slay Fallen: 0/100", "Whisper expires in 12 Minutes")
        survey = WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag, allow_select=True,
                                    phase_gate=sim.phase_gate, survey_stop_after_accepts=1 if split else None)
        if split:
            def factory(*, target):
                return WhisperSelectSkill(sim.commands, config, sim.config, sim.survival, sim.lag,
                                          allow_select=True, phase_gate=sim.phase_gate, target=target)
            pair = WhisperToWaypoint(survey, SimpleNamespace(stop_after_dialog=False, record={}),
                                     planner=RulePlanner(), select_factory=factory)
            class SimPair:
                @property
                def phase(self):
                    return pair.select.phase
                def step(self, frame, state, services):
                    return pair.step(frame, state, services)
            sim.skill = SimPair()
        else:
            sim.skill = survey
        for _ in range(6000):
            sim.tick()
            if sim.actions and "button_1" in sim.actions[-1][1].payload:
                break
        else:
            pytest.fail("no selection press")
        selected = pair.select if split else survey
        press = sim.actions[-1][1]
        read_frame = max(e["hover_frame_id"] for e in survey.logs if e["event"] == "field_read")
        gate = selected._fresh_from
        step(selected, gate, timestamp=gate / sim.fps)
        step(selected, gate + 1, timestamp=(gate + 1) / sim.fps)
        return selected.outcome, selected.record, press.frame_id - read_frame

    legacy, split = run(False), run(True)
    assert legacy[0] == split[0] == "selected"
    assert legacy[2] == split[2]
    for key in ("travel_mode", "whisper_far", "player_far", "nearest_travel_kind",
                "nearest_travel_distance", "d_player", "d_travel", "zoom_level_taps"):
        assert legacy[1][key] == split[1][key]
