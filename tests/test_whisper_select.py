from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from framework.interfaces import StampedFrame
from d4_bot.detectors.map_hover import MapHoverResult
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


def step(skill, i, *, h=None, icons=(), timestamp=None, screen="MAP"):
    timestamp = i / 10 if timestamp is None else timestamp
    frame = StampedFrame(i, timestamp, None)
    state = GameState(i, timestamp, False, i, screen_mode=screen, screen_mode_frame_id=i,
                      map_hover=h, map_hover_frame_id=h.frame_id if h else None,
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
            self.level_taps = 4
            self.rescued = True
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


def test_rescued_pan_level_is_in_record_and_select_log(monkeypatch, sim, config):
    class Child:
        outcome = None
        level_taps = 4
        rescued = True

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
    assert step(skill, gate, h=hover(gate, title="Ritual: Atanos"), screen="IN_WORLD") is None
    assert skill.outcome == "selected"
    assert skill._last_hover is old_hover
    assert skill.phase_gate.active
    assert [entry["presses"] for entry in skill.logs if entry["event"] == "select_done"] == [1]
    for i in range(gate + 1, gate + 5):
        assert step(skill, i, h=hover(i, title="Ritual: Atanos")) is None
    assert skill._presses == 1


def test_real_pan_child_simulation(config):
    sim = MapSimulator((600, 0), phase_gate=True)
    sim.card_text["target"] = ("Cull the Fallen", "Slay Fallen: 0/100", "Whisper expires in 12 Minutes")
    skill = make_skill(sim, config)
    sim.skill = skill
    skill.phase_gate = sim.phase_gate
    assert sim.run() == "accepted_dry"
    assert skill.record["expiry_minutes"] == 12
    assert all(not any(key.startswith("button_") for key in action.payload) for _, action in sim.actions)
