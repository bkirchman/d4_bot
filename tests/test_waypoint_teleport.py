from pathlib import Path
from types import SimpleNamespace

import pytest

from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.teleport_dialog import TeleportDialogResult
from d4_bot.map_pan_config import load_map_pan_config
from d4_bot.processors import waypoint_teleport as module
from d4_bot.processors.waypoint_teleport import WaypointTeleportSkill
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from d4_bot.town_config import load_town_config
from d4_bot.waypoint_teleport_config import load_waypoint_teleport_config
from framework.interfaces import StampedFrame
from map_sim import MapSimulator, SimIcon


ROOT = Path(__file__).resolve().parents[1]


class Pan:
    outcome = None
    last_input_frame_id = 1
    selected_kind = "waypoint"
    level_taps = 1
    target_position = None
    selected_position = (950.0, 600.0)
    selected_level_taps = 1

    def __init__(self, *args, **kwargs):
        assert kwargs["include_city"]

    def step(self, frame, state, services):
        self.outcome = "on_target"

    def _fresh_from(self):
        return 5


def test_near_pan_returns_to_far_before_card(rig):
    skill = make(rig)
    skill.child.level_taps = rig[1].far_zoom_taps + 1
    skill.child.rescued = False
    called = []
    def back():
        called.append(True)
        skill.child.outcome = None
    skill.child.return_to_far = back
    tick(skill, 0, 0)
    assert called == [True] and skill.state == "pan"
    skill.child.level_taps = rig[1].far_zoom_taps
    tick(skill, 1, .1)
    assert skill.state == "card"


class Pin:
    last_inference_frame_id = None
    visible = True

    def update(self, frame):
        self.last_inference_frame_id = frame.frame_id
        return SimpleNamespace(pin_visible=self.visible)


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setattr(module, "MapPanSkill", Pan)
    commands = build_command_registry(load_buttons_config(ROOT / "configs" / "buttons.yaml"))
    pan = load_map_pan_config(ROOT / "configs", "s14")
    town = load_town_config(ROOT / "configs", "s14")
    cfg = load_waypoint_teleport_config(ROOT / "configs", "s14")
    survival = SurvivalReflex(commands, None, 0, None)
    pin = Pin()
    return commands, pan, town, cfg, survival, pin


def make(rig, dialog=False):
    commands, pan, town, cfg, survival, pin = rig
    return WaypointTeleportSkill(commands, cfg, pan, town, survival, 2, pin, stop_after_dialog=dialog)


def tick(skill, i, t, *, title=None, card=False, kind="waypoint", ambiguous=False,
         dialog=None, mode="MAP", colored=True, read=None, screen_read=None, mounted=False):
    hover = None
    if card or title is not None:
        hover = MapHoverResult(True, 1, kind, (1, 1, 1, 1), 0, 1, 1, 1, ambiguous,
                               title, None, None, i if read is None else read)
    dr = None if dialog is None else TeleportDialogResult(dialog, i if read is None else read, 1, 1)
    state = GameState(i, t, False, i, screen_mode=mode, screen_mode_frame_id=i if screen_read is None else screen_read,
                      map_hover=hover, teleport_dialog=dr, skill_bar_colored=colored,
                      in_town=not colored and mode == "IN_WORLD", in_town_frame_id=i, mounted=mounted)
    return skill.step(StampedFrame(i, t, None), state, {})


def begin(skill, title=None):
    tick(skill, 0, 0)
    tick(skill, 4, .1, title=title, card=True)
    tick(skill, 5, .2, title=title, card=True)
    return tick(skill, 6, .3, title=title, card=True)


@pytest.mark.parametrize("kind", ["city", "waypoint"])
@pytest.mark.parametrize("title", [None, "Temis", "Unlisted Waypoint"])
def test_two_fresh_card_reads_travel_without_title_requirement(rig, kind, title):
    skill = make(rig)
    skill.child.selected_kind = kind
    action = begin(skill, title)
    assert action.payload["button_1"] == 1
    assert skill.outcome is None and not skill.record["walked"]
    assert skill.record["travel_title"] == title


def test_card_reads_must_match_and_be_distinct(rig):
    skill = make(rig)
    tick(skill, 0, 0)
    tick(skill, 5, .1, card=True)
    tick(skill, 6, .2, card=True, read=5)
    tick(skill, 7, .3, card=True, kind="other")
    tick(skill, 8, .4, card=True, ambiguous=True)
    assert tick(skill, 9, .5, card=True) is None
    assert tick(skill, 10, .6, card=True).payload["button_1"] == 1


def test_stale_screen_or_non_map_card_does_not_confirm(rig):
    skill = make(rig)
    tick(skill, 0, 0)
    tick(skill, 5, .1, card=True, screen_read=4)
    tick(skill, 6, .2, card=True, mode="IN_WORLD")
    assert tick(skill, 7, .3, card=True) is None
    assert tick(skill, 8, .4, card=True).payload["button_1"] == 1


def test_unidentified_icon_fails_safely(rig):
    skill = make(rig)
    skill.child.selected_kind = None
    tick(skill, 0, 0)
    assert skill.outcome == "pan_failed"


def test_missing_matching_card_times_out(rig):
    skill = make(rig)
    tick(skill, 0, 0)
    tick(skill, 20, 6, card=True, kind="other")
    assert skill.outcome == "card_timeout"


def test_dialog_not_seen_never_retries(rig):
    skill = make(rig)
    assert begin(skill).payload["button_1"] == 1
    tick(skill, 7, .4, dialog=True)
    tick(skill, 30, 2.4, dialog=False)
    assert skill.outcome == "dialog_not_seen"
    assert rig[4].expected_absence_until is None


@pytest.mark.parametrize("stop_after_dialog", [False, True])
def test_city_dialog_not_seen_closes_map_after_travel(rig, stop_after_dialog):
    skill = make(rig, stop_after_dialog)
    skill.child.selected_kind = "city"
    assert begin(skill).payload["button_1"] == 1
    tick(skill, 7, 2.4, dialog=False)
    assert skill.outcome is None
    action = tick(skill, 30, 2.5, dialog=False)
    assert action.payload["button_2"] == 1
    assert skill.last_press_kind == "walk_close"
    assert skill.outcome == "walk" and skill.record["walked"]
    assert rig[4].expected_absence_until is None


def test_city_single_positive_dialog_read_never_closes_unconfirmed_dialog(rig):
    skill = make(rig)
    skill.child.selected_kind = "city"
    begin(skill)
    fresh = 6 + 2 + rig[1].loop_margin_frames
    tick(skill, fresh, .4, dialog=True)
    assert tick(skill, fresh + 1, 2.4, dialog=False) is None
    assert skill.outcome == "dialog_not_confirmed" and not skill.record["walked"]


def test_cancel_requires_two_fresh_reads(rig):
    skill = make(rig, True)
    begin(skill)
    fresh = 6 + 2 + rig[1].loop_margin_frames
    tick(skill, fresh - 1, .4, dialog=True)
    tick(skill, fresh, .5, dialog=True)
    action = tick(skill, fresh + 1, .6, dialog=True)
    assert action.payload["button_2"] == 1
    cancel_fresh = fresh + 1 + 2 + rig[1].loop_margin_frames
    tick(skill, cancel_fresh - 1, .7, dialog=False)
    tick(skill, cancel_fresh, .8, dialog=False)
    action = tick(skill, cancel_fresh + 1, .9, dialog=False)
    assert action.payload["button_2"] == 1 and skill.outcome == "dialog_cancelled"


@pytest.mark.parametrize("visible,outcome", [(True, "ready_to_travel"), (False, "arrived_no_pin")])
@pytest.mark.parametrize("colored,mounted", [(True, False), (False, False), (None, True)])
def test_full_transition_and_pin(rig, visible, outcome, colored, mounted):
    skill = make(rig)
    rig[5].visible = visible
    begin(skill)
    fresh = 6 + 2 + rig[1].loop_margin_frames
    tick(skill, fresh, .4, dialog=True)
    action = tick(skill, fresh + 1, .5, dialog=True)
    assert action.payload["button_1"] == 1
    after = fresh + 1 + 2 + rig[1].loop_margin_frames
    tick(skill, after - 1, .6, mode="IN_WORLD")
    tick(skill, after, .7, mode="MAP")
    assert skill._transition.state.value == "wait_world"
    tick(skill, after + 1, .8, mode="IN_WORLD")
    tick(skill, after + 2, .9, mode="UNKNOWN")
    for i in range(after + 3, after + 6):
        tick(skill, i, 1 + (i - after) / 10, mode="IN_WORLD", colored=colored, mounted=mounted)
    assert skill.state == "pin"
    tick(skill, after + 6, 2, mode="IN_WORLD")
    if not visible:
        tick(skill, after + 7, 6, mode="IN_WORLD")
    assert skill.outcome == outcome
    assert rig[4].expected_absence_until is None


def test_arrival_requires_distinct_screen_detector_reads(rig):
    skill = make(rig)
    begin(skill)
    fresh = 6 + 2 + rig[1].loop_margin_frames
    tick(skill, fresh, .4, dialog=True)
    tick(skill, fresh + 1, .5, dialog=True)
    after = fresh + 1 + 2 + rig[1].loop_margin_frames
    tick(skill, after, .7, mode="IN_WORLD")
    tick(skill, after + 1, .8, mode="UNKNOWN")
    arrival = after + 2
    tick(skill, arrival, .9, mode="IN_WORLD", colored=False)
    tick(skill, arrival + 1, 1, mode="IN_WORLD", colored=False, screen_read=arrival)
    tick(skill, arrival + 2, 1.1, mode="IN_WORLD", colored=False, screen_read=arrival)
    assert skill.state == "transition"
    tick(skill, arrival + 3, 1.2, mode="IN_WORLD", colored=False)
    tick(skill, arrival + 4, 1.3, mode="IN_WORLD", colored=False)
    assert skill.state == "pin"


def test_real_pan_includes_nearer_city():
    from d4_bot.processors.map_pan import MapPanSkill

    sim = MapSimulator(target=(350, 0), kind="city", neighbour=SimIcon("far", "waypoint", 650, 0))
    sim.skill = MapPanSkill(sim.commands, sim.config, sim.survival, sim.lag, "waypoint", include_city=True)
    assert sim.run() == "on_target"
    assert sim.lock == "target"
    assert sim.skill.selected_kind == "city"
    assert sim.skill.selected_position is not None and sim.skill.selected_level_taps is not None


@pytest.mark.parametrize("level,expected", [(1, (950.0, 600.0)), (2, None)])
def test_record_keeps_far_travel_point_from_pan_selection(rig, level, expected):
    skill = make(rig)
    skill.child.selected_level_taps = level
    assert rig[1].far_zoom_taps == 1
    tick(skill, 0, 0)
    assert skill.record["travel_far"] == expected


def test_pan_with_city_enabled_does_not_assume_kind_from_card_alone():
    from d4_bot.processors.map_pan import MapPanSkill

    sim = MapSimulator(target=(0, 0), kind="city", hidden=True)
    sim.skill = MapPanSkill(sim.commands, sim.config, sim.survival, sim.lag, "waypoint", include_city=True)
    assert sim.run() == "target_lost"
    assert sim.skill.selected_kind is None
