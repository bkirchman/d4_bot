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
from d4_bot.text import VocabularyMatcher
from d4_bot.town_config import load_town_config
from d4_bot.waypoint_teleport_config import load_waypoint_teleport_config
from framework.interfaces import StampedFrame
from map_sim import MapSimulator, SimIcon


ROOT = Path(__file__).resolve().parents[1]


class Pan:
    outcome = None
    last_input_frame_id = 1

    def __init__(self, *args, **kwargs):
        assert kwargs["include_city"]

    def step(self, frame, state, services):
        self.outcome = "on_target"

    def _fresh_from(self):
        return 5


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
    matcher = VocabularyMatcher(("Temis", "Wejinhani"), .9)
    return commands, pan, town, cfg, survival, pin, matcher


def make(rig, dialog=False):
    commands, pan, town, cfg, survival, pin, matcher = rig
    return WaypointTeleportSkill(commands, cfg, pan, town, survival, 2, matcher, pin, stop_after_dialog=dialog)


def tick(skill, i, t, *, title=None, dialog=None, mode="MAP", colored=True, read=None):
    hover = None
    if title is not None:
        hover = MapHoverResult(True, 1, "waypoint", (1, 1, 1, 1), 0, 1, 1, 1, False,
                               title, None, None, i if read is None else read)
    dr = None if dialog is None else TeleportDialogResult(dialog, i if read is None else read, 1, 1)
    state = GameState(i, t, False, i, screen_mode=mode, screen_mode_frame_id=i,
                      map_hover=hover, teleport_dialog=dr, skill_bar_colored=colored,
                      in_town=not colored and mode == "IN_WORLD", in_town_frame_id=i)
    return skill.step(StampedFrame(i, t, None), state, {})


def begin(skill, title="Wejinhani"):
    tick(skill, 0, 0)
    tick(skill, 4, .1, title=title)
    tick(skill, 5, .2, title=title)
    return tick(skill, 6, .3, title=title)


def test_walk_only_closes_map(rig):
    skill = make(rig)
    action = begin(skill, "Temis")
    assert action.payload["button_2"] == 1
    assert skill.outcome == "walk" and skill.record["walked"]
    assert rig[4].expected_absence_until is None


def test_dialog_not_seen_never_retries(rig):
    skill = make(rig)
    assert begin(skill).payload["button_1"] == 1
    tick(skill, 7, .4, dialog=True)
    tick(skill, 8, 2.4, dialog=False)
    assert skill.outcome == "dialog_not_seen"
    assert rig[4].expected_absence_until is None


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


@pytest.mark.parametrize("visible,outcome", [(True, "ready_to_travel"), (False, "pin_missing")])
def test_full_transition_and_pin(rig, visible, outcome):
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
        tick(skill, i, 1 + (i - after) / 10, mode="IN_WORLD")
    assert skill.state == "pin"
    tick(skill, after + 6, 2, mode="IN_WORLD")
    if not visible:
        tick(skill, after + 7, 6, mode="IN_WORLD")
    assert skill.outcome == outcome
    assert rig[4].expected_absence_until is None


def test_real_pan_includes_nearer_city():
    from d4_bot.processors.map_pan import MapPanSkill

    sim = MapSimulator(target=(350, 0), kind="city", neighbour=SimIcon("far", "waypoint", 650, 0))
    sim.skill = MapPanSkill(sim.commands, sim.config, sim.survival, sim.lag, "waypoint", include_city=True)
    assert sim.run() == "on_target"
    assert sim.lock == "target"
