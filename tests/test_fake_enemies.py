from __future__ import annotations

import io
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import yaml

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import StampedFrame

from d4_bot.detectors.minimap_enemy_dots import MinimapEnemyDotsDetector
from d4_bot.enemy import EnemyConfig
from d4_bot.fake_enemies import FakeEnemies
from d4_bot.health import load_health_config
from d4_bot.helltide_farm_config import load_helltide_farm_config
from d4_bot.processors.helltide_farm import HelltideFarmProcessor
from d4_bot.state import GameStateUpdater
from test_helltide_farm import Town, Updater
from test_minimap_enemy_dots import CONFIG as DOTS_CONFIG, _dot, _image
from test_wall_router import ROOT, events, minimap, router_with_log, state


FARM = load_helltide_farm_config(ROOT / "configs", "s14")
DOTS = MinimapEnemyDotsDetector((0, 0, 290, 210), DOTS_CONFIG)
DOT = (-20.0, 1.0)
STEP = 0.25  # seconds per tick


class Fight:
    def __init__(self, image=None):
        self.router, self.log = router_with_log()
        self.fakes = FakeEnemies(FARM.fake_enemies, self.router, 0,
                                 lambda frame, event, **values: self.router._log(event, frame, **values))
        self.image = minimap() if image is None else image
        self.i = -1
        self.kept = ()

    def tick(self, *dots, fight=True, image=None, **values):
        self.i += 1
        frame = StampedFrame(self.i, self.i * STEP, self.image if image is None else image)
        self.router.observe(frame, True)
        current = state(self.i, *dots, **values)
        drop = self.fakes.dot_filter(frame)
        if drop is not None:
            current = replace(current, minimap_enemy_dots=DOTS.without(current.minimap_enemy_dots, drop))
        self.kept = tuple((dot.dx, dot.dy) for dot in current.minimap_enemy_dots.dots)
        self.fakes.observe(frame, current, 0 if fight else None)

    def run(self, seconds, *dots, **values):
        for _ in range(round(seconds / STEP)):
            self.tick(*dots, **values)

    @property
    def marks(self):
        return events(self.log, "fake_enemy")


def test_a_still_dot_is_marked_and_stays_ignored_as_the_map_scrolls():
    fight = Fight()
    fight.run(5, DOT)
    fight.tick()  # one missed read is fine
    fight.run(4.5, DOT)
    assert not fight.marks
    fight.run(1, DOT)
    mark, = fight.marks
    assert mark["offset"] == list(DOT) and not mark["walls_blocked"] and mark["band"] == "red"
    assert fight.kept == () and fight.router.roam_requested

    for step in range(1, 5):
        moved = minimap(scroll=(6 * step, 4 * step))
        fight.tick((DOT[0] + 6 * step, DOT[1] + 4 * step), image=moved)
        assert fight.kept == ()
    assert fight.fakes.spots[0] == pytest.approx((DOT[0] + 24, DOT[1] + 16), abs=1)
    fight.tick((4, 17), (19, 17), image=moved)
    assert fight.kept == ((19.0, 17.0),)  # a real dot 15 px from the fake one


def test_a_moving_dot_or_a_health_bar_prevents_a_mark():
    fight = Fight()
    for i in range(60):
        fight.tick((-35.0 + i, 5.0))
    assert not fight.marks

    fight = Fight()
    fight.run(8, DOT)
    fight.tick(DOT, enemy_present=True)
    fight.run(9, DOT)
    assert not fight.marks


def test_time_adds_up_across_two_stalled_fights():
    fight = Fight()
    fight.run(6, DOT)
    fight.run(8, DOT, fight=False)
    assert not fight.marks
    fight.run(3.5, DOT)
    assert not fight.marks
    fight.run(1.5, DOT)
    assert len(fight.marks) == 1


@pytest.mark.parametrize("blocked", [True, False])
def test_only_a_spot_behind_a_wall_comes_back(blocked):
    dot = (-36.0, 1.0)
    fight = Fight(minimap((-26, -90, -20, 40)) if blocked else minimap())
    fight.run(10.5, dot)
    assert fight.marks[0]["walls_blocked"] is blocked
    fight.run(119, dot, fight=False)
    assert fight.kept == ()
    fight.run(2, dot, fight=False)
    assert fight.kept == ((dot,) if blocked else ())


def test_losing_the_scroll_forgets_the_marks():
    fight = Fight()
    fight.run(10.5, DOT)
    assert fight.fakes.spots
    fight.router.clear("lost_scroll")
    assert not fight.fakes.spots


class Dots(Updater):
    dot_filter = None

    def update(self, frame):
        current = state(frame.frame_id, DOT)
        dots = current.minimap_enemy_dots
        if self.dot_filter is not None and (drop := self.dot_filter(frame)) is not None:
            dots = DOTS.without(dots, drop)
        return replace(super().update(frame), minimap_enemy_dots=dots)


class Fighting:
    terminal_status = None
    mode = SimpleNamespace(value="fight")
    last_switch_frame_id = 0
    non_fight = SimpleNamespace(pursuing=False, walking_no_target=False)

    def __init__(self):
        self.counters = SimpleNamespace(stalls=0)
        self.seen = ()

    def step(self, frame, current, services):
        self.seen = current.minimap_enemy_dots.dots


@pytest.mark.parametrize("cinders_rise", [False, True])
def test_processor_marks_only_without_cinders(tmp_path, cinders_rise):
    router, _ = router_with_log()
    router.stuck_dir = tmp_path
    updater, child, log = Dots(), Fighting(), io.StringIO()
    commands = CommandRegistry()
    commands.register("press_y", lambda: {"button_3": 1})
    processor = HelltideFarmProcessor(
        {"field": updater, "town": updater}, {"field": lambda: child, "town": lambda: Town("in_town")},
        commands, FARM, 0, 0, log, router,
    )
    image = minimap()
    for i in range(48):
        if cinders_rise and i % 30 == 29:
            updater.cinders += 5
        processor.process(StampedFrame(i, i * STEP, image), {"capture": SimpleNamespace(fps=10)})
    marked = [line for line in log.getvalue().splitlines() if json.loads(line)["event"] == "fake_enemy"]
    assert bool(marked) is not cinders_rise
    assert bool(child.seen) is cinders_rise
    assert len(list(tmp_path.glob("fake_*.jpg"))) == len(marked)

    child.counters.stalls = 1
    processor.process(StampedFrame(48, 12.0, image), {"capture": SimpleNamespace(fps=10)})
    assert (tmp_path / "fight_00000048.jpg").is_file()


@pytest.mark.parametrize("setup", [None, lambda frame: None, lambda frame: lambda dot: False])
def test_a_filter_that_drops_nothing_leaves_the_state_as_it_was(setup):
    image = _image()
    _dot(image, 140, 105)
    _dot(image, 150, 105, hue=0)

    def states(dot_filter):
        updater = GameStateUpdater({"minimap_enemy_dots": MinimapEnemyDotsDetector((0, 0, 290, 210), DOTS_CONFIG)},
                                   load_health_config(ROOT / "configs", "s09"), EnemyConfig(2, 3, 2, 3))
        if dot_filter is not None:
            updater.dot_filter = dot_filter
        return [updater.update(StampedFrame(i, float(i), image)) for i in range(5)]

    assert states(setup) == states(None)
    assert states(None)[-1].enemy_nearby

    dropped = states(lambda frame: lambda dot: True)[-1]
    assert not dropped.enemy_nearby and not dropped.minimap_enemy_dots.dots
    assert all(band.nearest_cluster is None for band in dropped.minimap_enemy_dots.by_band.values())


@pytest.mark.parametrize("key, value", [("seconds", 0), ("enabled", 1)])
def test_config_rejects_invalid_values(tmp_path, key, value):
    values = yaml.safe_load((ROOT / "configs" / "helltide_farm.yaml").read_text())
    values["helltide_farm"]["fake_enemies"][key] = value
    (tmp_path / "helltide_farm.yaml").write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="fake_enemies"):
        load_helltide_farm_config(tmp_path, "s14")
