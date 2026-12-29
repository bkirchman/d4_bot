from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.contrib.detection import ModeRule, ScreenModeClassifier, ScreenModeResult
from framework.contrib.ml import Detection
from framework.interfaces import StampedFrame

from d4_bot.detectors.minimap_pin import MinimapPinResult
from d4_bot.detectors.screen_mode import CadencedScreenModeDetector
from d4_bot.detectors import build_detectors, load_rois
from d4_bot.health import HealthConfig, load_health_config
from d4_bot.state import GameState, GameStateUpdater, StateDiff, diff


def _health_config() -> HealthConfig:
    return load_health_config(REPO_ROOT / "configs", "s09")


class _FakeMotionDetector:
    def __init__(self, values: list[bool]) -> None:
        self._values = list(values)
        self._index = 0

    def update(self, frame: StampedFrame) -> bool:
        if self._index >= len(self._values):
            return self._values[-1]
        value = self._values[self._index]
        self._index += 1
        return value


class _FakeNavDetector:
    def __init__(self, cadence: int) -> None:
        self._cadence = cadence
        self._last_result: list[Detection] = []
        self.last_inference_frame_id: int | None = None

    def update(self, frame: StampedFrame) -> list[Detection]:
        if frame.frame_id % self._cadence != 0:
            return list(self._last_result)

        if frame.frame_id == 2:
            self._last_result = [
                Detection(
                    class_name="nav_arrow",
                    confidence=0.95,
                    bbox=(100, 100, 20, 20),
                    frame_id=frame.frame_id,
                )
            ]
        else:
            self._last_result = []

        self.last_inference_frame_id = frame.frame_id
        return list(self._last_result)


class _SpyDetector:
    def __init__(self) -> None:
        self.calls = 0

    def update(self, frame: StampedFrame) -> bool:
        self.calls += 1
        return False


class _FakePinDetector:
    def __init__(self, results: list[MinimapPinResult]) -> None:
        self._results = list(results)
        self._index = 0

    def update(self, frame: StampedFrame) -> MinimapPinResult:
        if self._index >= len(self._results):
            return self._results[-1]
        result = self._results[self._index]
        self._index += 1
        return result


def _state(
    *,
    frame_id: int = 10,
    character_moving: bool = False,
    nav: bool = False,
    pin_visible: bool = False,
    pin_position: tuple[int, int] | None = None,
    enemy_present: bool = False,
    screen_mode: str = "UNKNOWN",
) -> GameState:
    nav_arrows = []
    nav_frame_id = None
    if nav:
        nav_arrows = [
            Detection(
                class_name="nav_arrow",
                confidence=0.9,
                bbox=(0, 0, 10, 10),
                frame_id=frame_id,
            )
        ]
        nav_frame_id = frame_id

    return GameState(
        frame_id=frame_id,
        timestamp=frame_id / 60.0,
        character_moving=character_moving,
        character_moving_frame_id=frame_id,
        nav_arrows=nav_arrows,
        nav_arrows_frame_id=nav_frame_id,
        pin_visible=pin_visible,
        pin_position=pin_position,
        enemy_present=enemy_present,
        screen_mode=screen_mode,
    )


def _frame(frame_id: int) -> StampedFrame:
    return StampedFrame(
        frame_id=frame_id,
        timestamp=frame_id / 60.0,
        frame=np.zeros((1080, 1920, 3), dtype=np.uint8),
    )


def test_helltide_panel_origin_and_type():
    from d4_bot.helltide_panel import HelltidePanelResult
    panel = HelltidePanelResult(True, .9, 20, 100, 4, 3)
    class Reader:
        last_inference_frame_id = 4
        def update(self, frame):
            return panel
    class Screen:
        mounted_evidence = ()
        last_inference_frame_id = 5
        def update(self, frame):
            return ScreenModeResult("IN_WORLD", "IN_WORLD", ())
    updater = GameStateUpdater({"helltide_panel": Reader(), "screen_mode": Screen()}, _health_config())
    state = updater.update(_frame(5))
    assert state.helltide_panel is panel and state.helltide_panel_frame_id == 4
    class Bad(Reader):
        def update(self, frame):
            return "invalid"
    with pytest.raises(TypeError, match="helltide_panel"):
        GameStateUpdater({"helltide_panel": Bad()}, _health_config()).update(_frame(5))


def test_gamestate_defaults_and_immutability() -> None:
    state = GameState(
        frame_id=42,
        timestamp=1.0,
        character_moving=False,
        character_moving_frame_id=42,
    )

    assert state.nav_arrows == []
    assert state.nav_arrows_frame_id is None
    assert state.pin_visible is False
    assert state.pin_position is None
    assert state.enemy_present is False
    assert state.screen_mode == "UNKNOWN"
    assert state.screen_mode_frame_id is None
    assert state.mounted is False

    with pytest.raises(FrozenInstanceError):
        state.character_moving = True  # type: ignore[misc]


def test_staleness_math() -> None:
    state = GameState(
        frame_id=120,
        timestamp=2.0,
        character_moving=True,
        character_moving_frame_id=120,
    )

    assert state.staleness(120) == 0
    assert state.staleness(115) == 5


def test_diff_prev_none_is_all_false() -> None:
    current = _state(frame_id=5, character_moving=True, nav=True, screen_mode="DEATH")

    assert diff(None, current) == StateDiff()


def test_diff_table_driven_edges() -> None:
    cases = [
        {
            "name": "movement started",
            "prev": _state(character_moving=False),
            "curr": _state(character_moving=True),
            "expected": StateDiff(movement_started=True),
        },
        {
            "name": "movement stopped",
            "prev": _state(character_moving=True),
            "curr": _state(character_moving=False),
            "expected": StateDiff(movement_stopped=True),
        },
        {
            "name": "nav guide appeared",
            "prev": _state(nav=False),
            "curr": _state(nav=True),
            "expected": StateDiff(nav_guide_appeared=True),
        },
        {
            "name": "nav guide lost",
            "prev": _state(nav=True),
            "curr": _state(nav=False),
            "expected": StateDiff(nav_guide_lost=True),
        },
        {
            "name": "enemy appeared",
            "prev": _state(enemy_present=False),
            "curr": _state(enemy_present=True),
            "expected": StateDiff(enemy_appeared=True),
        },
        {
            "name": "no edge",
            "prev": _state(character_moving=True, nav=True, enemy_present=True),
            "curr": _state(character_moving=True, nav=True, enemy_present=True),
            "expected": StateDiff(),
        },
        {
            "name": "screen mode changed",
            "prev": _state(screen_mode="IN_WORLD"),
            "curr": _state(screen_mode="UNKNOWN"),
            "expected": StateDiff(screen_mode_changed=True),
        },
        {
            "name": "death entered",
            "prev": _state(screen_mode="UNKNOWN"),
            "curr": _state(screen_mode="DEATH"),
            "expected": StateDiff(screen_mode_changed=True, death_entered=True),
        },
        {
            "name": "death remains",
            "prev": _state(screen_mode="DEATH"),
            "curr": _state(screen_mode="DEATH"),
            "expected": StateDiff(),
        },
        {
            "name": "death exited",
            "prev": _state(screen_mode="DEATH"),
            "curr": _state(screen_mode="UNKNOWN"),
            "expected": StateDiff(screen_mode_changed=True),
        },
    ]

    for case in cases:
        actual = diff(case["prev"], case["curr"])
        assert actual == case["expected"], case["name"]


def test_updater_assembles_snapshot_and_tracks_nav_origin() -> None:
    motion = _FakeMotionDetector([False, True, True])
    nav = _FakeNavDetector(cadence=2)
    pin = _FakePinDetector(
        [
            MinimapPinResult(pin_visible=False, pin_position=None, confidence=0.0),
            MinimapPinResult(pin_visible=True, pin_position=(1750, 105), confidence=0.9),
            MinimapPinResult(pin_visible=True, pin_position=(1750, 105), confidence=0.9),
        ]
    )
    updater = GameStateUpdater({"minimap_motion": motion, "nav_arrow": nav, "minimap_pin": pin}, _health_config())

    state0 = updater.update(_frame(1))
    state1 = updater.update(_frame(2))
    state2 = updater.update(_frame(3))

    assert state0.character_moving is False
    assert state0.character_moving_frame_id == 1
    assert state0.nav_arrows == []
    assert state0.nav_arrows_frame_id is None
    assert state0.pin_visible is False
    assert state0.pin_position is None

    assert state1.character_moving is True
    assert state1.character_moving_frame_id == 2
    assert len(state1.nav_arrows) == 1
    assert state1.nav_arrows[0].frame_id == 2
    assert state1.nav_arrows_frame_id == 2
    assert state1.pin_visible is True
    assert state1.pin_position == (1750, 105)

    # Frame 3 is off-cadence; nav detections remain cached from frame 2.
    assert len(state2.nav_arrows) == 1
    assert state2.nav_arrows[0].frame_id == 2
    assert state2.nav_arrows_frame_id == 2
    assert state2.pin_visible is True
    assert state2.pin_position == (1750, 105)


def test_updater_feeds_all_detectors_it_was_given() -> None:
    motion = _FakeMotionDetector([False])
    nav = _FakeNavDetector(cadence=1)
    spy = _SpyDetector()

    updater = GameStateUpdater(
        {
            "minimap_motion": motion,
            "nav_arrow": nav,
            "extra": spy,
        },
        _health_config(),
    )

    _ = updater.update(_frame(10))

    assert spy.calls == 1


@pytest.mark.parametrize(
    ("mode", "matched", "expected"),
    [
        ("IN_WORLD", ("horse_corner",), True),
        ("IN_WORLD", ("gargoyle",), False),
        ("MENU_OTHER", ("horse_corner",), False),
        ("UNKNOWN", ("horse_corner",), False),
        ("DEATH", ("horse_corner",), False),
    ],
)
def test_mounted_requires_world_and_configured_evidence(
    mode: str, matched: tuple[str, ...], expected: bool
) -> None:
    class Detector:
        mounted_evidence = ("horse_corner",)
        last_inference_frame_id = 4

        def update(self, frame: StampedFrame) -> ScreenModeResult:
            return ScreenModeResult(mode=mode, raw_mode=mode, matched=matched)

    state = GameStateUpdater({"screen_mode": Detector()}, _health_config()).update(_frame(4))
    assert state.screen_mode == mode
    assert state.screen_mode_frame_id == 4
    assert state.mounted is expected


def test_mounted_uses_configured_evidence_names() -> None:
    class Detector:
        mounted_evidence = ("other_mount",)
        last_inference_frame_id = 4

        def update(self, frame: StampedFrame) -> ScreenModeResult:
            return ScreenModeResult("IN_WORLD", "IN_WORLD", ("other_mount",))

    assert GameStateUpdater({"screen_mode": Detector()}, _health_config()).update(_frame(4)).mounted is True


def test_screen_mode_cadence_hysteresis_and_staleness() -> None:
    rules = [
        ModeRule("DEATH", any_of=(("death", lambda image: bool(image[0, 0, 0] == 2)),)),
        ModeRule("IN_WORLD", any_of=(("horse_corner", lambda image: bool(image[0, 0, 0] == 1)),)),
    ]
    classifier = ScreenModeClassifier(rules, enter_evaluations=2)
    detector = CadencedScreenModeDetector(classifier, cadence=2, mounted_evidence=("horse_corner",))
    updater = GameStateUpdater({"screen_mode": detector}, _health_config())

    def frame(frame_id: int, marker: int) -> StampedFrame:
        image = np.full((1, 1, 3), marker, dtype=np.uint8)
        return StampedFrame(frame_id=frame_id, timestamp=float(frame_id), frame=image)

    before = updater.update(frame(1, 1))
    assert (before.screen_mode, before.screen_mode_frame_id, before.mounted) == ("UNKNOWN", None, False)
    candidate = updater.update(frame(2, 1))
    assert (candidate.screen_mode, candidate.screen_mode_frame_id, candidate.mounted) == ("UNKNOWN", 2, False)
    cached = updater.update(frame(3, 2))
    assert (cached.screen_mode, cached.screen_mode_frame_id, cached.mounted) == ("UNKNOWN", 2, False)
    world = updater.update(frame(4, 1))
    assert (world.screen_mode, world.screen_mode_frame_id, world.mounted) == ("IN_WORLD", 4, True)
    cached_world = updater.update(frame(5, 2))
    assert (cached_world.screen_mode, cached_world.screen_mode_frame_id, cached_world.mounted) == ("IN_WORLD", 4, True)
    assert cached_world.screen_mode_frame_id is not None
    assert cached_world.staleness(cached_world.screen_mode_frame_id) == 1
    revoked = updater.update(frame(6, 2))
    assert (revoked.screen_mode, revoked.screen_mode_frame_id, revoked.mounted) == ("UNKNOWN", 6, False)
    death = updater.update(frame(8, 2))
    assert (death.screen_mode, death.screen_mode_frame_id, death.mounted) == ("DEATH", 8, False)


def test_updater_without_screen_detector_uses_defaults() -> None:
    state = GameStateUpdater({}, _health_config()).update(_frame(5))
    assert (state.screen_mode, state.screen_mode_frame_id, state.mounted) == ("UNKNOWN", None, False)


def test_invalid_screen_mode_result_raises() -> None:
    updater = GameStateUpdater({"screen_mode": lambda frame: "IN_WORLD"}, _health_config())
    with pytest.raises(TypeError, match="must return ScreenModeResult or None"):
        updater.update(_frame(2))


@pytest.mark.parametrize(
    ("folder", "expected_mode"),
    [
        ("death_screen", "DEATH"),
        ("map_open", "MAP"),
        ("menu_inventory", "MENU_OTHER"),
        ("menu_skills", "MENU_OTHER"),
        ("elite_targeted", "IN_WORLD"),
        ("town_idle", "IN_WORLD"),
        ("mounted_riding", "IN_WORLD"),
    ],
)
def test_census_screen_mode_replay(tmp_path: Path, folder: str, expected_mode: str) -> None:
    census = REPO_ROOT / "frames" / "census"
    if not census.exists():
        pytest.skip("frames/census is absent")
    frame_paths = sorted((census / folder / "frames").glob("frame_*.jpg"))
    assert frame_paths, f"no census frames found for {folder}"
    config_dir = tmp_path / "configs"
    detector_dir = config_dir / "detectors"
    detector_dir.mkdir(parents=True)
    shutil.copyfile(REPO_ROOT / "configs" / "detectors" / "screen_mode.yaml", detector_dir / "screen_mode.yaml")
    shutil.copytree(REPO_ROOT / "configs" / "templates" / "screen_mode", config_dir / "templates" / "screen_mode")
    rois = load_rois(REPO_ROOT / "configs" / "rois.yaml")
    updater = GameStateUpdater({"screen_mode": build_detectors(detector_dir, rois, {})["screen_mode"]}, _health_config())
    states = []
    for path in frame_paths:
        frame_id = int(path.stem.removeprefix("frame_"))
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        assert image is not None, f"failed to read {path}"
        states.append(updater.update(StampedFrame(frame_id=frame_id, timestamp=float(frame_id), frame=image)))
    evaluated = states[1:]
    assert evaluated
    assert sum(state.screen_mode == expected_mode for state in evaluated) > len(evaluated) / 2
    if folder == "mounted_riding":
        world = [state for state in states if state.screen_mode == "IN_WORLD"]
        assert sum(state.mounted for state in world) > len(world) / 2
