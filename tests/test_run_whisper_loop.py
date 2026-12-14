import io
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from framework.interfaces import Action, StampedFrame
from test_run_combat import FakeCapture, FakeOutput

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_whisper_loop as runner


def test_safe_output_allows_registered_and_bounded_steering():
    output = FakeOutput([])
    press = {"button_1": 1, "button_1_duration": 80}
    safe = runner.SafeOutput(output, [press], lambda: 1, 10, 400)
    safe.execute(Action(1, 1, press))
    safe.execute(Action(2, 1, {"move_x": 25, "move_y": -50, "move_duration": 200}))
    with pytest.raises(ValueError, match="unsafe"):
        safe.execute(Action(3, 1, {"button_3": 1, "button_3_duration": 80}))
    with pytest.raises(ValueError, match="unsafe"):
        safe.execute(Action(3, 1, {"move_x": 1, "move_y": 0, "move_duration": 401}))
    assert len(output.actions) == 2


def test_safe_output_deadline_still_allows_neutral():
    output = FakeOutput([])
    press = {"button_1": 1, "button_1_duration": 80}
    safe = runner.SafeOutput(output, [press], lambda: 10, 10, 400)
    with pytest.raises(runner.DeadlineExceeded):
        safe.execute(Action(1, 10, press))
    safe.execute(Action(2, 10, runner.NEUTRAL))
    assert [action.payload for action in output.actions] == [runner.NEUTRAL]


@pytest.mark.parametrize("record_limit", [20000, 3])
def test_runner_builds_stages_and_neutralizes(tmp_path, monkeypatch, record_limit):
    now, closed, calls, logs = [100.0], [], [], []
    capture = FakeCapture(now, closed, latency=2, frames=2200)
    output, stdout = FakeOutput(closed), io.StringIO()

    def detectors(path, rois, overrides, *, include=None, **kwargs):
        calls.append((include, kwargs))
        names = include or ("whisper_silenced", "minimap_enemy_dots", "interact_prompt")
        # Combat detectors are checked by name.
        if include is None:
            names = tuple(names) + tuple(runner.load_combat_config(ROOT / "configs", "s14").detectors)
        return {name: SimpleNamespace(text_enabled=True) for name in names}

    class Updater:
        def __init__(self, detectors, *args):
            if "objective_tracker" in detectors:
                assert "whisper_silenced" in detectors
                assert isinstance(detectors["objective_tracker"], runner.ObjectiveTrackerReader)
            else:
                assert "objective_tracker" not in detectors
        def update(self, frame):
            return SimpleNamespace(screen_mode="IN_WORLD")

    class Town:
        outcome = None
        def __init__(self, *args, **kwargs):
            pass
        def step(self, frame, state, services):
            self.outcome = "in_town"

    class Favors:
        outcome = None
        favors = 5
        def __init__(self, *args, **kwargs):
            assert kwargs["keep_open_below"] == 10
        def step(self, frame, state, services):
            self.outcome = "favors_read"

    class Select:
        outcome = None
        record = {"title": "Cull A"}
        def __init__(self, *args, **kwargs):
            assert kwargs["allow_select"]
            logs.append(kwargs["log_stream"])
        def step(self, frame, state, services):
            self.outcome = "selected"

    class Waypoint:
        outcome = None
        last_press_kind = None
        record = {"travel_title": "Town"}
        def __init__(self, *args, **kwargs):
            logs.append(kwargs["log_stream"])
        def step(self, frame, state, services):
            self.outcome = "ready_to_travel"

    class Travel:
        terminal_status = None
        def __init__(self, *args, **kwargs):
            pass
        def step(self, frame, state, services):
            self.terminal_status = "arrived"

    class Clear(Travel):
        def step(self, frame, state, services):
            if frame.frame_id >= 2100:
                self.terminal_status = "whisper_complete"

    for name, value in (("GameStateUpdater", Updater), ("TeleportToTownSkill", Town),
                        ("ReadFavorsSkill", Favors), ("WhisperSelectSkill", Select),
                        ("WaypointTeleportSkill", Waypoint), ("TravelProcessor", Travel),
                        ("ClearProcessor", Clear)):
        monkeypatch.setattr(runner, name, value)
    monkeypatch.setattr(runner, "NavigationProcessor", lambda **kwargs: object())
    monkeypatch.setattr(runner, "CombatProcessor", lambda **kwargs: object())
    monkeypatch.setattr(runner, "PursueMode", lambda *args, **kwargs: object())
    monkeypatch.setattr(runner, "MinimapPinDetector", lambda *args: object())
    recorded = []
    class Recorder:
        def __init__(self, path):
            pass
        def record(self, frame, action):
            recorded.append(frame.frame_id)
        def close(self):
            pass
    monkeypatch.setattr(runner, "FrameRecorder", Recorder)
    deps = runner.Dependencies(build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
                               build_output=lambda path: output, build_detectors=detectors,
                               build_text_engine=lambda: SimpleNamespace(warmup=lambda: None),
                               time=lambda: now[0], stdout=stdout)
    args = ["--start-delay", "0", "--record-dir", str(tmp_path / "run"),
            "--record", "--max-minutes", "20"]
    if record_limit != 20000:
        args += ["--record-max-frames", str(record_limit)]
    assert runner.main(args, deps=deps) == 0
    assert recorded == list(range(len(recorded)))
    if record_limit == 3:
        assert len(recorded) == 3
        assert stdout.getvalue().count("recording reached --record-max-frames=3") == 1
    else:
        assert len(recorded) == 2101
        assert "recording reached" not in stdout.getvalue()
    assert len(calls) == 6
    assert calls[0][0] == ("screen_mode", "skill_bar_color")
    assert calls[1][0] == ("screen_mode", "grim_favors")
    assert "minimap_crow" in calls[2][0]
    assert "teleport_dialog" in calls[3][0] and "map_legend" in calls[3][0] and calls[3][1]["phase_gate"]
    assert calls[4][0] is None
    assert calls[5][0] == ("interact_prompt",)
    assert output.actions[-1].payload == runner.NEUTRAL
    assert "outcome=max_cycles cycles_completed=1" in stdout.getvalue()
    assert "WARNING: a 20-minute recording is large." in stdout.getvalue()
    select_log = tmp_path / "run" / "whisper_select.jsonl"
    assert logs[0] is logs[1]
    assert logs[0].name == str(select_log)
    assert [json.loads(line) for line in select_log.read_text().splitlines()] == [
        {"event": "select_attempt", "n": 1}]
    assert closed == ["capture", "output"]


def test_record_max_frames_default_and_validation():
    assert runner.parse_args([]).record_max_frames == 20000
    assert runner.parse_args(["--record-max-frames", "2100"]).record_max_frames == 2100
    for value in ("0", "-1", "1.5"):
        with pytest.raises(SystemExit):
            runner.parse_args(["--record-max-frames", value])


@pytest.mark.parametrize("restart,seed_enabled,pin_cap", [(True, False, 5), (False, True, 2)])
def test_real_child_factories_share_survival(tmp_path, monkeypatch, restart, seed_enabled, pin_cap):
    now, closed, children = [100.0], [], {}
    capture = FakeCapture(now, closed, latency=6)
    output = FakeOutput(closed)
    combat_detectors = runner.load_combat_config(ROOT / "configs", "s14").detectors
    load_settings = runner.load_layered_config
    load_clear = runner.load_clear_config

    def settings(path):
        config = load_settings(path)
        config["whisper_loop"].update(pin_lost_restart=restart, max_consecutive_pin_lost=pin_cap)
        return config

    monkeypatch.setattr(runner, "load_layered_config", settings)
    monkeypatch.setattr(runner, "load_clear_config",
                        lambda *args: replace(load_clear(*args), seed_walk_enabled=seed_enabled))

    def detectors(path, rois, overrides, *, include=None, **kwargs):
        names = include or ("whisper_silenced", "minimap_enemy_dots", "interact_prompt", *combat_detectors)
        return {name: SimpleNamespace(text_enabled=True) for name in names}

    class Updater:
        def __init__(self, *args):
            pass

    class InspectLoop:
        outcome = "max_cycles"
        cycles_completed = 1
        failures = turnins = 0
        elapsed_s = 0
        records = []
        def __init__(self, updaters, factories, survival, *args, **kwargs):
            assert kwargs["unread_retry_seconds"] == 15
            assert kwargs["pin_lost_restart"] is restart
            assert kwargs["max_consecutive_pin_lost"] == pin_cap
            assert kwargs["max_resumes_per_cycle"] == 2
            assert kwargs["seed_walk_enabled"] is seed_enabled
            assert kwargs["objective_fresh_seconds"] == 5
            children.update({name: factory() for name, factory in factories.items()})
            assert children["TOWN"]._survival is survival
            assert children["FAVORS"]._survival is survival
            assert children["TURN_IN"]._survival is survival
            assert children["SELECT"].select.survival is survival
            assert children["SELECT"].waypoint.survival is survival
            assert children["TRAVEL"]._survival is survival
            assert children["CLEAR"]._travel._survival is survival
            assert children["CLEAR"]._completion.objective_fresh_seconds == 5
            assert children["CLEAR"]._config.seed_walk_enabled is seed_enabled
            assert children["TRAVEL"]._completion.objective_fresh_seconds == 5
            second = factories["SELECT"]()
            assert second.select.log_stream is children["SELECT"].select.log_stream
            assert second.waypoint.log_stream is children["SELECT"].select.log_stream

    monkeypatch.setattr(runner, "GameStateUpdater", Updater)
    monkeypatch.setattr(runner, "WhisperLoop", InspectLoop)
    monkeypatch.setattr(runner, "MinimapPinDetector", lambda *args: object())
    deps = runner.Dependencies(build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
                               build_output=lambda path: output, build_detectors=detectors,
                               build_text_engine=lambda: SimpleNamespace(warmup=lambda: None),
                               time=lambda: now[0], stdout=io.StringIO())
    assert runner.main(["--start-delay", "0", "--record-dir", str(tmp_path / "run")], deps=deps) == 0
    assert isinstance(children["TRAVEL"], runner.TravelProcessor)
    assert isinstance(children["CLEAR"], runner.ClearProcessor)
    lines = (tmp_path / "run" / "whisper_select.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"event": "select_attempt", "n": 1}, {"event": "select_attempt", "n": 2}]
    assert output.actions[-1].payload == runner.NEUTRAL


def test_setup_passes_cap_through_to_real_recorder_beyond_2000(tmp_path):
    from contextlib import ExitStack
    import numpy as np
    from framework.contrib.recording import FrameRecorder
    from map_runner_setup import open_capture_and_record

    warnings = []
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    deps = SimpleNamespace(build_capture=lambda path: (SimpleNamespace(close=lambda: None), None))

    def recorder_class(path):
        return FrameRecorder(path, max_queue_size=2100)

    with ExitStack() as stack:
        _, _, recorder = open_capture_and_record(
            stack, deps, ROOT / "configs", tmp_path, "loop.jsonl", True, recorder_class,
            lambda: None, record_max_frames=2001, on_record_limit=lambda: warnings.append("cap"))
        for i in range(2010):
            recorder.record(StampedFrame(i, i / 60, image), None)
    assert len(list((tmp_path / "frames").glob("*.jpg"))) == 2001
    assert (tmp_path / "frames" / "frame_00002000.jpg").is_file()
    assert len((tmp_path / "actions.jsonl").read_text().splitlines()) == 2001
    assert warnings == ["cap"]


@pytest.mark.parametrize("cap", [0, -1, True, 2.5])
def test_setup_rejects_invalid_record_cap(cap):
    from map_runner_setup import open_capture_and_record

    with pytest.raises(ValueError, match="record_max_frames"):
        open_capture_and_record(None, None, None, None, None, False, None, None,
                                record_max_frames=cap, on_record_limit=lambda: None)
