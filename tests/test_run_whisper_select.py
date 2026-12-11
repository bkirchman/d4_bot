from pathlib import Path
import io
import sys
from types import SimpleNamespace

import pytest
from framework.interfaces import Action, StampedFrame

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_whisper_select as runner


class Output:
    def __init__(self):
        self.actions = []
    def execute(self, action):
        self.actions.append(action)
    def close(self):
        pass


def safe(mode):
    return runner.SafeOutput(Output(), (), lambda: 0, 100, 200, mode=mode,
                             select_payload={"button_1": 1, "button_1_duration": 80},
                             close_payload={"button_2": 1, "button_2_duration": 80})


def test_read_mode_refuses_buttons():
    output = safe("read")
    output.authorize(1, "select")
    with pytest.raises(ValueError, match="unsafe"):
        output.execute(Action(1, 0, output.select_payload))
    assert output.output.actions == []


def test_select_cap_and_authorization():
    output = safe("select")
    output.authorize(1, "select")
    output.execute(Action(1, 0, output.select_payload))
    output.authorize(2, "select")
    with pytest.raises(ValueError, match="unsafe"):
        output.execute(Action(2, 0, output.select_payload))
    assert output.a_presses == 1


def test_post_close_neutral_and_fresh_observations():
    class Skill:
        state = runner.WhisperSelectState.SELECT
        outcome = None
        latency_frames = 3
        map_pan_config = SimpleNamespace(loop_margin_frames=2, pan_settle_frames=2)
        def step(self, frame, state, services):
            if self.state == runner.WhisperSelectState.SELECT:
                self.state = runner.WhisperSelectState.VERIFY
                return Action(frame.frame_id, frame.timestamp, {
                    "button_1": 1, "button_1_duration": 80})
            self.outcome = "selected"
            return None
    class Updater:
        def update(self, frame):
            return SimpleNamespace(screen_mode="IN_WORLD", screen_mode_frame_id=frame.frame_id)
    class Pin:
        last_inference_frame_id = None
        def update(self, frame):
            self.last_inference_frame_id = frame.frame_id
            return SimpleNamespace(pin_visible=True)
    output = safe("select")
    processor = runner.RunnerProcessor(Updater(), None, Skill(), output,
                                       SimpleNamespace(start_delay=0), Pin(), io.StringIO())
    processor.reads = 3
    select = processor.process(StampedFrame(9, -.1, None), {})
    output.execute(select)
    action = processor.process(StampedFrame(10, 0, None), {})
    assert action.payload == output.close_payload
    output.execute(action)
    neutral = processor.process(StampedFrame(11, .1, None), {})
    assert neutral.payload == runner.NEUTRAL
    output.execute(neutral)
    for frame_id in range(12, 18):
        processor.process(StampedFrame(frame_id, frame_id / 10, None), {})
    assert processor.pin_reports == []
    processor.process(StampedFrame(18, 5, None), {})
    assert processor.status is None
    processor.process(StampedFrame(19, 5.1, None), {})
    assert processor.status == "selected"
    assert processor.pin_reports[0]["pin_visible"] is True
    assert output.b_presses == 1
    assert output.a_presses == 1
    assert sum(a.payload == output.close_payload for a in output.output.actions) == 1


def test_read_runner_end_to_end(tmp_path, monkeypatch):
    from test_run_map_pan import setup

    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    class Skill:
        state = runner.WhisperSelectState.VISIT
        outcome = None
        visits = 1
        candidates = []
        record = {"title": "Cull A"}
        def __init__(self, *args, **kwargs):
            assert kwargs["allow_select"] is False
        def step(self, frame, state, services):
            self.outcome = "accepted_dry"
            return None
    monkeypatch.setattr(runner, "WhisperSelectSkill", Skill)
    assert runner.main(args, deps=deps) == 0
    assert [action.payload for action in output.actions] == [runner.NEUTRAL]
    assert "outcome=accepted_dry" in stdout.getvalue()
    assert "A_presses=0 B_press=0" in stdout.getvalue()
    assert closed == ["capture", "output"]


def test_select_runner_closes_once_and_reports_single_press(tmp_path, monkeypatch):
    from test_run_map_pan import setup

    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)

    class Skill:
        state = runner.WhisperSelectState.SELECT
        outcome = None
        visits = 1
        candidates = []
        record = {"title": "Cull A"}

        def __init__(self, commands, config, pan, survival, latency, *, allow_select, **kwargs):
            assert allow_select
            self.latency_frames = latency
            self.map_pan_config = pan
            self.payload = dict(commands.get(config.select_command)())

        def step(self, frame, state, services):
            if self.state == runner.WhisperSelectState.SELECT:
                self.state = runner.WhisperSelectState.VERIFY
                return Action(frame.frame_id, frame.timestamp, self.payload)
            self.outcome = "selected"
            return None

    class Pin:
        last_inference_frame_id = None

        def __init__(self, config, template):
            pass

        def update(self, frame):
            self.last_inference_frame_id = frame.frame_id
            return SimpleNamespace(pin_visible=True)

    monkeypatch.setattr(runner, "WhisperSelectSkill", Skill)
    monkeypatch.setattr(runner, "MinimapPinDetector", Pin)
    assert runner.main(args + ["--stop-after", "select"], deps=deps) == 0
    assert sum(a.payload.get("button_1") == 1 for a in output.actions) == 1
    assert sum(a.payload.get("button_2") == 1 for a in output.actions) == 1
    assert "outcome=selected" in stdout.getvalue()
    assert "A_presses=1 B_press=1" in stdout.getvalue()
    assert closed == ["capture", "output"]
