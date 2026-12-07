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
                             close_payload={"button_2": 1, "button_2_duration": 80}, retries=1)


def test_read_mode_refuses_buttons():
    output = safe("read")
    output.authorize(1, "select")
    with pytest.raises(ValueError, match="unsafe"):
        output.execute(Action(1, 0, output.select_payload))
    assert output.output.actions == []


def test_select_cap_and_authorization():
    output = safe("select")
    for frame in (1, 2):
        output.authorize(frame, "select")
        output.execute(Action(frame, 0, output.select_payload))
    output.authorize(3, "select")
    with pytest.raises(ValueError, match="unsafe"):
        output.execute(Action(3, 0, output.select_payload))
    assert output.a_presses == 2


def test_post_close_neutral_and_fresh_observations():
    class Skill:
        state = runner.WhisperSelectState.VERIFY
        outcome = None
        latency_frames = 3
        map_pan_config = SimpleNamespace(loop_margin_frames=2, pan_settle_frames=2)
        def step(self, frame, state, services):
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
