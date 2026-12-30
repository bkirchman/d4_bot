import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_helltide_farm as runner
from framework.interfaces import StampedFrame
from test_helltide_farm import Updater
from test_run_combat import FakeCapture, FakeOutput


@pytest.mark.parametrize("interrupt_phase", [None, "countdown", "running", "town"])
def test_runner_explicit_detectors_record_limit_and_town(tmp_path, monkeypatch, interrupt_phase):
    now, closed, calls, recorded, towns = [100.0], [], [], [], []
    capture = FakeCapture(now, closed, latency=2, frames=100,
                          failure_at=1 if interrupt_phase == "running" else None,
                          failure=KeyboardInterrupt() if interrupt_phase in ("running", "town") else None)
    output, stdout = FakeOutput(closed), io.StringIO()
    updater = Updater()
    def detectors(path, rois, overrides, *, include, **kwargs):
        calls.append(tuple(include))
        return {name: object() for name in include}
    monkeypatch.setattr(runner, "GameStateUpdater", lambda *args: updater)
    class Town:
        def __init__(self, *args):
            towns.append(self)
            self.outcome = None
            if interrupt_phase == "town":
                capture.failure_at = capture.frame_id  # the next read, before the cast is stepped
        def step(self, frame, state, services):
            if interrupt_phase:
                pytest.fail("town cast must not run after an interruption")
            self.outcome = "in_town"
    class Recorder:
        def __init__(self, path):
            pass
        def record(self, frame, action):
            recorded.append(frame.frame_id)
        def close(self):
            pass
    monkeypatch.setattr(runner, "TeleportToTownSkill", Town)
    monkeypatch.setattr(runner, "FrameRecorder", Recorder)
    if interrupt_phase == "countdown":
        def interrupt(*args):
            raise KeyboardInterrupt
        monkeypatch.setattr(runner, "_countdown", interrupt)
    deps = runner.FarmDependencies(build_capture=lambda path: (capture, StampedFrame(-1, 100, None)),
                                   build_output=lambda path: output, build_detectors=detectors,
                                   build_text_engine=lambda: SimpleNamespace(warmup=lambda: None),
                                   time=lambda: now[0], sleep=lambda _: None, stdout=stdout)
    directory = tmp_path / "run"
    expected_exit = 130 if interrupt_phase else 0
    assert runner.main(["--start-delay", "0", "--cinder-target", "100", "--record",
                        "--record-max-frames", "3", "--record-dir", str(directory)], deps=deps) == expected_exit
    assert len(recorded) == (0 if interrupt_phase == "countdown" else 1 if interrupt_phase == "running" else 3)
    assert {"helltide_panel", "minimap_motion", "interact_prompt"} <= set(calls[0])
    assert not ({"nav_arrow", "objective_tracker", "whisper_silenced"} & set(calls[0]))
    assert set(calls[1]) == {"screen_mode", "skill_bar_color"}
    entries = [json.loads(line) for line in (directory / "farm.jsonl").read_text().splitlines()]
    assert entries[0]["event"] == "start" and entries[-1]["event"] == "stop"
    assert entries[-1]["outcome"] == ("interrupted" if interrupt_phase else "cinder_target")
    assert json.loads(stdout.getvalue().splitlines()[-1])["town_outcome"] == (
        None if interrupt_phase else "in_town")
    if interrupt_phase:
        assert len(towns) == (1 if interrupt_phase == "town" else 0)
        assert len(output.actions) == (1 if interrupt_phase == "countdown" else 2)
        assert output.actions[-1].payload == runner.NEUTRAL
    assert set(closed) == {"capture", "output"}


def test_runner_refuses_nonempty_directory(tmp_path):
    (tmp_path / "occupied").write_text("data")
    output = io.StringIO()
    deps = runner.FarmDependencies(stdout=output)
    assert runner.main(["--record-dir", str(tmp_path)], deps=deps) == 1
    assert "REFUSING" in output.getvalue()


@pytest.mark.parametrize("flag,value", [
    ("--max-minutes", "0"), ("--cinder-target", "-1"), ("--record-max-frames", "0"),
])
def test_invalid_flags(flag, value):
    with pytest.raises(SystemExit):
        runner.parse_args([flag, value])
