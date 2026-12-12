from __future__ import annotations

from dataclasses import replace
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_combat as runner
from framework.contrib.detection import BorderedBarResult, FillLevelResult, ScreenModeResult
from framework.interfaces import Action, CaptureSource, OutputDevice, StampedFrame
from d4_bot.combat.config import load_combat_config
from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors.minimap_enemy_dots import MinimapEnemyDotsResult


class FakeCapture(CaptureSource):
    def __init__(
        self, now: list[float], closed: list[str], *,
        fps: float = 60, latency: int = 6, frames: int = 300,
        failure_at: int | None = None, failure: BaseException | None = None,
    ) -> None:
        self.now = now
        self.closed = closed
        self._fps = fps
        self._latency = latency
        self.frames = frames
        self.frame_id = 0
        self.failure_at = failure_at
        self.failure = failure
        self.flushed = False

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def latency_frames(self) -> int:
        return self._latency

    def get_frame(self) -> StampedFrame:
        if self.frame_id == self.failure_at:
            assert self.failure is not None
            raise self.failure
        if self.frame_id >= self.frames:
            pytest.fail("script did not terminate within the scripted capture")
        frame = StampedFrame(self.frame_id, 100 + self.frame_id / self.fps, np.zeros((2, 2, 3), dtype=np.uint8))
        self.now[0] = frame.timestamp
        self.frame_id += 1
        return frame

    def flush(self) -> None:
        self.flushed = True

    def close(self) -> None:
        self.closed.append("capture")


class FakeOutput(OutputDevice):
    def __init__(self, closed: list[str]) -> None:
        self.closed = closed
        self.actions: list[Action] = []

    def execute(self, action: Action) -> None:
        self.actions.append(action)

    def close(self) -> None:
        self.closed.append("output")


class FakeDetector:
    def __init__(self, result: Callable[[StampedFrame], object]) -> None:
        self.result = result
        self.last_inference_frame_id: int | None = None
        self.mounted_evidence: tuple[str, ...] = ()

    def update(self, frame: StampedFrame) -> object:
        self.last_inference_frame_id = frame.frame_id
        return self.result(frame)


class Stack:
    def __init__(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *,
        enemy: Callable[[int], bool] = lambda frame_id: 100 <= frame_id < 140 or 180 <= frame_id < 220,
        low: Callable[[int], bool] = lambda frame_id: False,
        mode: Callable[[int], str] = lambda frame_id: "IN_WORLD",
        config: dict[str, Any] | None = None,
        failure_at: int | None = None, failure: BaseException | None = None,
    ) -> None:
        self.config_dir = tmp_path / "configs"
        self.config_dir.mkdir()
        for name in ("combat.yaml", "hardware.yaml", "buttons.yaml", "rois.yaml", "health.yaml", "enemy.yaml", "survival.yaml"):
            shutil.copy2(REPO_ROOT / "configs" / name, self.config_dir / name)
        (self.config_dir / "loadouts").mkdir()
        shutil.copy2(
            REPO_ROOT / "configs" / "loadouts" / "blazing_scream_warlock.yaml",
            self.config_dir / "loadouts" / "blazing_scream_warlock.yaml",
        )
        values = yaml.safe_load((self.config_dir / "combat.yaml").read_text(encoding="utf-8"))
        values["combat"]["loadout_path"] = "loadouts/blazing_scream_warlock.yaml"
        values["combat"].update(config or {})
        values["combat"]["record_output_dir"] = str(tmp_path / "default_recording")
        (self.config_dir / "combat.yaml").write_text(yaml.safe_dump(values), encoding="utf-8")
        self.config = load_combat_config(self.config_dir, "s09")
        buttons = load_buttons_config(self.config_dir / "buttons.yaml")
        commands = build_command_registry(buttons)
        self.payloads = {name: commands.get(name)() for name in buttons}
        self.closed: list[str] = []
        self.calls: list[str] = []
        self.now = [0.0]
        self.sleeps: list[float] = []
        self.stdout = io.StringIO()
        self.capture = FakeCapture(self.now, self.closed, failure_at=failure_at, failure=failure)
        self.output = FakeOutput(self.closed)
        self.selection: tuple[str, ...] | None = None
        self.loops: list[runner.BotLoop] = []
        self.recorders: list[runner.FrameRecorder] = []
        self.recorded_actions: list[Action] = []

        def capture_factory(path: Path) -> tuple[CaptureSource, StampedFrame]:
            assert path == self.config_dir
            self.calls.append("capture")
            return self.capture, StampedFrame(-1, 100, np.zeros((2, 2, 3), dtype=np.uint8))

        def output_factory(path: Path) -> OutputDevice:
            assert path == self.config_dir
            self.calls.append("output")
            return self.output

        def detector_factory(path: Path, rois: dict, overrides: dict, *, include: tuple[str, ...]) -> dict[str, object]:
            assert path == self.config_dir / "detectors"
            assert rois
            self.calls.append("detectors")
            self.selection = include
            assert "nav_arrow" not in include and "minimap_motion" not in include
            detectors = {
                "minimap_enemy_dots": FakeDetector(
                    lambda frame: MinimapEnemyDotsResult(0, 0, False, {40: 0, 60: 0, 80: 0, 100: 0}),
                ),
                "target_bar_presence": FakeDetector(
                    lambda frame: BorderedBarResult(enemy(frame.frame_id), None, None, None),
                ),
                "target_bar_fill": FakeDetector(lambda frame: None),
                "health_globe": FakeDetector(
                    lambda frame: FillLevelResult(True, 0, 0.2 if low(frame.frame_id) else 1.0, 0),
                ),
                "screen_mode": FakeDetector(
                    lambda frame: ScreenModeResult(mode(frame.frame_id), mode(frame.frame_id), ()),
                ),
            }
            return {name: detectors[name] for name in sorted(include)}

        def sleep(seconds: float) -> None:
            self.sleeps.append(seconds)
            self.now[0] += seconds

        stack = self
        real_loop = runner.BotLoop
        real_recorder = runner.FrameRecorder

        class TrackingLoop(real_loop):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                stack.loops.append(self)

            def stop(self) -> None:
                stack.closed.append("loop")
                super().stop()

        class TrackingRecorder(real_recorder):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                stack.recorders.append(self)

            def record(self, frame: StampedFrame, action: Action | None) -> None:
                if action is not None:
                    stack.recorded_actions.append(action)
                super().record(frame, action)

            def close(self) -> None:
                stack.closed.append("recorder")
                super().close()

        monkeypatch.setattr(runner, "BotLoop", TrackingLoop)
        monkeypatch.setattr(runner, "FrameRecorder", TrackingRecorder)
        self.deps = runner.Dependencies(
            build_capture=capture_factory, build_output=output_factory,
            build_detectors=detector_factory, time=lambda: self.now[0], sleep=sleep, stdout=self.stdout,
        )

    def run(self, *args: str) -> int:
        return runner.main(["--config-dir", str(self.config_dir), "--start-delay", "0", *args], deps=self.deps)

    def name(self, action: Action) -> str:
        name = runner._command_name(action.payload, self.payloads)
        assert name is not None
        return name

    def events(self, path: Path) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (path / "combat_events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_argument_defaults() -> None:
    args = runner.parse_args([])
    assert args.season is None
    assert Path(args.config_dir) == REPO_ROOT / "configs"
    assert args.max_engagements is None
    assert args.start_delay == 3.0
    assert args.record_dir is None
    assert not any((args.skip_opener, args.dry_run, args.record, args.verbose))
    custom = runner.parse_args(["--season", "test", "--max-engagements", "2", "--start-delay", "0.5"])
    assert custom.season == "test" and custom.max_engagements == 2 and custom.start_delay == 0.5


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "invalid"])
def test_invalid_engagement_argument(value: str) -> None:
    with pytest.raises(SystemExit) as exc:
        runner.parse_args(["--max-engagements", value])
    assert exc.value.code == 2


@pytest.mark.parametrize("value", ["-1", "nan", "inf", "invalid"])
def test_invalid_start_delay_argument(value: str) -> None:
    with pytest.raises(SystemExit) as exc:
        runner.parse_args(["--start-delay", value])
    assert exc.value.code == 2


def test_fake_stack_end_to_end_two_engagements_and_cadence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)
    assert stack.run("--max-engagements", "2") == 0
    assert stack.calls == ["detectors", "capture", "output"]
    assert stack.selection == stack.config.detectors
    assert stack.capture.flushed
    assert stack.closed == ["loop", "output", "capture"]
    names = [stack.name(action) for action in stack.output.actions]
    assert names[0] == "press_rb"
    assert names.count("press_rb") == 1
    assert names.count("press_left_trigger") == 2
    assert names.count("press_lb") == 0
    assert set(names) == {"press_rb", "press_left_trigger", "sustain_a"}
    engagement_groups: list[list[Action]] = []
    for action in stack.output.actions[1:]:
        if stack.name(action) == "press_left_trigger":
            engagement_groups.append([])
        else:
            assert stack.name(action) == "sustain_a"
            engagement_groups[-1].append(action)
    loadout = stack.loops[0].processor._loadout
    assert loadout.sustain is not None
    for actions in engagement_groups:
        assert len(actions) > 1
        assert all(right.frame_id - left.frame_id == loadout.sustain.refresh_ticks for left, right in zip(actions, actions[1:]))
    for action in stack.output.actions:
        assert action.payload == stack.payloads[stack.name(action)]
        assert "__combat_state" not in action.payload
        assert any(key.endswith("_duration") for key in action.payload)
    summary = stack.stdout.getvalue()
    assert "TERMINAL status=max_engagements engagements=2 potions_used=0" in summary
    assert "engage_casts=2 openers_sent=1" in summary
    assert f"sustains_sent={names.count('sustain_a')}" in summary
    assert "rotation_casts=0" in summary
    assert f"ticks={stack.capture.frame_id}" in summary
    assert f"elapsed_s={(stack.capture.frame_id - 1) / stack.capture.fps:.3f}" in summary
    assert stack.loops[0].achieved_fps == pytest.approx(stack.capture.fps)
    assert f"fps={stack.loops[0].achieved_fps}" in summary
    assert summary.count("sustain refresh x") == 2
    assert "[f=0] CAST press_rb" in summary
    assert "state: START -> IDLE" in summary
    assert stack.loops[0].history.capacity == stack.config.history_capacity
    assert stack.loops[0].processor._latency_frames == stack.capture.latency_frames


def test_skip_opener_and_potion_logging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch, enemy=lambda i: 5 <= i < 50, low=lambda i: i in (10, 11))
    assert stack.run("--skip-opener", "--max-engagements", "1") == 0
    names = [stack.name(action) for action in stack.output.actions]
    assert "press_rb" not in names
    assert names[0] == "press_left_trigger"
    assert names.count("press_lb") == 1
    assert "CAST press_lb POTION" in stack.stdout.getvalue()
    assert "openers_sent=0" in stack.stdout.getvalue()
    assert "potions_used=1" in stack.stdout.getvalue()


def test_dry_run_never_constructs_real_output_and_names_actions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)
    assert stack.run("--dry-run", "--max-engagements", "2") == 0
    assert stack.calls == ["detectors", "capture"]
    assert not stack.output.actions
    assert stack.closed == ["loop", "capture"]
    text = stack.stdout.getvalue()
    assert "DRY-RUN f=0 press_rb" in text
    assert "press_left_trigger" in text and "sustain_a" in text


def test_dry_run_unknown_payload_prints_raw_payload() -> None:
    stdout = io.StringIO()
    output = runner.DryRunOutput({}, stdout)
    output.execute(Action(4, 0.5, {"unexpected": 7}))
    output.close()
    assert "DRY-RUN f=4 {'unexpected': 7}" in stdout.getvalue()


@pytest.mark.parametrize("failure,exit_code", [(RuntimeError("capture failed"), None), (KeyboardInterrupt(), 130)])
def test_cleanup_on_capture_exception_or_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: BaseException, exit_code: int | None,
) -> None:
    stack = Stack(tmp_path, monkeypatch, failure_at=120, failure=failure)
    record_dir = tmp_path / "record"
    if exit_code is None:
        with pytest.raises(RuntimeError, match="capture failed"):
            stack.run("--record", "--record-dir", str(record_dir))
    else:
        assert stack.run("--record", "--record-dir", str(record_dir)) == exit_code
        assert "TERMINAL status=interrupted" in stack.stdout.getvalue()
        duration = next(value for key, value in stack.payloads["sustain_a"].items() if key.endswith("_duration"))
        assert f"self-releases within {duration} ms" in stack.stdout.getvalue()
        assert stack.events(record_dir)[-1]["status"] == "interrupted"
    assert stack.closed == ["loop", "recorder", "output", "capture"]
    assert not stack.loops[0].is_running
    assert stack.recorders[0]._closed


def test_record_refuses_nonempty_directory_before_factories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)
    path = tmp_path / "record"
    path.mkdir()
    sentinel = path / "existing.txt"
    sentinel.write_text("keep", encoding="utf-8")
    assert stack.run("--record", "--record-dir", str(path)) != 0
    assert stack.calls == []
    assert "REFUSING" in stack.stdout.getvalue() and str(path) in stack.stdout.getvalue()
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (path / "combat_events.jsonl").exists()


def test_record_refuses_file_path_before_hardware(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)
    path = tmp_path / "record"
    path.write_text("not a directory", encoding="utf-8")
    assert stack.run("--record", "--record-dir", str(path)) != 0
    assert not stack.calls


def test_empty_record_dir_writes_events_and_decorates_only_recorded_actions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stack = Stack(tmp_path, monkeypatch, enemy=lambda i: 2 <= i < 35)
    record_dir = tmp_path / "record"
    record_dir.mkdir()
    assert stack.run("--record", "--record-dir", str(record_dir), "--skip-opener", "--max-engagements", "1") == 0
    assert stack.closed == ["loop", "recorder", "output", "capture"]
    events = stack.events(record_dir)
    assert {"transition", "action", "terminal"} == {event["event"] for event in events}
    required = {
        "frame_id", "timestamp", "combat_state", "event",
        "enemy_present", "enemy_nearby", "dots_in_radius", "diagnostic_counts",
        "target_bar_present", "health_low", "screen_mode",
    }
    for event in events:
        assert required <= event.keys()
        assert isinstance(event["frame_id"], int)
        assert event["timestamp"] == 100 + event["frame_id"] / stack.capture.fps
        assert event["combat_state"] in {state.value for state in runner.CombatState}
        assert event["screen_mode"] == "IN_WORLD"
        assert event["enemy_nearby"] is False
        assert event["dots_in_radius"] == 0
        assert event["diagnostic_counts"] == {"40": 0, "60": 0, "80": 0, "100": 0}
        if event["event"] == "action":
            assert event["payload"] == stack.payloads[event["command"]]
    assert events[-1]["event"] == "terminal"
    assert events[-1]["status"] == "max_engagements"
    assert events[-1]["combat_state"] == "terminal"
    assert len([e for e in events if e["event"] == "action"]) == len(stack.output.actions)
    action_events = {event["frame_id"]: event for event in events if event["event"] == "action"}
    assert len(stack.recorded_actions) == len(stack.output.actions)
    for original, recorded in zip(stack.output.actions, stack.recorded_actions):
        assert original.payload == stack.payloads[stack.name(original)]
        assert recorded.payload == {
            **original.payload, "__combat_state": action_events[original.frame_id]["combat_state"],
        }
    action_log = [json.loads(line) for line in (record_dir / "actions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["action"] is not None and "__combat_state" in row["action"] for row in action_log)
    assert list((record_dir / "frames").glob("*.jpg"))


def test_record_default_directory_resolves_config_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch, enemy=lambda i: False, config={"idle_clear_seconds": 0.05})
    assert stack.run("--record", "--skip-opener") == 0
    assert (Path(stack.config.record_output_dir) / "combat_events.jsonl").is_file()


@pytest.mark.parametrize(
    ("status", "code", "enemy", "mode", "config", "args"),
    [
        ("combat_clear", 0, lambda i: False, lambda i: "IN_WORLD", {"idle_clear_seconds": 0.1}, ["--skip-opener"]),
        ("max_engagements", 0, lambda i: 2 <= i < 20, lambda i: "IN_WORLD", {}, ["--skip-opener", "--max-engagements", "1"]),
        ("combat_timeout", 2, lambda i: True, lambda i: "IN_WORLD", {"engagement_timeout_seconds": 0.1}, ["--skip-opener"]),
        ("character_dead", 3, lambda i: True, lambda i: "DEATH" if i >= 5 else "IN_WORLD", {}, ["--skip-opener"]),
    ],
)
def test_terminal_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, code: int,
    enemy: Callable[[int], bool], mode: Callable[[int], str], config: dict, args: list[str],
) -> None:
    stack = Stack(tmp_path, monkeypatch, enemy=enemy, mode=mode, config=config)
    assert stack.run(*args) == code
    assert runner.EXIT_CODES[status] == code
    assert f"TERMINAL status={status}" in stack.stdout.getvalue()
    assert stack.closed == ["loop", "output", "capture"]


def test_preflight_contains_sustain_timing_thresholds_and_detectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch, enemy=lambda i: False, config={"idle_clear_seconds": 0.1})
    assert stack.run("--skip-opener") == 0
    text = stack.stdout.getvalue()
    duration = next(value for key, value in stack.payloads["sustain_a"].items() if key.endswith("_duration"))
    loadout = stack.loops[0].processor._loadout
    assert loadout.sustain is not None
    refresh = loadout.sustain.refresh_ticks / stack.capture.fps * 1000
    assert f"press duration={duration} ms refresh period={refresh:g} ms" in text
    assert f"latency_frames={stack.capture.latency_frames}" in text
    assert "loadout=blazing_scream_warlock" in text
    assert "opener=['press_rb'] engage=['press_left_trigger'] sustain=sustain_a potion=press_lb" in text
    for key in (
        "opener_settle_seconds", "idle_clear_seconds", "engagement_timeout_seconds",
        "kill_verify_extra_ticks", "max_engagements",
    ):
        assert f"{key}={getattr(stack.config, key):g}" in text
    assert str(sorted(stack.config.detectors)) in text


def test_countdown_before_start_and_verbose_throttling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)
    assert stack.run("--max-engagements", "2", "--verbose", "--start-delay", "2.5") == 0
    text = stack.stdout.getvalue()
    assert sum(stack.sleeps) == pytest.approx(2.5)
    assert text.index("run_combat:") < text.index("Starting in") < text.index("[f=0] CAST")
    diagnostics = [line for line in text.splitlines() if "enemy_present=" in line]
    assert len(diagnostics) == stack.capture.frame_id // runner.VERBOSE_STATE_INTERVAL_TICKS
    assert all("target_bar_present=" in line and "health_low=" in line and "screen_mode=" in line
               and "enemy_nearby=" in line and "dots_in_radius=" in line and "diagnostic_counts=" in line
               for line in diagnostics)
    assert text.count("] ACTION ") == len(stack.output.actions)


def test_interrupted_countdown_cleans_up_before_any_actions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)

    def interrupt_sleep(seconds: float) -> None:
        raise KeyboardInterrupt

    stack.deps = replace(stack.deps, sleep=interrupt_sleep)
    assert stack.run("--start-delay", "3") == 130
    assert not stack.output.actions
    assert stack.closed == ["loop", "output", "capture"]
    assert "ticks=0 elapsed_s=0.000" in stack.stdout.getvalue()


def test_output_factory_failure_closes_already_open_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)

    def fail_output(path: Path) -> OutputDevice:
        raise RuntimeError("output startup failed")

    stack.deps = replace(stack.deps, build_output=fail_output)
    with pytest.raises(RuntimeError, match="output startup failed"):
        stack.run()
    assert stack.closed == ["capture"]


def test_output_startup_interrupt_returns_130_and_closes_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)

    def interrupt_output(path: Path) -> OutputDevice:
        raise KeyboardInterrupt

    stack.deps = replace(stack.deps, build_output=interrupt_output)
    assert stack.run() == 130
    assert stack.closed == ["capture"]
    assert "TERMINAL status=interrupted engagements=0" in stack.stdout.getvalue()
    assert "ticks=0 elapsed_s=0.000" in stack.stdout.getvalue()


def test_capture_startup_interrupt_records_terminal_without_actions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)
    record_dir = tmp_path / "record"

    def interrupt_capture(path: Path) -> tuple[CaptureSource, StampedFrame]:
        raise KeyboardInterrupt

    stack.deps = replace(stack.deps, build_capture=interrupt_capture)
    assert stack.run("--record", "--record-dir", str(record_dir)) == 130
    assert not stack.output.actions
    assert not stack.closed
    events = stack.events(record_dir)
    assert len(events) == 1
    assert events[0]["event"] == "terminal" and events[0]["status"] == "interrupted"
    assert events[0]["frame_id"] == -1


def test_sustain_safety_error_closes_devices_without_emitting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch)
    stack.capture._fps = 30
    with pytest.raises(ValueError, match="sustain refresh period"):
        stack.run()
    assert not stack.output.actions
    assert stack.closed == ["loop", "output", "capture"]


def test_explicit_season_override_and_cli_limit_are_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch, enemy=lambda i: 2 <= i < 20)
    season_dir = stack.config_dir / "seasons" / "test"
    season_dir.mkdir(parents=True)
    selection = ["screen_mode", "health_globe", "target_bar_presence"]
    (season_dir / "overrides.yaml").write_text(yaml.safe_dump({"combat": {
        "detectors": selection, "history_capacity": 5, "max_engagements": 8,
        "kill_verify_extra_ticks": 4,
    }}), encoding="utf-8")
    stack.capture._latency = 11
    assert stack.run("--season", "test", "--skip-opener", "--max-engagements", "1") == 0
    assert stack.selection == tuple(selection)
    assert stack.loops[0].history.capacity == 5
    text = stack.stdout.getvalue()
    assert "season=test" in text and "latency_frames=11" in text
    assert "kill_verify_extra_ticks=4 max_engagements=1" in text


def test_cleanup_error_does_not_prevent_capture_close(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stack = Stack(tmp_path, monkeypatch, enemy=lambda i: False, config={"idle_clear_seconds": 0.1})

    def fail_close() -> None:
        stack.closed.append("output")
        raise RuntimeError("output close failed")

    monkeypatch.setattr(stack.output, "close", fail_close)
    with pytest.raises(RuntimeError, match="output close failed"):
        stack.run("--skip-opener")
    assert stack.closed == ["loop", "output", "capture"]


def test_cli_help_works_without_hardware() -> None:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_combat.py"), "--help"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert "Run M1 parked combat" in result.stdout
    for option in (
        "--season", "--config-dir", "--max-engagements", "--skip-opener",
        "--dry-run", "--record", "--record-dir", "--verbose", "--start-delay",
    ):
        assert option in result.stdout
