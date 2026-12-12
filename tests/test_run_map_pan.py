from __future__ import annotations

from dataclasses import replace
import io
import json
import math
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_map_pan as runner
from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.map_pan import MapPanResult
from d4_bot.map_pan_config import load_map_pan_config
from d4_bot.commands import build_command_registry, load_buttons_config
from framework.contrib.detection import ScreenModeResult
from framework.interfaces import Action, StampedFrame
from test_run_combat import FakeCapture, FakeDetector, FakeOutput


class Capture(FakeCapture):
    def __init__(self, now, closed, image):
        super().__init__(now, closed, latency=2, frames=1000)
        self.image = image

    def get_frame(self):
        frame = super().get_frame()
        return replace(frame, frame=self.image)


def hover(frame, present=True):
    return MapHoverResult(present, 1, None, None, 0, 0, 0, None, False,
                          None, None, None, frame.frame_id)


def setup(tmp_path, monkeypatch, *, present=lambda frame: True):
    now = [100.0]
    closed = []
    stdout = io.StringIO()
    rng = np.random.default_rng(42)
    gray = cv2.GaussianBlur(rng.integers(0, 256, (300, 480), dtype=np.uint8), (3, 3), 0)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    capture = Capture(now, closed, image)
    output = FakeOutput(closed)
    config = replace(load_map_pan_config(ROOT / "configs", "s14"),
                     scale_roi=(0, 0, 480, 300), reticle_mask=(0, 0, 1, 1),
                     scale_hud_masks=())
    monkeypatch.setattr(runner, "load_map_pan_config", lambda *args: config)

    def detectors(path, rois, overrides, *, include, **kwargs):
        all_detectors = {
            "screen_mode": FakeDetector(lambda frame: ScreenModeResult("MAP", "MAP", ())),
            "map_hover": FakeDetector(lambda frame: hover(frame, present(frame))),
            "map_icons": FakeDetector(lambda frame: None),
            "map_pan": FakeDetector(lambda frame: None),
            "map_legend": FakeDetector(lambda frame: None),
        }
        return {name: all_detectors[name] for name in include}

    deps = runner.Dependencies(
        build_capture=lambda path: (capture, StampedFrame(-1, 100, image)),
        build_output=lambda path: output, build_detectors=detectors,
        build_text_engine=lambda: SimpleNamespace(warmup=lambda: None),
        time=lambda: now[0], stdout=stdout,
    )
    args = ["--config-dir", str(ROOT / "configs"), "--record-dir", str(tmp_path / "run"),
            "--start-delay", "0"]
    return args, deps, capture, output, stdout, closed, now


def fake_skill(monkeypatch, outcome="on_target", payload=None, created=None):
    class Skill:
        def __init__(self, commands, config, survival, latency, kind, selector, *, log_stream, phase_gate=None,
                     expected_title=None):
            if created is not None:
                created.append({"kind": kind, "expected_title": expected_title})
            else:
                assert kind == "waypoint" and expected_title is None
            self.phase = "evaluating"
            candidates = (SimpleNamespace(cx=1000, cy=540), SimpleNamespace(cx=919, cy=540))
            assert selector(candidates) is candidates[1]
            self.outcome = None
            self.logs = []
            self.speed_estimates = {"FAR": 430, "NEAR": 600}
            self._push = self._position = self._fps = self._last_pan_id = None
            self.calls = 0

        def step(self, frame, state, services):
            self.calls += 1
            if self.calls == 1 and payload is not None:
                return Action(frame.frame_id, frame.timestamp, payload)
            self.outcome = outcome
            return None

    monkeypatch.setattr(runner, "MapPanSkill", Skill)


@pytest.mark.parametrize(("outcome", "code"), [
    ("on_target", 0), ("target_lost", 5), ("zoom_failed", 5), ("map_lost", 5),
])
def test_pan_outcomes_and_neutral(tmp_path, monkeypatch, outcome, code):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    fake_skill(monkeypatch, outcome, {"move_x": 10, "move_y": -5, "move_duration": 50})
    assert runner.main(args, deps=deps) == code
    assert [a.payload for a in output.actions] == [
        {"move_x": 10, "move_y": -5, "move_duration": 50}, runner.NEUTRAL,
    ]
    assert f"outcome={outcome}" in stdout.getvalue()
    assert "speed_estimates=" in stdout.getvalue()
    assert closed == ["capture", "output"]


@pytest.mark.parametrize("bad", [
    {"button_1": 1, "button_1_duration": 80},
    {"button_2": 1, "button_2_duration": 80},
    {"hat_y": -1, "hat_duration": 80},
    {"aim_x": 1, "aim_y": 100, "aim_duration": 80},
    {"move_x": 0, "move_y": 0, "move_duration": 9999},
    {"move_x": 0, "move_y": 0, "move_duration": 1, "button_1": 1},
])
def test_unsafe_skill_action_never_reaches_device(tmp_path, monkeypatch, bad):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    fake_skill(monkeypatch, payload=bad)
    with pytest.raises(ValueError, match="unsafe"):
        runner.main(args, deps=deps)
    assert [a.payload for a in output.actions] == [runner.NEUTRAL]


@pytest.mark.parametrize("index", [0, 1, 2])
def test_map_not_open_refuses_after_three_fresh_reads(tmp_path, monkeypatch, index):
    args, deps, capture, output, stdout, closed, now = setup(
        tmp_path, monkeypatch, present=lambda frame: frame.frame_id != index)
    fake_skill(monkeypatch, payload={"move_x": 10, "move_y": 0, "move_duration": 50})
    assert runner.main(args, deps=deps) == 4
    assert capture.frame_id == 3
    assert [a.payload for a in output.actions] == [runner.NEUTRAL]
    assert "outcome=map_not_open" in stdout.getvalue()


def test_interrupt_and_dry_run(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    capture.failure_at = 0
    capture.failure = KeyboardInterrupt()
    fake_skill(monkeypatch)
    assert runner.main(args, deps=deps) == 130
    assert [a.payload for a in output.actions] == [runner.NEUTRAL]
    args[-3] = str(tmp_path / "dry")
    deps = replace(deps, build_output=lambda path: pytest.fail("dry-run opened device"))
    assert runner.main(args + ["--dry-run"], deps=deps) == 130
    assert "DRY-RUN" in stdout.getvalue()


def test_dry_run_prints_skill_action_and_neutral_without_opening_device(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    commands = build_command_registry(load_buttons_config(ROOT / "configs" / "buttons.yaml"))
    zoom_in = commands.get("map_zoom_in")()
    fake_skill(monkeypatch, payload=zoom_in)
    deps = replace(deps, build_output=lambda path: pytest.fail("dry-run opened device"))
    assert runner.main(args + ["--dry-run", "--record"], deps=deps) == 0
    assert not output.actions
    assert "DRY-RUN f=3" in stdout.getvalue()
    assert "DRY-RUN f=-1" in stdout.getvalue()
    entries = [json.loads(line) for line in (tmp_path / "run" / "actions.jsonl").read_text().splitlines()]
    assert entries[3]["action"] == zoom_in
    assert (tmp_path / "run" / "map_pan.jsonl").exists()


def test_title_is_read_from_final_frame_after_neutral(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    fake_skill(monkeypatch)
    old_build = deps.build_detectors
    title_reads = []

    def detectors(path, rois, overrides, *, include, **kwargs):
        detectors = old_build(path, rois, overrides, include=include, **kwargs)
        if include == ("map_hover",):
            assert overrides["detectors"]["map_hover"]["text"]["enabled"]

            def title(frame):
                assert output.actions[-1].payload == runner.NEUTRAL
                title_reads.append(frame.frame_id)
                return replace(hover(frame), card_rect=(1, 1, 10, 10), title="Kyovashad")

            detectors["map_hover"] = FakeDetector(title)
        else:
            detectors["map_hover"] = FakeDetector(
                lambda frame: replace(hover(frame), card_rect=(1, 1, 10, 10)))
        return detectors

    deps = replace(deps, build_detectors=detectors)
    assert runner.main(args, deps=deps) == 0
    assert title_reads == [3]
    assert "card_title='Kyovashad'" in stdout.getvalue()


def test_pan_summary_reports_snap_zoom_push_and_frame_metrics(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    original = deps.build_detectors

    def detectors(path, rois, overrides, *, include, **kwargs):
        found = original(path, rois, overrides, include=include, **kwargs)
        if "map_pan" in found:
            found["map_pan"] = FakeDetector(
                lambda frame: MapPanResult(200, 0, 1, frame.frame_id, True, 3))
        return found

    class Skill:
        def __init__(self, *args, **kwargs):
            self.outcome = None
            self.phase = "evaluating"
            self.speed_estimates = {"FAR": 420, "NEAR": 600}
            self._push = {"start_id": 0, "expected_speed": 100}
            self._position = np.array([1018, 540])
            self._fps = 60
            self._last_pan_id = None
            self.logs = [
                {"event": "push"}, {"event": "zoom", "frame_id": 2, "push": {"aim_y": 100}},
                {"event": "decision", "scale_ratio": 1.3},
            ]

        def step(self, frame, state, services):
            self.outcome = "on_target"
            return None

    monkeypatch.setattr(runner, "MapPanSkill", Skill)
    deps = replace(deps, build_detectors=detectors)
    assert runner.main(args, deps=deps) == 0
    result = stdout.getvalue()
    assert "measured_fps=" in result and "decision_age_max_s=" in result
    assert "pushes=1" in result and "'FAR': 420" in result and "'NEAR': 600" in result
    assert '"jump_px": 200.0' in result and '"distance_before_px": 100.0' in result
    assert '"ratio": 1.3' in result and '"frame_id": 2' in result


def test_phase_gate_is_wired_and_phase_metrics_reported(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    original = deps.build_detectors
    gates = []

    def detectors(path, rois, overrides, *, include, **kwargs):
        gates.append(kwargs.get("phase_gate"))
        return original(path, rois, overrides, include=include, **kwargs)

    class Skill:
        def __init__(self, *args, phase_gate=None, **kwargs):
            gates.append(phase_gate)
            self.outcome = None
            self.phase = "evaluating"
            self.speed_estimates = {}
            self._push = self._position = self._fps = self._last_pan_id = None
            self.logs = []
            self.calls = 0

        def step(self, frame, state, services):
            self.calls += 1
            self.phase = "moving" if self.calls < 6 else "evaluating"
            if self.calls == 9:
                self.outcome = "on_target"
            return None

    monkeypatch.setattr(runner, "MapPanSkill", Skill)
    deps = replace(deps, build_detectors=detectors)
    assert runner.main(args, deps=deps) == 0
    # title OCR detector (ungated), pan detectors and skill share one gate
    assert gates[0] is None and isinstance(gates[1], runner.PhaseGate) and gates[2] is gates[1]
    result = stdout.getvalue()
    metrics = dict(item.split("=") for item in next(
        line for line in result.splitlines() if line.startswith("moving_seconds=")).split())
    assert float(metrics["moving_seconds"]) > 0 and float(metrics["evaluating_seconds"]) > 0
    assert metrics["moving_fps"] != "None" and metrics["evaluating_fps"] != "None"
    assert "total_seconds" in metrics


def test_phase_gate_off_builds_ungated_detectors(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "load_map_pan_config",
                        lambda *a: replace(load_map_pan_config(ROOT / "configs", "s14"), phase_gate=False))
    original = deps.build_detectors
    seen = []

    def detectors(path, rois, overrides, *, include, **kwargs):
        seen.append("phase_gate" in kwargs)
        return original(path, rois, overrides, include=include, **kwargs)

    fake_skill(monkeypatch)
    assert runner.main(args, deps=replace(deps, build_detectors=detectors)) == 0
    assert seen == [False, False]


def test_missing_ocr_fails_explicitly_and_neutralizes(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)

    def missing():
        raise RuntimeError("EasyOCR is required for card title reading")

    deps = replace(deps, build_text_engine=missing)
    with pytest.raises(RuntimeError, match="EasyOCR"):
        runner.main(args, deps=deps)
    assert [action.payload for action in output.actions] == [runner.NEUTRAL]
    assert not capture.flushed


def test_stability_resets_on_frame_gap(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    config = runner.load_map_pan_config(None, None)
    state = SimpleNamespace(map_hover=None)
    stable = runner.Stability(config)
    for frame_id in range(31):
        stable.observe(StampedFrame(frame_id, 100 + frame_id / 60, capture.image), state)
    assert stable.count == 30
    stable.observe(StampedFrame(40, 101, capture.image), state)
    assert stable.count == 0


def test_deadline_prevents_action_and_neutralizes(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    fake_skill(monkeypatch, payload={"move_x": 10, "move_y": 0, "move_duration": 50})
    old_get_frame = capture.get_frame

    def slow():
        frame = old_get_frame()
        now[0] = 190.0
        return frame

    capture.get_frame = slow
    assert runner.main(args, deps=deps) == 5
    assert "outcome=timeout" in stdout.getvalue()
    assert [a.payload for a in output.actions] == [runner.NEUTRAL]


def test_watchdog_neutralizes_while_capture_is_blocked(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    fake_skill(monkeypatch)
    monkeypatch.setattr(runner, "LIMIT_SECONDS", 0.1)
    released = threading.Event()
    old_execute = output.execute

    def execute(action):
        old_execute(action)
        if action.payload == runner.NEUTRAL:
            released.set()

    def blocked_frame():
        assert released.wait(2), "deadline did not neutralize the blocked capture"
        return StampedFrame(0, time.monotonic(), capture.image)

    capture.get_frame = blocked_frame
    output.execute = execute
    deps = replace(deps, time=time.monotonic)
    assert runner.main(args, deps=deps) == 5
    assert [a.payload for a in output.actions] == [runner.NEUTRAL]
    assert "outcome=timeout" in stdout.getvalue()


def test_probe_scaled_frames_and_saturation(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    original = output.execute
    tap_frames = []
    scaled = cv2.warpAffine(capture.image, cv2.getRotationMatrix2D((240, 150), 0, 1.3), (480, 300))

    def execute(action):
        original(action)
        if action.payload != runner.NEUTRAL:
            tap_frames.append(action.frame_id)
            if len(tap_frames) == 1:
                capture.image = scaled

    output.execute = execute
    args += ["--mode", "zoom-probe", "--aim-y", "60", "--duration-ms", "80",
             "--taps", "3", "--gap-seconds", "0"]
    assert runner.main(args, deps=deps) == 0
    entries = [json.loads(line) for line in (tmp_path / "run" / "zoom_probe.jsonl").read_text().splitlines()]
    assert len(entries) == 3
    assert entries[0]["ratio"] == pytest.approx(1.3, rel=0.03)
    assert [entry["no_op"] for entry in entries] == [False, True, True]
    assert [entry["send_frame_id"] for entry in entries] == tap_frames
    assert all(entry["before_frame_id"] == entry["send_frame_id"] for entry in entries)
    assert all(entry["after_frame_id"] >= entry["send_frame_id"] + 35 + 30 for entry in entries)
    assert "saturation_taps=3" in stdout.getvalue()
    assert f"product={math.prod(e['ratio'] for e in entries)}" in stdout.getvalue()
    assert all(a.payload == {"aim_x": 0, "aim_y": 60, "aim_duration": 80}
               for a in output.actions[:-1])
    assert output.actions[-1].payload == runner.NEUTRAL


def test_real_skill_zoom_actions_are_guarded_and_logged(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    assert runner.main(args, deps=deps) == 5
    entries = [json.loads(line) for line in (tmp_path / "run" / "map_pan.jsonl").read_text().splitlines()]
    zooms = [entry for entry in entries if entry["event"] == "zoom"]
    ratios = [entry["scale_ratio"] for entry in entries if "scale_ratio" in entry]
    assert zooms and ratios and all(ratio == pytest.approx(1, abs=0.01) for ratio in ratios)
    assert "outcome=zoom_failed" in stdout.getvalue()
    commands = build_command_registry(load_buttons_config(ROOT / "configs" / "buttons.yaml"))
    zooms = (commands.get("map_zoom_in")(), commands.get("map_zoom_out")())
    assert all(action.payload in zooms for action in output.actions[:-1])
    assert output.actions[-1].payload == runner.NEUTRAL


@pytest.mark.parametrize("args", [
    ["--mode", "zoom-probe"], ["--mode", "zoom-probe", "--aim-y", "101", "--duration-ms", "20", "--taps", "1"],
    ["--mode", "zoom-probe", "--aim-y", "0", "--duration-ms", "19", "--taps", "1"],
    ["--mode", "zoom-probe", "--aim-y", "0", "--duration-ms", "20", "--taps", "13"],
    ["--gap-seconds", "nan"], ["--start-delay", "-1"],
    ["--target-kind", "dungeon"], ["--target-kind", "whisper"], ["--expect-title", "  "],
    ["--mode", "zoom-probe", "--aim-y", "0", "--duration-ms", "20", "--taps", "1", "--expect-title", "x"],
])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit):
        runner.parse_args(args)


def test_target_options_parse_with_defaults():
    args = runner.parse_args([])
    assert args.target_kind == "waypoint" and args.expect_title is None
    for kind in ("waypoint", "city", "whisper_fight"):
        assert runner.parse_args(["--target-kind", kind]).target_kind == kind
    assert runner.parse_args(["--expect-title", " Fool's Quarry "]).expect_title == "Fool's Quarry"


@pytest.mark.parametrize(("expected", "title", "matched"), [
    (None, "Kyovashad", None), ("kyova", "Kyovashad", True), ("QUARRY", "Fool's Quarry", True),
    ("Kyovashad", "Fool's Quarry", False), ("Kyovashad", None, False),
])
def test_title_matches_is_case_insensitive_substring(expected, title, matched):
    assert runner.title_matches(expected, title) is matched


def _title_detectors(deps, output, title, seen):
    old_build = deps.build_detectors

    def detectors(path, rois, overrides, *, include, **kwargs):
        found = old_build(path, rois, overrides, include=include, **kwargs)
        seen.append((include, overrides.get("detectors", {}).get("map_hover", {}).get("text"),
                     "text_engine" in kwargs))
        if include == ("map_hover",):
            found["map_hover"] = FakeDetector(
                lambda frame: replace(hover(frame), card_rect=(1, 1, 10, 10), card_kind="waypoint", title=title))
        else:
            found["map_hover"] = FakeDetector(
                lambda frame: replace(hover(frame), card_rect=(1, 1, 10, 10), card_kind="waypoint"))
        return found

    return replace(deps, build_detectors=detectors)


@pytest.mark.parametrize(("expect", "matched"), [("fool's", True), ("Kyovashad", False)])
def test_kind_and_title_plumbing_and_summary(tmp_path, monkeypatch, expect, matched):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    created, seen = [], []
    fake_skill(monkeypatch, payload={"move_x": 10, "move_y": 0, "move_duration": 50}, created=created)
    deps = _title_detectors(deps, output, "Fool's Quarry", seen)
    assert runner.main(args + ["--target-kind", "city", "--expect-title", expect], deps=deps) == 0
    assert created == [{"kind": "city", "expected_title": expect}]
    pan_build = next(s for s in seen if "map_pan" in s[0])
    assert pan_build[1] == {"enabled": True, "cadence": 1} and pan_build[2]
    line = next(l for l in stdout.getvalue().splitlines() if l.startswith("target_kind="))
    assert line.startswith("target_kind=city card_kind=waypoint card_title=\"Fool's Quarry\"")
    assert f"title_matched={matched}" in line
    assert [a.payload for a in output.actions] == [
        {"move_x": 10, "move_y": 0, "move_duration": 50}, runner.NEUTRAL]


def test_default_target_keeps_pan_hover_without_ocr(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    created, seen = [], []
    fake_skill(monkeypatch, created=created)
    deps = _title_detectors(deps, output, "Kyovashad", seen)
    assert runner.main(args, deps=deps) == 0
    assert created == [{"kind": "waypoint", "expected_title": None}]
    pan_build = next(s for s in seen if "map_pan" in s[0])
    assert pan_build[1] is None and not pan_build[2]
    assert "target_kind=waypoint" in stdout.getvalue() and "title_matched=None" in stdout.getvalue()


@pytest.mark.parametrize("bad", [
    {"button_1": 1, "button_1_duration": 80}, {"button_2": 1, "button_2_duration": 80},
    {"hat_y": -1, "hat_duration": 80}, {"aim_x": 1, "aim_y": 100, "aim_duration": 80},
])
def test_target_options_keep_safety_list(tmp_path, monkeypatch, bad):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch)
    fake_skill(monkeypatch, payload=bad, created=[])
    with pytest.raises(ValueError, match="unsafe"):
        runner.main(args + ["--target-kind", "whisper_fight", "--expect-title", "x"], deps=deps)
    assert [a.payload for a in output.actions] == [runner.NEUTRAL]


def test_target_options_still_refuse_closed_map(tmp_path, monkeypatch):
    args, deps, capture, output, stdout, closed, now = setup(tmp_path, monkeypatch, present=lambda frame: False)
    fake_skill(monkeypatch, payload={"move_x": 10, "move_y": 0, "move_duration": 50}, created=[])
    assert runner.main(args + ["--target-kind", "city", "--expect-title", "x"], deps=deps) == 4
    assert [a.payload for a in output.actions] == [runner.NEUTRAL]
