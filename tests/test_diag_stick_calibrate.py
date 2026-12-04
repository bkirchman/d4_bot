from __future__ import annotations

import io
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import diag_stick_calibrate as diag
from framework.interfaces import Action, StampedFrame


class FakeCapture:
    def __init__(self, fps: int = 20, latency: int = 2, fail_at: int | None = None,
                 failure: BaseException | None = None) -> None:
        self.fps = fps
        self.latency_frames = latency
        self.fail_at = fail_at
        self.failure = failure
        self.index = 0
        self.closed = False
        self.texture = np.random.default_rng(42).integers(0, 256, (64, 64), dtype=np.uint8)

    def get_frame(self) -> StampedFrame:
        if self.index == self.fail_at:
            assert self.failure is not None
            raise self.failure
        timestamp = self.index / self.fps
        image = np.roll(self.texture, -round(timestamp * 10), axis=1)
        frame = StampedFrame(self.index, timestamp, image)
        self.index += 1
        return frame

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeOutput:
    def __init__(self) -> None:
        self.actions: list[Action] = []
        self.closed = False

    def execute(self, action: Action) -> None:
        self.actions.append(action)

    def close(self) -> None:
        self.closed = True


def deps_for(capture: FakeCapture, output: FakeOutput) -> diag.Dependencies:
    return diag.Dependencies(
        build_capture=lambda path: (capture, StampedFrame(-1, 0, None)),
        build_output=lambda path: output, clock=lambda: 0.0, sleep=lambda seconds: None,
        stdout=io.StringIO(), stderr=io.StringIO(),
    )


def config_dir(tmp_path: Path) -> Path:
    target = tmp_path / "configs"
    target.mkdir()
    (target / "hardware.yaml").write_bytes((ROOT / "configs" / "hardware.yaml").read_bytes())
    (target / "rois.yaml").write_text("minimap: [0, 0, 64, 64]\n", encoding="utf-8")
    return target


def result(error: float = 0.0, speed: float = 10.0, reliable: bool = True) -> diag.Measurement:
    return diag.Measurement(0, 100, 0, speed, 0, error, speed, 1.0, error, False, reliable)


@pytest.mark.parametrize(("heading", "expected"), [
    (0, (100, 0)), (45, (71, 71)), (90, (0, 100)), (135, (-71, 71)),
    (180, (-100, 0)), (225, (-71, -71)), (270, (0, -100)), (315, (71, -71)),
])
def test_heading_payload_screen_coordinates(heading: int, expected: tuple[int, int]) -> None:
    payload = diag.stick_payload(heading, 100, 1.5)
    assert (payload["move_x"], payload["move_y"]) == expected
    assert payload["move_duration"] == 1500


def test_heading_payload_rounds_scaled_magnitude() -> None:
    assert diag.stick_payload(45, 37, 1.234) == {
        "move_x": 26, "move_y": 26, "move_duration": 1234,
    }


@pytest.mark.parametrize(("fps", "latency", "expected_start"), [
    (10, 0, 0.3), (20, 0, 0.3), (10, 5, 0.5), (20, 10, 0.5),
])
def test_frame_timestamps_and_latency_select_hold_window(
    monkeypatch: pytest.MonkeyPatch, fps: int, latency: int, expected_start: float,
) -> None:
    capture = FakeCapture(fps=fps, latency=latency)
    output = FakeOutput()
    deps = deps_for(capture, output)
    args = diag.parse_args(["--hold-seconds", "1.5", "--rest-seconds", "0"])
    windows: list[tuple[float, float]] = []

    def measure(heading: int, payload: dict[str, int], first: tuple | None, last: tuple | None) -> diag.Measurement:
        assert first is not None and last is not None
        windows.append((first[0], last[0]))
        return result()

    monkeypatch.setattr(diag, "measure", measure)
    diag.run_capture(capture, output, (0, 0, 64, 64), args, deps)
    assert windows[0][0] == pytest.approx(expected_start)
    assert windows[0][1] == pytest.approx(1.5 - 1 / fps)


def test_correlation_negates_map_shift_and_uses_timestamp_speed() -> None:
    texture = np.random.default_rng(9).integers(0, 256, (128, 128), dtype=np.uint8)
    shifted = np.roll(texture, (6, -8), axis=(0, 1))
    payload = diag.stick_payload(0, 100, 1.5)
    measured = diag.measure(0, payload, (10.0, texture), (12.0, shifted))
    assert measured.dx == pytest.approx(8, abs=0.15)
    assert measured.dy == pytest.approx(-6, abs=0.15)
    assert measured.speed == pytest.approx(5, abs=0.1)
    assert measured.measured_heading == pytest.approx(323.13, abs=1)
    assert measured.angular_error == pytest.approx(-36.87, abs=1)
    assert measured.response is not None and measured.response >= diag.MIN_RESPONSE
    assert measured.reliable


@pytest.mark.parametrize("fps", [10, 20, 40])
def test_measured_speed_is_independent_of_fps(fps: int) -> None:
    capture, output = FakeCapture(fps=fps, latency=0), FakeOutput()
    measurements = diag.run_capture(
        capture, output, (0, 0, 64, 64), diag.parse_args(["--rest-seconds", "0"]),
        deps_for(capture, output),
    )
    assert measurements[0].speed == pytest.approx(10, abs=1.0)


def test_low_response_is_unreliable() -> None:
    before = np.random.default_rng(1).integers(0, 256, (128, 128), dtype=np.uint8)
    after = np.random.default_rng(2).integers(0, 256, (128, 128), dtype=np.uint8)
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5), (0, before), (1, after))
    assert measured.response is not None and measured.response < diag.MIN_RESPONSE
    assert not measured.reliable


def test_insufficient_samples_are_unreliable() -> None:
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5), None, None)
    assert not measured.reliable
    assert measured.speed is None


@pytest.mark.parametrize(("measured", "commanded", "expected"), [
    (5, 355, 10), (355, 5, -10), (180, 0, -180), (0, 180, -180),
])
def test_angular_error_wrap(measured: float, commanded: float, expected: float) -> None:
    assert diag.angular_error(measured, commanded) == expected


@pytest.mark.parametrize(("errors", "expected"), [
    ([30] * 8, "ROTATED by ~30.0 deg"),
    ([-30] * 8, "ROTATED by ~-30.0 deg"),
    ([0, 25, 0, 0, 0, 0, 0, 0], "MIXED"),
    ([20] * 8, "OK"),
    ([0] * 5, "TOO FEW RELIABLE HEADINGS"),
    ([], "TOO FEW RELIABLE HEADINGS"),
])
def test_verdict_logic(errors: list[float], expected: str) -> None:
    assert diag.summarize([result(error) for error in errors])["verdict"] == expected


def test_blocked_flag_excludes_heading_from_verdict() -> None:
    texture = np.random.default_rng(12).integers(0, 256, (128, 128), dtype=np.uint8)
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5), (0, texture), (1, texture.copy()))
    assert measured.blocked is True
    assert not measured.reliable
    summary = diag.summarize([result()] * 5 + [measured])
    assert summary["reliable_count"] == 5
    assert summary["verdict"] == "TOO FEW RELIABLE HEADINGS"


def test_neutral_sent_during_every_rest_and_finally() -> None:
    capture, output = FakeCapture(), FakeOutput()
    diag.run_capture(capture, output, (0, 0, 64, 64),
                     diag.parse_args(["--rest-seconds", "0.5"]), deps_for(capture, output))
    assert len(output.actions) == 17
    for index in range(8):
        assert output.actions[2 * index].payload["move_duration"] == 1500
        assert output.actions[2 * index + 1].payload == diag.neutral(output.actions[2 * index + 1]).payload
        if index < 7:
            assert output.actions[2 * index + 2].timestamp - output.actions[2 * index + 1].timestamp >= 0.5
    assert output.actions[-1].payload["move_x"] == output.actions[-1].payload["move_y"] == 0


@pytest.mark.parametrize("fail_at", [0, 3])
def test_neutral_on_interrupt_and_exit_130(tmp_path: Path, fail_at: int) -> None:
    capture = FakeCapture(fail_at=fail_at, failure=KeyboardInterrupt())
    output = FakeOutput()
    deps = deps_for(capture, output)
    code = diag.main(["--config-dir", str(config_dir(tmp_path)), "--start-delay", "0"], deps=deps)
    assert code == 130
    assert output.actions[-1].payload["move_x"] == output.actions[-1].payload["move_y"] == 0
    assert capture.closed and output.closed


def test_neutral_on_capture_error_and_exit_2(tmp_path: Path) -> None:
    capture = FakeCapture(fail_at=3, failure=RuntimeError("camera lost"))
    output = FakeOutput()
    deps = deps_for(capture, output)
    assert diag.main(["--config-dir", str(config_dir(tmp_path)), "--start-delay", "0"], deps=deps) == 2
    assert "camera lost" in deps.stderr.getvalue()
    assert output.actions[-1].payload["move_x"] == output.actions[-1].payload["move_y"] == 0


def test_neutral_on_processing_error() -> None:
    capture, output = FakeCapture(), FakeOutput()
    with pytest.raises(ValueError, match="ROI"):
        diag.run_capture(capture, output, (0, 0, 128, 128), diag.parse_args([]), deps_for(capture, output))
    assert output.actions[-1].payload["move_x"] == output.actions[-1].payload["move_y"] == 0


def test_neutral_on_countdown_interrupt(tmp_path: Path) -> None:
    capture, output = FakeCapture(), FakeOutput()
    deps = replace(deps_for(capture, output), sleep=lambda _: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert diag.main(["--config-dir", str(config_dir(tmp_path))], deps=deps) == 130
    assert output.actions[-1].payload["move_x"] == output.actions[-1].payload["move_y"] == 0


def test_dry_run_prints_payloads_without_capture_or_output(tmp_path: Path) -> None:
    def forbidden(path: Path) -> None:
        pytest.fail("dry-run must not construct hardware")

    stdout = io.StringIO()
    deps = diag.Dependencies(build_capture=forbidden, build_output=forbidden, stdout=stdout)
    assert diag.main(["--dry-run", "--config-dir", str(tmp_path), "--magnitude", "100"], deps=deps) == 0
    lines = stdout.getvalue().splitlines()
    assert len(lines) == 17
    assert "'move_x': 71, 'move_y': 71, 'move_duration': 1500" in lines[2]
    assert "'move_x': 0, 'move_y': 0" in lines[-1]


@pytest.mark.parametrize("args", [
    ["--magnitude", "0"], ["--magnitude", "101"], ["--magnitude", "1.5"],
    ["--hold-seconds", "0.3"], ["--hold-seconds", "-1"], ["--hold-seconds", "nan"],
    ["--hold-seconds", "1e308"],
    ["--rest-seconds", "-1"], ["--start-delay", "inf"],
])
def test_argument_validation(args: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        diag.parse_args(args)
    assert exc.value.code == 2


def test_full_synthetic_run_writes_json(tmp_path: Path) -> None:
    capture, output = FakeCapture(), FakeOutput()
    deps = deps_for(capture, output)
    path = tmp_path / "results" / "calibration.json"
    code = diag.main(["--config-dir", str(config_dir(tmp_path)), "--start-delay", "0",
                      "--output", str(path)], deps=deps)
    assert code == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["measurements"]) == 8
    assert data["latency_frames"] == capture.latency_frames
    assert data["measurements"][0]["dx"] > 0
    assert data["summary"]["verdict"] in deps.stdout.getvalue()
    assert capture.closed and output.closed
