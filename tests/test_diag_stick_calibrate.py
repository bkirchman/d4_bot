from __future__ import annotations

import io
import json
import sys
from dataclasses import replace
from pathlib import Path

import cv2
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


class RepeatingCapture(FakeCapture):
    def __init__(self) -> None:
        super().__init__(latency=2)
        self.pending: StampedFrame | None = None
        self.duplicates = 0

    def get_frame(self) -> StampedFrame:
        if self.pending is not None:
            frame = self.pending
            self.pending = None
            return frame
        frame = super().get_frame()
        self.pending = StampedFrame(frame.frame_id, frame.timestamp, np.full_like(frame.frame, 255))
        self.duplicates += 1
        return frame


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

    def measure(heading: int, payload: dict[str, int], samples: list[tuple]) -> diag.Measurement:
        assert len(samples) >= 2
        windows.append((samples[0][0], samples[-1][0]))
        return result()

    monkeypatch.setattr(diag, "measure", measure)
    diag.run_capture(capture, output, (0, 0, 64, 64), args, deps)
    assert windows[0][0] == pytest.approx(expected_start)
    assert windows[0][1] == pytest.approx(1.5 - 1 / fps)


@pytest.mark.parametrize("fps", [10, 20, 40, 60])
def test_step_samples_follow_timestamps_not_frame_count(monkeypatch: pytest.MonkeyPatch, fps: int) -> None:
    capture, output = FakeCapture(fps=fps, latency=0), FakeOutput()
    timestamps: list[list[float]] = []

    def measure(heading: int, payload: dict[str, int], samples: list[tuple]) -> diag.Measurement:
        timestamps.append([sample[0] for sample in samples])
        return result()

    monkeypatch.setattr(diag, "measure", measure)
    diag.run_capture(capture, output, (0, 0, 64, 64),
                     diag.parse_args(["--rest-seconds", "0"]), deps_for(capture, output))
    times = timestamps[0]
    assert times[0] == pytest.approx(0.3)
    assert times[-1] == pytest.approx(1.5 - 1 / fps)
    for index, timestamp in enumerate(times[:-1]):
        assert timestamp == pytest.approx(0.3 + index * 0.1)
    assert times[-1] - times[-2] <= 0.1 + 1e-9


def test_frame_reader_skips_non_increasing_frames_and_preserves_order() -> None:
    capture = FakeCapture()
    image = capture.texture
    frames = iter([
        StampedFrame(1, 1.0, image), StampedFrame(1, 1.0, image),
        StampedFrame(1, 2.0, image), StampedFrame(2, 1.0, image),
        StampedFrame(0, 0.5, image), StampedFrame(2, 2.0, image),
        StampedFrame(3, 3.0, image),
    ])
    capture.get_frame = lambda: next(frames)
    reader = diag.FrameReader(capture, clock=lambda: 0.0, timeout=2.0)
    assert [(reader.read().frame_id) for _ in range(3)] == [1, 2, 3]
    assert reader.skipped_duplicates == 4


def test_frame_reader_stall_uses_injected_clock_and_timeout() -> None:
    capture = FakeCapture()
    image = capture.texture
    now = [0.0]

    def get_frame() -> StampedFrame:
        now[0] += 0.25
        return StampedFrame(1, 1.0, image)

    capture.get_frame = get_frame
    reader = diag.FrameReader(capture, clock=lambda: now[0], timeout=0.75)
    reader.read()
    with pytest.raises(diag.CaptureFailure, match="timed out"):
        reader.read()
    assert now[0] == pytest.approx(1.0)
    assert reader.skipped_duplicates == 3


@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), float("-inf")])
def test_frame_reader_rejects_nonfinite_timestamp(timestamp: float) -> None:
    capture = FakeCapture()
    capture.get_frame = lambda: StampedFrame(0, timestamp, capture.texture)
    reader = diag.FrameReader(capture, clock=lambda: 0.0, timeout=2.0)
    with pytest.raises(diag.CaptureFailure, match="non-finite"):
        reader.read()


def test_late_new_frame_times_out() -> None:
    capture = FakeCapture()
    now = [0.0]

    def get_frame() -> StampedFrame:
        now[0] += 2.0
        return StampedFrame(1, 1.0, capture.texture)

    capture.get_frame = get_frame
    reader = diag.FrameReader(capture, clock=lambda: now[0], timeout=2.0)
    with pytest.raises(diag.CaptureFailure, match="timed out"):
        reader.read()


def test_duplicate_frames_never_enter_measurement_window(monkeypatch: pytest.MonkeyPatch) -> None:
    capture, output = RepeatingCapture(), FakeOutput()
    windows: list[list[tuple]] = []

    def measure(heading: int, payload: dict[str, int], samples: list[tuple]) -> diag.Measurement:
        windows.append(samples)
        return result()

    monkeypatch.setattr(diag, "measure", measure)
    diag.run_capture(capture, output, (0, 0, 64, 64),
                     diag.parse_args(["--rest-seconds", "0"]), deps_for(capture, output))
    assert len(windows) == 8
    for samples in windows:
        assert all(not np.all(crop == 255) for _, crop in samples)
        assert all(first[0] < second[0] for first, second in zip(samples, samples[1:]))
    baseline: list[list[tuple]] = []

    def baseline_measure(heading: int, payload: dict[str, int], samples: list[tuple]) -> diag.Measurement:
        baseline.append(samples)
        return result()

    monkeypatch.setattr(diag, "measure", baseline_measure)
    ordinary = FakeCapture(latency=2)
    diag.run_capture(ordinary, FakeOutput(), (0, 0, 64, 64),
                     diag.parse_args(["--rest-seconds", "0"]), deps_for(ordinary, FakeOutput()))
    for repeated, original in zip(windows, baseline):
        assert [timestamp for timestamp, _ in repeated] == [timestamp for timestamp, _ in original]
        assert all(np.array_equal(a[1], b[1]) for a, b in zip(repeated, original))


def test_correlation_negates_map_shift_and_uses_timestamp_speed() -> None:
    texture = np.random.default_rng(9).integers(0, 256, (128, 128), dtype=np.uint8)
    shifted = np.roll(texture, (6, -8), axis=(0, 1))
    payload = diag.stick_payload(0, 100, 1.5)
    measured = diag.measure(0, payload, [(10.0, texture), (12.0, shifted)])
    assert measured.dx == pytest.approx(8, abs=0.15)
    assert measured.dy == pytest.approx(-6, abs=0.15)
    assert measured.speed == pytest.approx(5, abs=0.1)
    assert measured.measured_heading == pytest.approx(323.13, abs=1)
    assert measured.angular_error == pytest.approx(-36.87, abs=1)
    assert measured.response is not None and measured.response >= diag.MIN_RESPONSE
    assert measured.reliable


def test_chained_steps_recover_large_total_displacement() -> None:
    texture = np.random.default_rng(99).integers(0, 256, (210, 290), dtype=np.uint8)
    samples = [(i / 10, np.roll(texture, -3 * i, axis=1)) for i in range(13)]
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5), samples)
    assert measured.dx == pytest.approx(36, abs=1.5)
    assert measured.dy == pytest.approx(0, abs=1.5)
    assert measured.speed == pytest.approx(30, abs=1.5)
    assert len(measured.step_responses) == 12
    assert measured.reliable


def test_static_border_and_center_do_not_dominate_chained_motion() -> None:
    texture = np.random.default_rng(84).integers(118, 138, (210, 290), dtype=np.uint8)
    samples = []
    for i in range(13):
        image = np.roll(texture, -3 * i, axis=1)
        image[:12, :] = image[-12:, :] = 255
        image[:, :12] = image[:, -12:] = 255
        cv2.circle(image, (145, 105), 14, 255, -1)
        samples.append((i / 10, image))
    before = cv2.resize(samples[0][1], None, fx=2, fy=2).astype(np.float32)
    after = cv2.resize(samples[-1][1], None, fx=2, fy=2).astype(np.float32)
    (old_dx, _), _ = cv2.phaseCorrelate(before, after)
    assert abs(old_dx / 2) < 1
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5), samples)
    assert measured.dx == pytest.approx(36, abs=1.5)
    assert measured.dy == pytest.approx(0, abs=1.5)
    assert measured.reliable


@pytest.mark.parametrize(("responses", "reliable"), [
    ([0.1, 0.7, 0.8], True),
    ([0.1, 0.4, 0.8], False),
    ([0.4, 0.6], True),
])
def test_median_step_response_gates_reliability(
    monkeypatch: pytest.MonkeyPatch, responses: list[float], reliable: bool,
) -> None:
    values = iter(responses)
    monkeypatch.setattr(diag.cv2, "phaseCorrelate", lambda *args: ((-6.0, 0.0), next(values)))
    texture = np.random.default_rng(13).integers(0, 256, (128, 128), dtype=np.uint8)
    samples = [(i / 10, texture) for i in range(len(responses) + 1)]
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5), samples)
    assert measured.step_responses == responses
    assert measured.response == pytest.approx(float(np.median(responses)))
    assert measured.reliable is reliable


def test_speed_uses_step_path_length_not_net_displacement(monkeypatch: pytest.MonkeyPatch) -> None:
    shifts = iter([((-6.0, 0.0), 0.9), ((6.0, 0.0), 0.9)])
    monkeypatch.setattr(diag.cv2, "phaseCorrelate", lambda *args: next(shifts))
    texture = np.random.default_rng(14).integers(0, 256, (128, 128), dtype=np.uint8)
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5),
                            [(0.0, texture), (0.1, texture), (0.2, texture)])
    assert measured.dx == pytest.approx(0)
    assert measured.speed == pytest.approx(30)


def test_invalid_step_timestamp_raises() -> None:
    texture = np.ones((128, 128), dtype=np.uint8)
    with pytest.raises(ValueError, match="strictly increasing"):
        diag.measure(0, diag.stick_payload(0, 100, 1.5), [(1.0, texture), (1.0, texture)])


def test_mask_is_applied_before_and_after_upscaling(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[np.ndarray] = []

    def correlate(before: np.ndarray, after: np.ndarray) -> tuple[tuple[float, float], float]:
        captured.extend([before.copy(), after.copy()])
        return (-6.0, 0.0), 0.9

    monkeypatch.setattr(diag.cv2, "phaseCorrelate", correlate)
    texture = np.random.default_rng(22).integers(50, 200, (128, 128), dtype=np.uint8)
    diag.measure(0, diag.stick_payload(0, 100, 1.5), [(0.0, texture), (0.1, texture)])
    for image in captured:
        assert np.all(image[:24, :] == 0)
        assert np.all(image[:, -24:] == 0)
        assert np.all(image[128, 100:157] == 0)
        assert np.any(image[70:100, 70:100] != 0)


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
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5), [(0, before), (1, after)])
    assert measured.response is not None and measured.response < diag.MIN_RESPONSE
    assert not measured.reliable


def test_insufficient_samples_are_unreliable() -> None:
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5), [])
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
    measured = diag.measure(0, diag.stick_payload(0, 100, 1.5), [(0, texture), (1, texture.copy())])
    assert measured.blocked is True
    assert not measured.reliable
    summary = diag.summarize([result()] * 5 + [measured])
    assert summary["reliable_count"] == 5
    assert summary["verdict"] == "TOO FEW RELIABLE HEADINGS"


def test_neutral_sent_during_every_rest_and_finally() -> None:
    capture, output = FakeCapture(), FakeOutput()
    diag.run_capture(capture, output, (0, 0, 64, 64),
                     diag.parse_args(["--rest-seconds", "0.5"]), deps_for(capture, output))
    rests = [index for index, action in enumerate(output.actions[:-1]) if action.payload["move_duration"] == 1]
    assert len(rests) == 8
    previous = 0
    for index, end in enumerate(rests):
        bursts = output.actions[previous:end]
        assert len(bursts) == 15
        assert all(action.payload["move_duration"] == 200 for action in bursts)
        assert all(action.payload == bursts[0].payload for action in bursts)
        assert [action.timestamp - bursts[0].timestamp for action in bursts] == pytest.approx(
            [i / 10 for i in range(15)]
        )
        assert output.actions[end].payload == diag.neutral(output.actions[end]).payload
        if index < 7:
            assert output.actions[end + 1].timestamp - output.actions[end].timestamp >= 0.5
        previous = end + 1
    assert output.actions[-1].payload["move_x"] == output.actions[-1].payload["move_y"] == 0


@pytest.mark.parametrize("fps", [30, 60])
def test_calibration_bursts_follow_frame_timestamps(fps: int) -> None:
    capture, output = FakeCapture(fps=fps), FakeOutput()
    diag.run_capture(capture, output, (0, 0, 64, 64),
                     diag.parse_args(["--burst-ms", "300", "--resend-seconds", "0.1",
                                      "--rest-seconds", "0.5"]), deps_for(capture, output))
    neutral_indices = [i for i, action in enumerate(output.actions[:-1]) if action.payload["move_duration"] == 1]
    assert len(neutral_indices) == 8
    start = 0
    for end in neutral_indices:
        bursts = output.actions[start:end]
        assert len(bursts) == 15
        assert all(action.payload["move_duration"] == 300 for action in bursts)
        assert [action.timestamp - bursts[0].timestamp for action in bursts] == pytest.approx(
            [i / 10 for i in range(15)]
        )
        assert output.actions[end].timestamp - bursts[0].timestamp == pytest.approx(1.5)
        start = end + 1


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


def test_stalled_capture_exits_2_and_reports_skips(tmp_path: Path) -> None:
    capture, output = FakeCapture(), FakeOutput()
    now = [0.0]

    def get_frame() -> StampedFrame:
        now[0] += 0.25
        return StampedFrame(0, 0.0, capture.texture)

    capture.get_frame = get_frame
    deps = replace(deps_for(capture, output), clock=lambda: now[0])
    assert diag.main(["--config-dir", str(config_dir(tmp_path)), "--start-delay", "0",
                      "--frame-timeout", "0.75"], deps=deps) == 2
    assert "timed out" in deps.stderr.getvalue()
    assert deps.stdout.getvalue().splitlines()[-1] == "skipped duplicate frames=3"
    assert output.actions[-1].payload["move_x"] == output.actions[-1].payload["move_y"] == 0
    assert capture.closed and output.closed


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
    assert len(lines) == 18
    assert "'move_x': 71, 'move_y': 71, 'move_duration': 200" in lines[2]
    assert "'move_x': 0, 'move_y': 0" in lines[-2]
    assert lines[-1] == "skipped duplicate frames=0"


@pytest.mark.parametrize("args", [
    ["--magnitude", "0"], ["--magnitude", "101"], ["--magnitude", "1.5"],
    ["--hold-seconds", "0.3"], ["--hold-seconds", "-1"], ["--hold-seconds", "nan"],
    ["--hold-seconds", "1e308"],
    ["--rest-seconds", "-1"], ["--start-delay", "inf"], ["--frame-timeout", "0"],
    ["--frame-timeout", "-1"], ["--frame-timeout", "nan"],
    ["--burst-ms", "0"], ["--burst-ms", "1.5"], ["--burst-ms", "2147483648"],
    ["--resend-seconds", "0"], ["--resend-seconds", "nan"], ["--resend-seconds", "0.2"],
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
    assert data["burst_ms"] == 200 and data["resend_seconds"] == 0.1
    assert data["measurements"][0]["dx"] > 0
    assert len(data["measurements"][0]["step_responses"]) > 1
    assert data["measurements"][0]["response"] == pytest.approx(
        float(np.median(data["measurements"][0]["step_responses"]))
    )
    assert data["summary"]["verdict"] in deps.stdout.getvalue()
    assert deps.stdout.getvalue().splitlines()[-1] == "skipped duplicate frames=0"
    assert capture.closed and output.closed


def test_full_synthetic_run_with_duplicate_frames(tmp_path: Path) -> None:
    capture, output = RepeatingCapture(), FakeOutput()
    deps = deps_for(capture, output)
    path = tmp_path / "duplicate-run.json"
    assert diag.main(["--config-dir", str(config_dir(tmp_path)), "--start-delay", "0",
                      "--output", str(path)], deps=deps) == 0
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["measurements"]) == 8
    assert data["measurements"][0]["dx"] > 0
    assert deps.stdout.getvalue().splitlines()[-1] == f"skipped duplicate frames={capture.duplicates - 1}"
    assert capture.closed and output.closed
