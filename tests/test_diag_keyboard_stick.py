from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import diag_keyboard_stick as diag
from framework.interfaces import Action


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeReader:
    def __init__(self, clock: Clock, schedule: list[tuple[float, frozenset[str]]],
                 failure: BaseException | None = None) -> None:
        self.clock = clock
        self.schedule = schedule
        self.failure = failure

    def read(self) -> frozenset[str]:
        for until, keys in self.schedule:
            if self.clock.now < until - 1e-9:
                return keys
        if self.failure is not None:
            raise self.failure
        return frozenset({"esc"})


class FakeOutput:
    def __init__(self) -> None:
        self.actions: list[Action] = []
        self.closed = False

    def execute(self, action: Action) -> None:
        self.actions.append(action)

    def close(self) -> None:
        self.closed = True


def setup(schedule: list[tuple[float, frozenset[str]]], failure: BaseException | None = None):
    clock = Clock()
    reader = FakeReader(clock, schedule, failure)
    output = FakeOutput()
    stdout = io.StringIO()
    deps = diag.Dependencies(build_output=lambda path: output, build_key_reader=lambda: reader,
                             time=clock.time, sleep=clock.sleep, stdout=stdout)
    return clock, reader, output, stdout, deps


@pytest.mark.parametrize(("key", "x", "y"), [
    ("left", -100, 0), ("a", -100, 0), ("right", 100, 0), ("d", 100, 0),
    ("up", 0, -100), ("w", 0, -100), ("down", 0, 100), ("s", 0, 100),
])
def test_single_key_payloads(key: str, x: int, y: int) -> None:
    assert diag.key_state_payload(frozenset({key}), 100, 200) == {
        "move_x": x, "move_y": y, "move_duration": 200,
    }


@pytest.mark.parametrize("keys", [
    {"left", "right"}, {"a", "d"}, {"up", "down"}, {"w", "s"},
    {"left", "d", "up", "s"},
])
def test_opposite_keys_cancel(keys: set[str]) -> None:
    assert diag.key_state_payload(frozenset(keys), 100, 200) == {
        "move_x": 0, "move_y": 0, "move_duration": 200,
    }


@pytest.mark.parametrize(("keys", "x", "y"), [
    ({"right", "down"}, 71, 71), ({"d", "w"}, 71, -71),
    ({"a", "s"}, -71, 71), ({"left", "up"}, -71, -71),
])
def test_diagonal_normalization(keys: set[str], x: int, y: int) -> None:
    assert diag.key_state_payload(frozenset(keys), 100, 200) == {
        "move_x": x, "move_y": y, "move_duration": 200,
    }
    assert diag.key_state_payload(frozenset(keys), 37, 125)["move_x"] == (26 if x > 0 else -26)


def test_resend_cadence_and_single_release_neutral() -> None:
    clock, reader, output, stdout, deps = setup([
        (0.25, frozenset({"right"})), (0.50, frozenset()),
    ])
    args = diag.parse_args(["--start-delay", "0"])
    diag.run_keys(reader, output, args, deps)
    assert [action.timestamp for action in output.actions] == pytest.approx([0.0, 0.11, 0.21, 0.25])
    assert [action.payload["move_duration"] for action in output.actions] == [200, 200, 200, 400]
    assert output.actions[-1].payload == diag.neutral_payload()
    assert all(seconds == 0.01 for seconds in clock.sleeps)


def test_state_changes_are_sent_immediately() -> None:
    clock, reader, output, stdout, deps = setup([
        (0.02, frozenset({"right"})), (0.04, frozenset({"right", "up"})),
        (0.06, frozenset({"left", "right"})), (0.08, frozenset()),
    ])
    diag.run_keys(reader, output, diag.parse_args(["--resend-ms", "100"]), deps)
    assert [(a.payload["move_x"], a.payload["move_y"]) for a in output.actions] == [
        (100, 0), (71, -71), (0, 0), (0, 0),
    ]
    assert [a.payload["move_duration"] for a in output.actions] == [200, 200, 200, 400]
    assert [a.timestamp for a in output.actions] == pytest.approx([0, 0.02, 0.04, 0.06])


@pytest.mark.parametrize(("failure", "exit_code"), [
    (None, 0), (KeyboardInterrupt(), 130),
])
def test_neutral_on_esc_and_interrupt(failure: BaseException | None, exit_code: int) -> None:
    clock, reader, output, stdout, deps = setup([(0.03, frozenset({"up"}))], failure)
    assert diag.main(["--start-delay", "0"], deps=deps) == exit_code
    assert output.actions[-1].payload == diag.neutral_payload()
    assert output.closed
    assert "Esc to quit" in stdout.getvalue()


def test_neutral_on_key_reader_exception() -> None:
    clock, reader, output, stdout, deps = setup([(0.03, frozenset({"up"}))], RuntimeError("key failure"))
    with pytest.raises(RuntimeError, match="key failure"):
        diag.main(["--start-delay", "0"], deps=deps)
    assert output.actions[-1].payload == diag.neutral_payload()
    assert output.closed


def test_neutral_on_output_exception() -> None:
    clock, reader, output, stdout, deps = setup([(0.03, frozenset({"up"}))])
    actions = output.actions

    def execute(action: Action) -> None:
        actions.append(action)
        if action.payload["move_y"] != 0:
            raise RuntimeError("output failure")

    output.execute = execute
    with pytest.raises(RuntimeError, match="output failure"):
        diag.main(["--start-delay", "0"], deps=deps)
    assert actions[-1].payload == diag.neutral_payload()
    assert output.closed


def test_neutral_on_reader_startup_error() -> None:
    clock, reader, output, stdout, deps = setup([])

    def fail() -> FakeReader:
        raise RuntimeError("reader startup failure")

    deps = diag.Dependencies(build_output=deps.build_output, build_key_reader=fail, time=clock.time,
                             sleep=clock.sleep, stdout=stdout)
    with pytest.raises(RuntimeError, match="reader startup failure"):
        diag.main(["--start-delay", "0"], deps=deps)
    assert [action.payload for action in output.actions] == [diag.neutral_payload()]
    assert output.closed


def test_neutral_on_countdown_interrupt() -> None:
    clock, reader, output, stdout, deps = setup([])

    def interrupt(_: float) -> None:
        raise KeyboardInterrupt()

    deps = diag.Dependencies(build_output=deps.build_output, build_key_reader=deps.build_key_reader,
                             time=clock.time, sleep=interrupt, stdout=stdout)
    assert diag.main([], deps=deps) == 130
    assert [action.payload for action in output.actions] == [diag.neutral_payload()]
    assert output.closed


def test_dry_run_and_verbose_output() -> None:
    clock, reader, output, stdout, deps = setup([
        (0.02, frozenset({"w", "d"})), (0.04, frozenset()),
    ])

    def forbidden(path: Path) -> FakeOutput:
        pytest.fail("dry-run constructed hardware output")

    deps = diag.Dependencies(build_output=forbidden, build_key_reader=deps.build_key_reader,
                             time=clock.time, sleep=clock.sleep, stdout=stdout)
    assert diag.main(["--dry-run", "--verbose", "--start-delay", "0"], deps=deps) == 0
    text = stdout.getvalue()
    assert "keys=d,w" in text and "keys=-" in text
    assert "ACTION {'move_x': 71, 'move_y': -71, 'move_duration': 200}" in text
    assert text.count("DRY-RUN") == 3


def test_non_windows_key_reader_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diag.sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="requires Windows"):
        diag.KeyReader()


@pytest.mark.parametrize("argv", [
    ["--magnitude", "0"], ["--magnitude", "101"], ["--magnitude", "2.5"],
    ["--resend-ms", "0"], ["--resend-ms", "-1"], ["--resend-ms", "nan"],
    ["--pulse-ms", "0"], ["--pulse-ms", "2147483648"], ["--pulse-ms", "0.5"],
    ["--start-delay", "-1"], ["--start-delay", "nan"], ["--start-delay", "inf"],
])
def test_argument_validation(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        diag.parse_args(argv)
    assert exc.value.code == 2


def test_argument_defaults() -> None:
    args = diag.parse_args([])
    assert (args.magnitude, args.resend_ms, args.pulse_ms, args.start_delay) == (100, 100, 200, 3.0)


def test_countdown_uses_injected_clock_and_sleep() -> None:
    clock, reader, output, stdout, deps = setup([])
    assert diag.main(["--dry-run", "--start-delay", "2.5", "--season", "s09"], deps=deps) == 0
    assert clock.sleeps == [1, 1, 0.5]
    assert "season=s09" in stdout.getvalue()
    assert "Starting in 2.5s" in stdout.getvalue()
