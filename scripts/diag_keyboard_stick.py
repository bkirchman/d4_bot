"""Drive the left stick with arrow keys or WASD."""

from __future__ import annotations

import argparse
import ctypes
import math
import sys
import time as timing
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol, Sequence, TextIO

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.interfaces import Action, OutputDevice
from d4_bot.capture import build_output, load_hardware_config


POLL_SECONDS = 0.01
NEUTRAL_DURATION_MS = 400
KEY_CODES = {
    "left": 0x25, "right": 0x27, "up": 0x26, "down": 0x28,
    "a": 0x41, "d": 0x44, "w": 0x57, "s": 0x53, "esc": 0x1B,
}


class KeySource(Protocol):
    def read(self) -> frozenset[str]: ...


class KeyReader:
    def __init__(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError("keyboard stick diagnostic requires Windows GetAsyncKeyState")
        self._get_key_state = ctypes.windll.user32.GetAsyncKeyState
        self._get_key_state.argtypes = [ctypes.c_int]
        self._get_key_state.restype = ctypes.c_short

    def read(self) -> frozenset[str]:
        return frozenset(name for name, code in KEY_CODES.items() if self._get_key_state(code) & 0x8000)


@dataclass(frozen=True)
class Dependencies:
    build_output: Callable[[Path], OutputDevice] = build_output
    build_key_reader: Callable[[], KeySource] = KeyReader
    time: Callable[[], float] = timing.monotonic
    sleep: Callable[[float], None] = timing.sleep
    stdout: TextIO = field(default_factory=lambda: sys.stdout)


class DryRunOutput(OutputDevice):
    def __init__(self, stdout: TextIO) -> None:
        self._stdout = stdout

    def execute(self, action: Action) -> None:
        print(f"DRY-RUN f={action.frame_id} {action.payload}", file=self._stdout)

    def close(self) -> None:
        pass


def _non_negative_seconds(value: str) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be finite seconds >= 0") from exc
    if not math.isfinite(result) or result < 0:
        raise argparse.ArgumentTypeError("must be finite seconds >= 0")
    return result


def _positive_ms(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer in milliseconds") from exc
    if not 1 <= result <= 2147483647:
        raise argparse.ArgumentTypeError("must be between 1 and 2147483647 milliseconds")
    return result


def _magnitude(value: str) -> int:
    result = _positive_ms(value)
    if result > 100:
        raise argparse.ArgumentTypeError("must be an integer from 1 to 100")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", default=None)
    parser.add_argument("--config-dir", default=str(REPO_ROOT / "configs"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--magnitude", type=_magnitude, default=100)
    parser.add_argument("--resend-ms", type=_positive_ms, default=100)
    parser.add_argument("--pulse-ms", type=_positive_ms, default=200)
    parser.add_argument("--start-delay", type=_non_negative_seconds, default=3.0)
    return parser.parse_args(argv)


def _countdown(seconds: float, deps: Dependencies) -> None:
    deadline = deps.time() + seconds
    while seconds > 0:
        print(f"Starting in {seconds:.1f}s...", file=deps.stdout, flush=True)
        deps.sleep(min(seconds, 1.0))
        seconds = deadline - deps.time()


def key_state_payload(keys: frozenset[str], magnitude: int, pulse_ms: int) -> dict[str, int]:
    x = int(bool(keys & {"right", "d"})) - int(bool(keys & {"left", "a"}))
    y = int(bool(keys & {"down", "s"})) - int(bool(keys & {"up", "w"}))
    if x == 0 and y == 0:
        return {"move_x": 0, "move_y": 0, "move_duration": pulse_ms}
    heading = math.atan2(y, x)
    return {
        "move_x": round(math.cos(heading) * magnitude),
        "move_y": round(math.sin(heading) * magnitude),
        "move_duration": pulse_ms,
    }


def run_keys(reader: KeySource, output: OutputDevice, args: argparse.Namespace, deps: Dependencies) -> None:
    previous_keys: frozenset[str] = frozenset()
    previous_vector: tuple[int, int] = (0, 0)
    active = False
    next_send = 0.0
    while True:
        keys = reader.read()
        now = deps.time()
        if args.verbose and keys != previous_keys:
            print(f"keys={','.join(sorted(keys)) or '-'}", file=deps.stdout)
        previous_keys = keys
        if "esc" in keys:
            return
        payload = key_state_payload(keys, args.magnitude, args.pulse_ms)
        vector = (payload["move_x"], payload["move_y"])
        directions_held = bool(keys & (KEY_CODES.keys() - {"esc"}))
        if directions_held:
            if not active or vector != previous_vector or now >= next_send:
                _send(output, payload, now, args.verbose, deps.stdout)
                next_send = now + args.resend_ms / 1000.0
            active = True
        elif active:
            _send(output, neutral_payload(), now, args.verbose, deps.stdout)
            active = False
        previous_vector = vector
        deps.sleep(POLL_SECONDS)


def neutral_payload() -> dict[str, int]:
    return {"move_x": 0, "move_y": 0, "move_duration": NEUTRAL_DURATION_MS}


def _send(output: OutputDevice, payload: dict[str, int], timestamp: float, verbose: bool, stdout: TextIO) -> None:
    action = Action(-1, timestamp, payload)
    if verbose:
        print(f"ACTION {payload}", file=stdout)
    output.execute(action)


def main(argv: Sequence[str] | None = None, *, deps: Dependencies | None = None) -> int:
    args = parse_args(argv)
    deps = deps if deps is not None else Dependencies()
    config_dir = Path(args.config_dir)
    hardware = load_hardware_config(config_dir)
    season = args.season or str(hardware["active_season"])
    try:
        with ExitStack() as cleanup:
            output = DryRunOutput(deps.stdout) if args.dry_run else deps.build_output(config_dir)
            cleanup.callback(output.close)
            try:
                reader = deps.build_key_reader()
                print(f"season={season}: Arrow keys / WASD to move; Esc to quit", file=deps.stdout)
                _countdown(args.start_delay, deps)
                run_keys(reader, output, args, deps)
            finally:
                _send(output, neutral_payload(), deps.time(), args.verbose, deps.stdout)
        return 0
    except KeyboardInterrupt:
        print("KeyboardInterrupt: keyboard stick interrupted", file=deps.stdout)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
