from __future__ import annotations

import io
import shutil
from pathlib import Path

import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_travel as runner
from framework.interfaces import CaptureSource, StampedFrame
from d4_bot.detectors.minimap_enemy_dots import BandSummary, ClusterBearing, MinimapEnemyDotsResult
from d4_bot.processors.travel import TravelCounters, TravelMode
from d4_bot.state import GameState


def test_refuses_non_empty_record_dir(tmp_path: Path) -> None:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    for name in ("hardware.yaml", "buttons.yaml", "rois.yaml", "health.yaml",
                 "enemy.yaml", "survival.yaml", "navigation.yaml", "combat.yaml", "travel.yaml"):
        shutil.copy2(REPO_ROOT / "configs" / name, config_dir / name)
    (config_dir / "loadouts").mkdir()
    shutil.copy2(
        REPO_ROOT / "configs" / "loadouts" / "paladin_melee.yaml",
        config_dir / "loadouts" / "paladin_melee.yaml",
    )
    (config_dir / "detectors").mkdir()
    record_dir = tmp_path / "record"
    record_dir.mkdir()
    (record_dir / "existing.txt").write_text("keep", encoding="utf-8")
    stdout = io.StringIO()
    deps = runner.Dependencies(stdout=stdout)
    code = runner.main([
        "--config-dir", str(config_dir), "--record",
        "--record-dir", str(record_dir), "--season", "s09",
    ], deps=deps)
    assert code == 1
    assert "REFUSING recording" in stdout.getvalue()


def test_parse_args_travel_controls() -> None:
    args = runner.parse_args(["--dry-run", "--skip-opener", "--verbose", "--start-delay", "0"])
    assert args.dry_run
    assert args.skip_opener
    assert args.verbose
    assert args.start_delay == 0


class FakeCapture(CaptureSource):
    def __init__(self, *, interrupt: bool = False) -> None:
        self.interrupt = interrupt
        self.closed = False
        self.flushed = False

    @property
    def fps(self) -> float:
        return 60.0

    @property
    def latency_frames(self) -> int:
        return 0

    def get_frame(self) -> StampedFrame:
        if self.interrupt:
            raise KeyboardInterrupt
        return StampedFrame(0, 100.0, None)

    def flush(self) -> None:
        self.flushed = True

    def close(self) -> None:
        self.closed = True


def _run_with_status(
    monkeypatch: pytest.MonkeyPatch, status: str, *, interrupt: bool = False,
    verbose: bool = False, dots: MinimapEnemyDotsResult | None = None,
) -> tuple[int, str]:
    capture = FakeCapture(interrupt=interrupt)
    stdout = io.StringIO()

    class ScriptedTravel:
        def __init__(self, *args: object) -> None:
            self.mode = TravelMode.STARTING
            self.status = "running"
            self.is_terminal = False
            self.last_switch_reason = None
            self.latest_state = GameState(0, 100.0, False, 0, minimap_enemy_dots=dots)
            self.counters = TravelCounters(
                episodes=1, engagements=2, combat_timeouts=3, potions_used=4,
                bursts_sent=5, sustains_sent=6, aims_sent=7, suspends=8, ticks=30 if verbose else 9,
                rotation_casts=11,
            )

        def process(self, frame: StampedFrame, services: object) -> None:
            self.status = status
            self.mode = TravelMode.TERMINAL
            self.is_terminal = True
            self.last_switch_reason = status
            return None

    monkeypatch.setattr(runner, "TravelProcessor", ScriptedTravel)
    detectors = {
        name: object()
        for name in ("target_bar_presence", "target_bar_fill", "minimap_enemy_dots", "health_globe", "screen_mode")
    }
    deps = runner.Dependencies(
        build_capture=lambda path: (capture, StampedFrame(-1, 100.0, None)),
        build_detectors=lambda path, rois, overrides: detectors,
        time=lambda: 100.0,
        stdout=stdout,
    )
    args = ["--dry-run", "--start-delay", "0", "--season", "s09"]
    if verbose:
        args.append("--verbose")
    code = runner.main(args, deps=deps)
    assert capture.flushed
    assert capture.closed
    return code, stdout.getvalue()


@pytest.mark.parametrize("with_dots", [False, True])
def test_verbose_state_logs_band_counts_and_nearest(monkeypatch: pytest.MonkeyPatch, with_dots: bool) -> None:
    cluster = ClusterBearing(3, 4, 5, 1)
    dots = MinimapEnemyDotsResult(
        1, 1, True, {}, nearest_cluster=cluster,
        by_band={"orange": BandSummary(0, 0, None), "red": BandSummary(1, 1, cluster)},
    ) if with_dots else None
    code, output = _run_with_status(monkeypatch, "arrived", verbose=True, dots=dots)
    assert code == 0
    line = next(line for line in output.splitlines() if "enemy_engaged=" in line)
    if with_dots:
        assert "nearest=3.0,4.0,5.0,1" in line
        assert "orange_n=0 orange_near=None red_n=1 red_near=5.0" in line
    else:
        assert "nearest=None" in line
        assert "orange_n=" not in line and "red_n=" not in line


def test_arrived_exit_code_and_terminal_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    code, output = _run_with_status(monkeypatch, "arrived")
    assert code == 0
    terminal = next(line for line in output.splitlines() if line.startswith("TERMINAL "))
    for field in (
        "status=arrived", "episodes=1", "engagements=2", "combat_timeouts=3",
        "potions_used=4", "bursts_sent=5", "sustains_sent=6", "rotation_casts=11", "aims_sent=7",
        "suspends=8", "ticks=9", "elapsed_s=0.000", "fps=None", "stalls=0",
    ):
        assert field in terminal


def test_keyboard_interrupt_during_loop_exits_130(monkeypatch: pytest.MonkeyPatch) -> None:
    code, output = _run_with_status(monkeypatch, "arrived", interrupt=True)
    assert code == 130
    assert "KeyboardInterrupt: travel interrupted" in output
    assert "self-releases" in output
    assert "TERMINAL status=interrupted" in output


@pytest.mark.parametrize(("status", "expected"), [
    ("arrived", 0),
    ("guide_lost", 2),
    ("stuck_unrecoverable", 2),
    ("travel_timeout", 2),
    ("combat_timeouts_exceeded", 2),
    ("character_dead", 3),
    ("left_world", 4),
    ("mounted_at_start", 5),
    ("interrupted", 130),
    ("unexpected_status", 1),
])
def test_terminal_status_exit_codes(monkeypatch: pytest.MonkeyPatch, status: str, expected: int) -> None:
    code, output = _run_with_status(monkeypatch, status)
    assert code == expected
    assert f"TERMINAL status={status}" in output
    if status == "unexpected_status":
        assert output.splitlines()[-1] == status
