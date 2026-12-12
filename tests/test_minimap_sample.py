import io
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

import run_clear
import run_travel
from framework.interfaces import StampedFrame
from d4_bot.detectors.minimap_enemy_dots import ClusterBearing, DotBlob
from d4_bot.processors.travel import TravelCounters, TravelMode
from test_engagement_diag import DOTS, STATE, run_script
from test_run_travel import FakeCapture


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_recorded_sample_contains_lossless_crop_and_blob_event(monkeypatch, tmp_path, runner):
    folder = tmp_path / "record"
    dots = replace(DOTS, dots_in_radius=2, est_in_radius=3, bearing_radius_px=100,
                   nearest_cluster=ClusterBearing(20, -30, 36, 2),
                   dots=(DotBlob(20, -30, 7, 2, "red"), DotBlob(-10, 4, 9, 1, "orange")))
    s = replace(STATE, minimap_enemy_dots=dots)
    output, image = run_script(monkeypatch, runner, folder, [(s, 1)] * 16)
    crop = cv2.imread(str(folder / "minimap" / "frame_14.png"))
    assert crop is not None and crop.shape == (210, 290, 3)
    assert np.array_equal(crop, image[50:260, 1605:1895])
    filename = "travel_events.jsonl" if runner is run_travel else "clear_events.jsonl"
    events = [json.loads(line) for line in (folder / filename).read_text(encoding="utf-8").splitlines()]
    samples = [event for event in events if event["event"] == "minimap_sample"]
    assert samples == [{
        "event": "minimap_sample", "frame_id": 14, "timestamp": 100 + 14 / 60,
        "mode": "fight", "enemy_present": True, "enemy_nearby": False,
        "dots_in_radius": 2, "est_in_radius": 3, "nearest_cluster_distance": 36,
        "bearing_radius_px": 100,
        "icons_ignored": 0,
        "dots": [{"band": "red", "dx": 20, "dy": -30, "area": 7, "est_count": 2},
                 {"band": "orange", "dx": -10, "dy": 4, "area": 9, "est_count": 1}],
    }]
    assert "minimap_samples=1 minimap_sample_failures=0" in output


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_cadence_counts_only_engaged_ticks_and_respects_cap(monkeypatch, tmp_path, runner):
    original = runner.load_combat_config
    monkeypatch.setattr(runner, "load_combat_config",
                        lambda *args: replace(original(*args), minimap_sample_ticks=3, minimap_sample_cap=2))
    folder = tmp_path / "record"
    idle = replace(STATE, enemy_present=False, enemy_nearby=False)
    states = [(STATE, 1)] * 2 + [(idle, 1)] * 4 + [(STATE, 1)] * 8
    output, _ = run_script(monkeypatch, runner, folder, states)
    assert {path.name for path in (folder / "minimap").glob("*.png")} == {"frame_6.png", "frame_9.png"}
    filename = "travel_events.jsonl" if runner is run_travel else "clear_events.jsonl"
    events = [json.loads(line) for line in (folder / filename).read_text(encoding="utf-8").splitlines()]
    assert [event["frame_id"] for event in events if event["event"] == "minimap_sample"] == [6, 9]
    assert "minimap_samples=2 minimap_sample_failures=0" in output


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_not_engaged_writes_no_samples(monkeypatch, tmp_path, runner):
    folder = tmp_path / "record"
    idle = replace(STATE, enemy_present=False, enemy_nearby=False)
    output, _ = run_script(monkeypatch, runner, folder, [(idle, 1)] * 30)
    assert not (folder / "minimap").exists()
    filename = "travel_events.jsonl" if runner is run_travel else "clear_events.jsonl"
    events = [json.loads(line) for line in (folder / filename).read_text(encoding="utf-8").splitlines()]
    assert not any(event["event"] == "minimap_sample" for event in events)
    assert "minimap_samples=0 minimap_sample_failures=0" in output


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_no_record_produces_no_sample_files_or_events(monkeypatch, tmp_path, runner):
    folder = tmp_path / "record"
    output, _ = run_script(monkeypatch, runner, folder, [(STATE, 1)] * 30, record=False)
    if runner is run_clear:
        assert {path.name for path in folder.iterdir()} == {"clear.jsonl"}
    else:
        assert not folder.exists()
    assert "minimap_samples=0 minimap_sample_failures=0" in output


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_save_oserror_reported_and_run_continues(monkeypatch, tmp_path, runner):
    original = Path.write_bytes

    def write(path, data):
        if path.parent.name == "minimap":
            raise OSError("disk full")
        return original(path, data)

    monkeypatch.setattr(Path, "write_bytes", write)
    folder = tmp_path / "record"
    output, _ = run_script(monkeypatch, runner, folder, [(STATE, 1)] * 16)
    assert "MINIMAP f=14 sample failed: disk full" in output
    assert "minimap_samples=0 minimap_sample_failures=1" in output
    filename = "travel_events.jsonl" if runner is run_travel else "clear_events.jsonl"
    events = [json.loads(line) for line in (folder / filename).read_text(encoding="utf-8").splitlines()]
    assert events[-1]["event"] == "terminal"


def test_missing_dot_result_is_explicit_in_event(tmp_path):
    events = io.StringIO()
    sampler = run_travel.MinimapSampler(tmp_path, (0, 0, 2, 2), events, io.StringIO(), 1, 1)
    s = replace(STATE, minimap_enemy_dots=None)
    sampler.observe(StampedFrame(3, 5, np.zeros((2, 2, 3), dtype=np.uint8)), s, "fight")
    event = json.loads(events.getvalue())
    assert event["dots"] == []
    assert event["dots_in_radius"] is None and event["est_in_radius"] is None
    assert event["nearest_cluster_distance"] is None and event["bearing_radius_px"] is None


@pytest.mark.parametrize("ignored", [3, None])
def test_sample_event_reports_icons_ignored(tmp_path, ignored):
    events = io.StringIO()
    sampler = run_travel.MinimapSampler(tmp_path, (0, 0, 2, 2), events, io.StringIO(), 1, 1)
    dots = replace(DOTS, icons_ignored=ignored) if ignored is not None else None
    s = replace(STATE, minimap_enemy_dots=dots)
    sampler.observe(StampedFrame(3, 5, np.zeros((2, 2, 3), dtype=np.uint8)), s, "fight")
    assert json.loads(events.getvalue())["icons_ignored"] == ignored


def test_event_write_failure_is_counted_and_cap_includes_failed_attempt(tmp_path):
    class BrokenEvents(io.StringIO):
        def write(self, text):
            raise OSError("events unavailable")

    output = io.StringIO()
    sampler = run_travel.MinimapSampler(tmp_path, (0, 0, 2, 2), BrokenEvents(), output, 1, 1)
    for i in range(2):
        sampler.observe(StampedFrame(i, i, np.zeros((2, 2, 3), dtype=np.uint8)), STATE, "fight")
    assert sampler.failures == 1 and sampler.samples == 0
    assert "events unavailable" in output.getvalue()
    assert len(list((tmp_path / "minimap").glob("*.png"))) == 1


@pytest.mark.parametrize("runner", [run_travel, run_clear], ids=["travel", "clear"])
def test_static_stall_summary_and_event(monkeypatch, tmp_path, runner):
    class Capture(FakeCapture):
        def __init__(self):
            super().__init__()
            self.i = 0

        def get_frame(self):
            frame = StampedFrame(self.i, 100 + self.i, np.zeros((1080, 1920, 3), dtype=np.uint8))
            self.i += 1
            return frame

    class FakeTravel:
        def __init__(self, updater, non_fight, combat, *args):
            self.combat = combat
            self.mode = TravelMode.STARTING
            self.status = "running"
            self.is_terminal = False
            self.last_switch_reason = None
            cluster = ClusterBearing(20, 0, 20, 1)
            self.latest_state = replace(STATE, minimap_enemy_dots=replace(DOTS, nearest_cluster=cluster))
            self.counters = TravelCounters(1, 0, 0, 0, 0, 0, 0, 0, 3, stalls=1)

        def process(self, frame, services):
            if frame.frame_id == 0:
                self.mode = TravelMode.FIGHT
                self.last_switch_reason = "enemy_engaged"
            elif frame.frame_id == 1:
                self.combat._record_stall(frame, self.latest_state, "static_dots")
                self.mode = TravelMode.NAVIGATE
                self.last_switch_reason = "episode_stalled"
            else:
                self.mode = TravelMode.TERMINAL
                self.status = "whisper_complete" if runner is run_clear else "arrived"
                self.is_terminal = True
                self.last_switch_reason = self.status
            return None

    class FakeClear:
        def __init__(self, updater, travel, config, **kwargs):
            self.travel = travel
            self.is_terminal = False
            self.status = "running"
            self.counters = type("Counts", (), {"ticks": 3, "red_seen_ticks": 0})()
            self.latest_state = travel.latest_state

        def process(self, frame, services):
            action = self.travel.process(frame, services)
            self.status = self.travel.status
            self.is_terminal = self.travel.is_terminal
            return action

    monkeypatch.setattr(runner, "TravelProcessor", FakeTravel)
    if runner is run_clear:
        monkeypatch.setattr(runner, "ClearProcessor", FakeClear)
    detectors = {name: object() for name in ("target_bar_presence", "target_bar_fill", "minimap_enemy_dots",
                                              "health_globe", "screen_mode", "whisper_silenced", "interact_prompt")}
    output = io.StringIO()
    deps = runner.Dependencies(build_capture=lambda path: (Capture(), StampedFrame(-1, 100, None)),
                               build_detectors=lambda *args, **kwargs: detectors, time=lambda: 100, stdout=output)
    assert runner.main(["--dry-run", "--skip-opener", "--start-delay", "0", "--season", "s09",
                        "--record", "--record-dir", str(tmp_path)], deps=deps) == 0
    filename = "travel_events.jsonl" if runner is run_travel else "clear_events.jsonl"
    events = [json.loads(line) for line in (tmp_path / filename).read_text(encoding="utf-8").splitlines()]
    event = next(event for event in events if event["event"] == "stall")
    assert event["kind"] == "static_dots" and event["bearing"] == [20, 0]
    assert "bar_stalls=0 far_dot_stalls=0 static_stalls=1" in output.getvalue()
