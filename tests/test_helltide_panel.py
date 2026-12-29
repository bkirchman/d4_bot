from pathlib import Path

import cv2
import pytest
import yaml

from framework.interfaces import StampedFrame
from d4_bot.detectors import build_detectors, load_rois
from d4_bot.helltide_panel import HelltidePanelReader
from test_objective_tracker import real_engine


ROOT = Path(__file__).resolve().parents[1]


class Engine:
    def __init__(self, values):
        self.values = iter(values)
        self.calls = []

    def read(self, image, allowlist):
        self.calls.append((image.copy(), allowlist))
        return next(self.values), 1.0


def make_reader(engine):
    config_dir = ROOT / "configs"
    config = yaml.safe_load((config_dir / "detectors" / "helltide_panel.yaml").read_text())
    config["cadence"] = 1
    reader = HelltidePanelReader(config_dir, "s14", engine, config, load_rois(config_dir / "rois.yaml"))
    clock = iter(float(i) for i in range(1000))
    reader.reader._clock = lambda: next(clock)
    return reader


def sample():
    path = ROOT / "frames" / "wl_w2_whisper_complete" / "frames" / "frame_00002500.jpg"
    if not path.exists():
        pytest.skip("recorded frame unavailable")
    return cv2.imread(str(path))


def test_pair_rule_handles_drop_and_unreadable():
    engine = Engine(["1,000", "1,004", "500", "502", "", "509", "510"])
    reader = make_reader(engine)
    image = sample()
    results = []
    for i in range(7):
        frame = image.copy()
        frame[136, 1418] = i
        if i >= 4:
            reader._read_count = 0
        results.append(reader.update(StampedFrame(i, float(i), frame)))
    assert [r.cinders for r in results] == [None, 1004, 1004, 502, 502, 502, 510]
    assert [r.cinders_frame_id for r in results] == [None, 1, 1, 3, 3, 3, 6]
    assert all(allowlist == "0123456789," for _, allowlist in engine.calls)
    assert engine.calls[0][0].shape == (96, 234)


def committed(values):
    reader = make_reader(Engine(values))
    image = sample()
    results = []
    for i in range(len(values)):
        frame = image.copy()
        frame[136, 1418] = i  # defeats the TextReader crop cache
        reader._read_count = 0  # always read the cinder region
        results.append(reader.update(StampedFrame(i, float(i), frame)).cinders)
    return results


def test_reads_over_the_cap_keep_the_count():
    assert committed(["2,519", "2,519", "421519", "421519", "421,519", "421,519"]) == [None] + [2519] * 5


def test_badly_grouped_read_is_rejected_and_breaks_the_pair():
    assert committed(["2,519", "2,519", "25,20", "25,20", "2,520", "2,521"]) == [None] + [2519] * 4 + [2521]


def test_drop_commits_under_the_pair_rule():
    assert committed(["2,519", "2,519", "19", "19"]) == [None, 2519, 2519, 19]


def test_false_low_read_recovers_through_the_resync():
    values = ["2,519", "2,519", "19", "19"] + ["2,520"] * 7
    assert committed(values) == [None, 2519, 2519] + [19] * 7 + [2520]


def test_rejected_read_restarts_the_resync():
    values = ["19", "19"] + ["2,520"] * 6 + ["9,999"] + ["2,520"] * 7
    assert committed(values) == [None] + [19] * 14 + [2520]


def test_normal_gain_commits_at_once():
    assert committed(["100", "104", "130", "180"]) == [None, 104, 130, 180]


@pytest.mark.slow
def test_real_blue_label_replay_stays_under_the_cap(real_engine):
    paths = [ROOT / "frames" / "helltide_run_01" / "frames" / f"frame_{number:08}.jpg"
             for number in (11800, 11900, 12000, 12100, 12600)]
    if not all(path.exists() for path in paths):
        pytest.skip("recorded frame unavailable")
    reader = make_reader(real_engine)
    values = []
    for i, image in enumerate(cv2.imread(str(path)) for path in paths for _ in range(2)):
        values.append(reader.update(StampedFrame(i, float(i), image)).cinders)
    # OCR misreads all five frames (42,519 / 421519 / 42,520 / 42,5227), so usually nothing commits.
    assert all(value is None or value <= 5000 for value in values), values


def test_detector_is_opt_in():
    config_dir = ROOT / "configs"
    rois = load_rois(config_dir / "rois.yaml")
    detectors = build_detectors(config_dir / "detectors", rois, {}, include=("screen_mode",))
    assert "helltide_panel" not in detectors
    with pytest.raises(ValueError, match="text engine"):
        build_detectors(config_dir / "detectors", rois, {}, include=("helltide_panel",))


@pytest.mark.slow
@pytest.mark.parametrize("run,number,expected", [
    ("wl_w2_whisper_complete", 1500, 23), ("wl_w2_whisper_complete", 3500, 48),
    ("wl_w2_whisper_complete", 7500, 86), ("loop_11", 3800, 2346),
    ("loop_11", 5400, 2364), ("loop_12", 5200, 2388),
    ("loop_12", 6700, 2405), ("loop_09", 12000, 2311),
])
def test_real_cinder_replay(run, number, expected, real_engine):
    path = ROOT / "frames" / run / "frames" / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip("recorded frame unavailable")
    image = cv2.imread(str(path))
    reader = make_reader(real_engine)
    reader.update(StampedFrame(0, 0, image))
    result = reader.update(StampedFrame(1, 1, image))
    assert result.cinders == expected
    assert result.cinders not in (379, 381, 382)
