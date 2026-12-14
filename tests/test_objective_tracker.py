from dataclasses import FrozenInstanceError
from pathlib import Path

import cv2
import numpy as np
import pytest

from framework.interfaces import StampedFrame
from d4_bot.objective_tracker import ObjectiveTrackerReader, ObjectiveTrackerResult
from d4_bot.state import GameState
from d4_bot.processors.whisper_completion import WhisperCompletion
from test_state_whisper import _updater, Screen


ROOT = Path(__file__).resolve().parents[1]


class Engine:
    def __init__(self, texts):
        self.texts = iter(texts)
        self.calls = []

    def read(self, image, allowlist):
        self.calls.append(image.shape)
        return next(self.texts), 1.0


def reader(engine):
    result = ObjectiveTrackerReader(ROOT / "configs", "s14", engine)
    clock = iter(float(i) for i in range(1000))
    result.reader._clock = lambda: next(clock)
    return result


def image(value=0):
    return np.full((1080, 1920, 3), value, dtype=np.uint8)


@pytest.mark.parametrize("text,counts", [
    ("Cull Demons\nSlay Demons: 48/150", (48, 150)),
    ("Cull Demons\nSlay Demons 48 / 150", (48, 150)),
    ("Cull Snakes\nS l a y Snakes: 40/40", (40, 40)),
    ("Slay Demons: 151/150", (151, 150)),
    ("Slay Demons: 0/0", None),
    ("Collect Cinders\n73 / 175", None),
    ("Slay the Realmbreaker", None),
    ("Slay A: 1/2\nSlay B: 2/3", None),
    ("", None),
])
def test_tracker_parser_with_fake_reader(text, counts):
    tracker = reader(Engine([text]))
    result = tracker.update(StampedFrame(10, 1, image()))
    assert tracker.last_inference_frame_id == 10
    if counts is None:
        assert result is None
    else:
        assert result == ObjectiveTrackerResult(*counts, text, 10, 1)
        with pytest.raises(FrozenInstanceError):
            result.done = 150


def test_tracker_timestamp_cadence_revalidates_cache_and_clears_unreadable():
    engine = Engine(["Slay Demons: 48/150", ""])
    tracker = reader(engine)
    first = tracker.update(StampedFrame(10, 1, image()))
    assert tracker.update(StampedFrame(11, 1.49, image(1))) is first
    assert tracker.last_inference_frame_id == 10
    cached = tracker.update(StampedFrame(40, 1.5, image()))
    assert cached is not None and cached.frame_id == 40 and cached.timestamp == 1.5
    assert len(engine.calls) == 1
    assert tracker.update(StampedFrame(70, 2, image(1))) is None
    assert tracker.last_inference_frame_id == 70
    assert engine.calls == [(250, 365)] * 2


def test_tracker_rate_limit_does_not_refresh_origin():
    tracker = reader(Engine(["Slay Demons: 48/150"]))
    tracker.reader._clock = lambda: 0
    first = tracker.update(StampedFrame(0, 0, image()))
    assert tracker.update(StampedFrame(30, .5, image(1))) is first
    assert tracker.last_inference_frame_id == 0


def test_tracker_state_origin_and_unreadable_read():
    tracker = reader(Engine(["Slay Demons: 48/150", ""]))
    updater = _updater({"screen_mode": Screen("IN_WORLD"), "objective_tracker": tracker})
    first = updater.update(StampedFrame(10, 1, image()))
    cached = updater.update(StampedFrame(11, 1.1, image()))
    assert first.objective_tracker == cached.objective_tracker
    assert first.objective_tracker_frame_id == cached.objective_tracker_frame_id == 10
    unreadable = updater.update(StampedFrame(40, 1.5, image(1)))
    assert unreadable.objective_tracker is None and unreadable.objective_tracker_frame_id == 40
    with pytest.raises(TypeError, match="objective_tracker"):
        _updater({"objective_tracker": lambda frame: "bad"}).update(StampedFrame(0, 0, None))


def test_tracker_read_does_not_confirm_twice_between_samples():
    tracker = reader(Engine(["Slay Demons: 150/150"]))
    updater = _updater({"screen_mode": Screen("IN_WORLD"), "objective_tracker": tracker})
    completion = WhisperCompletion(3)
    for i, timestamp in enumerate((0, .1, .2, .49)):
        assert not completion.update(updater.update(StampedFrame(i, timestamp, image())))
    assert completion.update(updater.update(StampedFrame(30, .5, image())))
    assert completion.reason == "tracker"


@pytest.mark.slow
@pytest.mark.parametrize("run,number,expected", [
    ("loop_11", 5100, (48, 150)), ("loop_11", 5300, (48, 150)), ("loop_11", 5433, (48, 150)),
    ("loop_09", 5000, (0, 150)), ("loop_09", 9000, (60, 150)),
    ("loop_10", 5000, (0, 40)), ("loop_10", 10000, (0, 40)),
    ("wl_w2_whisper_complete", 7100, None), ("wl_w2_whisper_complete", 7174, None),
    ("wl_w2_whisper_complete", 7300, None), ("wl_w2_whisper_complete", 7426, None),
])
def test_tracker_real_frame_replay(run, number, expected, real_engine):
    from d4_bot.detectors import build_detectors, load_rois

    path = ROOT / "frames" / run / "frames" / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame unavailable: {path}")
    frame_image = cv2.imread(str(path))
    assert frame_image is not None
    tracker = reader(real_engine)
    result = tracker.update(StampedFrame(number, number / 60, frame_image))
    assert (None if result is None else (result.done, result.total)) == expected
    if run == "loop_11":
        completion = WhisperCompletion(3)
        for i in range(3):
            state = GameState(number + i, number / 60 + i / 60, False, number,
                              whisper_silenced=True, whisper_silenced_frame_id=number + i,
                              objective_tracker=result, objective_tracker_frame_id=number)
            assert not completion.update(state)
    elif run == "wl_w2_whisper_complete" and number >= 7174:
        detectors = build_detectors(ROOT / "configs" / "detectors", load_rois(ROOT / "configs" / "rois.yaml"), {},
                                    include=["whisper_silenced"])
        completion = WhisperCompletion(3)
        for i in range(0, 9):
            f = StampedFrame(number + i, number / 60 + i / 60, frame_image)
            banner = detectors["whisper_silenced"].update(f)
            state = GameState(f.frame_id, f.timestamp, False, f.frame_id, whisper_silenced=banner,
                              whisper_silenced_frame_id=detectors["whisper_silenced"].last_inference_frame_id,
                              objective_tracker=result, objective_tracker_frame_id=number)
            completion.update(state)
        assert completion.reason == "banner"


@pytest.fixture(scope="module")
def real_engine():
    from framework.contrib.text import EasyOcrEngine

    engine = EasyOcrEngine(gpu=False)
    engine.warmup()
    return engine
