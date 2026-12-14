import io
import json

import pytest

from d4_bot.objective_tracker import ObjectiveTrackerResult
from d4_bot.processors.whisper_completion import WhisperCompletion
from d4_bot.state import GameState


def state(i, counts=None, *, banner=True, timestamp=None, tracker_time=None, tracker_id=None):
    timestamp = i / 2 if timestamp is None else timestamp
    tracker_id = i if tracker_id is None else tracker_id
    result = (None if counts is None else ObjectiveTrackerResult(*counts, "Slay Demons", tracker_id,
              timestamp if tracker_time is None else tracker_time))
    return GameState(i, timestamp, False, i, whisper_silenced=banner, whisper_silenced_frame_id=i,
                     objective_tracker=result, objective_tracker_frame_id=tracker_id)


@pytest.mark.parametrize("counts,expected", [((48, 150), None), (None, "banner"), ((150, 150), "banner_tracker")])
def test_banner_veto_and_fallback(counts, expected):
    stream = io.StringIO()
    completion = WhisperCompletion(3, log_stream=stream)
    for i in range(3):
        done = completion.update(state(i, counts, tracker_id=0, tracker_time=0))
    assert done is (expected is not None)
    assert completion.reason == expected
    logs = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert len(logs) == (3 if counts == (48, 150) else 0)
    if logs:
        assert all(log["event"] == "silenced_ignored" and (log["done"], log["total"]) == (48, 150) for log in logs)


def test_completed_tracker_twice_without_banner_and_duplicate_not_counted():
    completion = WhisperCompletion(3)
    assert not completion.update(state(0, (150, 150), banner=False))
    assert not completion.update(state(1, (150, 150), banner=False, tracker_id=0))
    assert completion.update(state(2, (150, 150), banner=False))
    assert completion.reason == "tracker"


def test_tracker_unreadable_or_incomplete_resets_consecutive_reads():
    completion = WhisperCompletion(3)
    for i, counts in enumerate(((150, 150), None, (150, 150), (149, 150), (150, 150))):
        assert not completion.update(state(i, counts, banner=False))
    assert completion.update(state(5, (150, 150), banner=False))


def test_stale_incomplete_tracker_does_not_veto_banner():
    completion = WhisperCompletion(3, objective_fresh_seconds=5)
    for i in range(3):
        assert not completion.update(state(i, (48, 150), timestamp=5, tracker_time=0))
    for i in range(3, 6):
        done = completion.update(state(i, (48, 150), timestamp=5.01, tracker_time=0))
    assert done and completion.reason == "banner"


def test_new_incomplete_tracker_revokes_accumulated_banner_reads():
    completion = WhisperCompletion(3)
    assert not completion.update(state(0))
    assert not completion.update(state(1))
    assert not completion.update(state(2, (48, 150)))
    assert completion.reads == 0


def test_stale_completed_tracker_does_not_complete_and_reset_discards_cycle():
    completion = WhisperCompletion(3)
    assert not completion.update(state(0, (150, 150), banner=False))
    assert not completion.update(state(1, (150, 150), banner=False, timestamp=6, tracker_time=0))
    assert not completion.update(state(2, (150, 150), banner=False, timestamp=7))
    completion.reset()
    assert not completion.update(state(3, (150, 150), banner=False, timestamp=8))


@pytest.mark.parametrize("value", [0, -1, True, None, "5", float("inf"), float("nan")])
def test_invalid_objective_fresh_seconds(value):
    with pytest.raises(ValueError, match="objective_fresh_seconds"):
        WhisperCompletion(3, value)


def test_latest_tracker_survives_unreadable_reads_and_resets_with_cycle():
    completion = WhisperCompletion(3)
    sample = state(0, (10, 50), banner=False)
    completion.update(sample)
    completion.update(state(1, banner=False))
    assert completion.latest_tracker is sample.objective_tracker
    complete = state(2, (50, 50), banner=False)
    completion.update(complete)
    assert completion.latest_tracker is complete.objective_tracker
    completion.reset()
    assert completion.latest_tracker is None
