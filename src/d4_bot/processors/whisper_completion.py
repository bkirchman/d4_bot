import json
import math
from typing import TextIO

from d4_bot.objective_tracker import ObjectiveTrackerResult
from d4_bot.state import GameState


class WhisperCompletion:
    def __init__(self, confirm_reads: int, objective_fresh_seconds: float = 5.0,
                 log_stream: TextIO | None = None) -> None:
        if type(confirm_reads) is not int or confirm_reads < 1:
            raise ValueError("confirm_reads must be a positive integer")
        self.confirm_reads = confirm_reads
        if (isinstance(objective_fresh_seconds, bool) or not isinstance(objective_fresh_seconds, (int, float))
                or not math.isfinite(objective_fresh_seconds) or objective_fresh_seconds <= 0):
            raise ValueError("objective_fresh_seconds must be finite and positive")
        self.objective_fresh_seconds = objective_fresh_seconds
        self.log_stream = log_stream
        self.reset()

    def reset(self) -> None:
        self.reads = 0
        self.last_frame_id: int | None = None
        self._tracker_reads = 0
        self._tracker_frame_id: int | None = None
        self._tracker_total: int | None = None
        self._latest_tracker: ObjectiveTrackerResult | None = None
        self.reason: str | None = None

    @property
    def latest_tracker(self) -> ObjectiveTrackerResult | None:
        return self._latest_tracker

    def update(self, state: GameState) -> bool:
        tracker = getattr(state, "objective_tracker", None)
        if tracker is not None and (
                self._latest_tracker is None or tracker.frame_id > self._latest_tracker.frame_id):
            self._latest_tracker = tracker
        recent = tracker is not None and 0 <= state.timestamp - tracker.timestamp <= self.objective_fresh_seconds
        incomplete = recent and tracker.done < tracker.total
        tracker_id = getattr(state, "objective_tracker_frame_id", None)
        if not recent:
            self._tracker_reads = 0
        if tracker_id is not None and (self._tracker_frame_id is None or tracker_id > self._tracker_frame_id):
            self._tracker_frame_id = tracker_id
            if recent and not incomplete:
                self._tracker_reads = self._tracker_reads + 1 if tracker.total == self._tracker_total else 1
                self._tracker_total = tracker.total
            else:
                self._tracker_reads = 0
                self._tracker_total = None
        if incomplete:
            self.reads = 0
        frame_id = getattr(state, "whisper_silenced_frame_id", None)
        banner = getattr(state, "whisper_silenced", None)
        if banner is not None and frame_id is not None and (
            self.last_frame_id is None or frame_id > self.last_frame_id
        ):
            self.last_frame_id = frame_id
            if banner and incomplete and self.log_stream is not None:
                self.log_stream.write(json.dumps({"event": "silenced_ignored", "frame_id": state.frame_id,
                                                 "done": tracker.done, "total": tracker.total,
                                                 "tracker_frame_id": tracker.frame_id}) + "\n")
                self.log_stream.flush()
            self.reads = self.reads + 1 if banner and not incomplete else 0
        banner_complete = self.reads >= self.confirm_reads
        tracker_complete = recent and self._tracker_reads >= 2
        self.reason = ("banner_tracker" if ((banner_complete and recent and not incomplete)
                                           or (tracker_complete and banner)) else
                       "banner" if banner_complete else "tracker" if tracker_complete else None)
        return self.reason is not None
