from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from framework.contrib.text import ReadStatus, TextEngine, TextReader
from framework.interfaces import StampedFrame


@dataclass(frozen=True, slots=True)
class ObjectiveTrackerResult:
    done: int
    total: int
    raw_text: str
    frame_id: int
    timestamp: float


class ObjectiveTrackerReader:
    """Sample the field tracker at the text-policy rate, preserving skipped-read origins."""

    def __init__(self, config_dir: Path, season: str, engine: TextEngine) -> None:
        from d4_bot.text import load_text_config

        config = load_text_config(config_dir, season)
        region = config.regions["objective_tracker"]
        self.reader = TextReader(engine, {region.name: region}, config.policy)
        self._interval = 1 / config.policy.max_reads_per_second
        self._next_read: float | None = None
        self._latest: ObjectiveTrackerResult | None = None
        self.last_inference_frame_id: int | None = None

    def update(self, frame: StampedFrame) -> ObjectiveTrackerResult | None:
        if self._next_read is not None and frame.timestamp < self._next_read:
            return self._latest
        self._next_read = frame.timestamp + self._interval
        result = self.reader.read(frame, "objective_tracker")
        if result.status not in (ReadStatus.READ, ReadStatus.CACHED):
            return self._latest
        self.last_inference_frame_id = frame.frame_id
        self._latest = None
        # A cache hit revalidates identical crop pixels on this new sampled frame.
        text = result.text or ""
        matches = re.findall(r"\bs\s*l\s*a\s*y\b[^\n]*?(\d+)\s*/\s*(\d+)", text, re.IGNORECASE)
        if len(matches) == 1:
            done, total = map(int, matches[0])
            if total > 0:
                self._latest = ObjectiveTrackerResult(done, total, text, frame.frame_id, frame.timestamp)
        return self._latest
