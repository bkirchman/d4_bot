from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from framework.contrib.text import ReadStatus, TextEngine, TextReader
from framework.interfaces import StampedFrame


@dataclass(frozen=True, slots=True)
class HelltidePanelResult:
    present: bool
    score: float
    cinders: int | None
    timer_seconds: int | None
    frame_id: int
    cinders_frame_id: int | None


class HelltidePanelReader:
    def __init__(self, config_dir: Path, season: str, engine: TextEngine, config: dict[str, Any],
                 rois: dict[str, tuple[int, int, int, int]]) -> None:
        from d4_bot.text import load_text_config

        self.cadence = config["cadence"]
        self.threshold = config["threshold"]
        self.max_gain = config["cinder_pair_max_gain"]
        self.cinder_reads_per_timer = config["cinder_reads_per_timer"]
        if type(self.cadence) is not int or self.cadence < 1:
            raise ValueError("helltide panel cadence must be positive")
        if (isinstance(self.threshold, bool) or not isinstance(self.threshold, (int, float))
                or not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1):
            raise ValueError("helltide panel threshold must be between zero and one")
        if type(self.max_gain) is not int or self.max_gain < 0:
            raise ValueError("cinder_pair_max_gain must be a non-negative integer")
        if type(self.cinder_reads_per_timer) is not int or self.cinder_reads_per_timer < 1:
            raise ValueError("cinder_reads_per_timer must be a positive integer")
        self.cinder_max = config["cinder_max"]
        self.resync_reads = config["cinder_resync_reads"]
        if type(self.cinder_max) is not int or self.cinder_max < 1:
            raise ValueError("cinder_max must be a positive integer")
        if type(self.resync_reads) is not int or self.resync_reads < 1:
            raise ValueError("cinder_resync_reads must be a positive integer")
        self._templates = []
        for key in ("flame", "heart"):
            path = config_dir.parent / config[f"{key}_template"]
            template = cv2.imread(str(path))
            if template is None:
                raise FileNotFoundError(f"helltide template not found: {path}")
            self._templates.append((template, rois[config[f"{key}_roi"]]))
        text = load_text_config(config_dir, season)
        regions = {name: text.regions[name] for name in ("helltide_cinders", "helltide_timer")}
        self.reader = TextReader(engine, regions, text.policy)
        self._interval = 1 / text.policy.max_reads_per_second
        self._next_read: float | None = None
        self._read_count = 0
        self._previous_raw: int | None = None
        self._jump_reads = 0
        self._cinders: int | None = None
        self._cinders_frame_id: int | None = None
        self._timer: int | None = None
        self._present = False
        self._score = 0.0
        self.last_inference_frame_id: int | None = None

    def update(self, frame: StampedFrame) -> HelltidePanelResult | None:
        if frame.frame_id % self.cadence == 0:
            scores = []
            for template, (x, y, w, h) in self._templates:
                crop = frame.frame[y:y + h, x:x + w]
                if crop.shape[0] < template.shape[0] or crop.shape[1] < template.shape[1]:
                    raise ValueError("helltide icon ROI does not fit the frame")
                scores.append(float(cv2.minMaxLoc(cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED))[1]))
            self._score = max(scores)
            self._present = self._score >= self.threshold
            if not self._present:
                self._previous_raw = None
                self._jump_reads = 0
            self.last_inference_frame_id = frame.frame_id
        if self.last_inference_frame_id is None:
            return None
        if self._present and (self._next_read is None or frame.timestamp >= self._next_read):
            self._next_read = frame.timestamp + self._interval
            name = ("helltide_timer" if self._read_count % (self.cinder_reads_per_timer + 1)
                    == self.cinder_reads_per_timer else "helltide_cinders")
            result = self.reader.read(frame, name)
            if result.status in (ReadStatus.READ, ReadStatus.CACHED):
                self._read_count += 1
                text = (result.text or "").strip()
                if name == "helltide_cinders":
                    self._cinder_read(text, frame.frame_id)
                else:
                    match = re.fullmatch(r"(\d+):([0-5]\d)", text)
                    if match:
                        self._timer = int(match.group(1)) * 60 + int(match.group(2))
        return HelltidePanelResult(self._present, self._score, self._cinders, self._timer,
                                   self.last_inference_frame_id, self._cinders_frame_id)

    def _cinder_read(self, text: str, frame_id: int) -> None:
        raw = (int(text.replace(",", ""))
               if re.fullmatch(r"\d+|\d{1,3}(,\d{3})+", text) else None)
        if raw is not None and raw > self.cinder_max:
            raw = None
        previous, self._previous_raw = self._previous_raw, raw
        if raw is None or previous is None or not 0 <= raw - previous <= self.max_gain:
            self._jump_reads = 0
            return
        if self._cinders is not None and raw - self._cinders > self.max_gain:
            self._jump_reads += 1
            if self._jump_reads < self.resync_reads:
                return
        self._jump_reads = 0
        self._cinders, self._cinders_frame_id = raw, frame_id
