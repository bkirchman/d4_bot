"""Shared supervised map-runner setup."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any


class _CappedRecorder:
    def __init__(self, recorder, max_frames: int, on_limit) -> None:
        self._recorder = recorder
        self._max_frames = max_frames
        self._on_limit = on_limit
        self._recorded = 0

    def record(self, frame, action) -> None:
        if self._recorded >= self._max_frames:
            return
        self._recorder.record(frame, action)
        self._recorded += 1
        if self._recorded == self._max_frames:
            self._on_limit()

    def close(self) -> None:
        self._recorder.close()


def hover_text_overrides(overrides: dict[str, Any], *, cadence: int | None = None) -> dict[str, Any]:
    result = copy.deepcopy(overrides)
    hover = result.setdefault("detectors", {}).setdefault("map_hover", {})
    if cadence is not None:
        hover["cadence"] = cadence
    hover["text"] = {"enabled": True, "cadence": 1}
    return result


def open_capture_and_record(stack, deps, config_dir: Path, record_dir: Path, log_name: str,
                            record: bool, recorder_class, check_deadline, *,
                            record_max_frames: int | None = None, on_record_limit=None):
    if record_max_frames is not None:
        if type(record_max_frames) is not int or record_max_frames < 1:
            raise ValueError("record_max_frames must be a positive integer")
        if not callable(on_record_limit):
            raise ValueError("on_record_limit must be callable when a recording cap is set")
    check_deadline()
    capture, _ = deps.build_capture(config_dir)
    stack.callback(capture.close)
    check_deadline()
    record_dir.mkdir(parents=True, exist_ok=True)
    log = stack.enter_context((record_dir / log_name).open("x", encoding="utf-8"))
    recorder = recorder_class(record_dir) if record else None
    if recorder is not None:
        if record_max_frames is not None:
            recorder = _CappedRecorder(recorder, record_max_frames, on_record_limit)
        stack.callback(recorder.close)
    return capture, log, recorder
