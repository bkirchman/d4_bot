"""Shared supervised map-runner setup."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any


def hover_text_overrides(overrides: dict[str, Any], *, cadence: int | None = None) -> dict[str, Any]:
    result = copy.deepcopy(overrides)
    hover = result.setdefault("detectors", {}).setdefault("map_hover", {})
    if cadence is not None:
        hover["cadence"] = cadence
    hover["text"] = {"enabled": True, "cadence": 1}
    return result


def open_capture_and_record(stack, deps, config_dir: Path, record_dir: Path, log_name: str,
                            record: bool, recorder_class, check_deadline):
    check_deadline()
    capture, _ = deps.build_capture(config_dir)
    stack.callback(capture.close)
    check_deadline()
    record_dir.mkdir(parents=True, exist_ok=True)
    log = stack.enter_context((record_dir / log_name).open("x", encoding="utf-8"))
    recorder = recorder_class(record_dir) if record else None
    if recorder is not None:
        stack.callback(recorder.close)
    return capture, log, recorder
