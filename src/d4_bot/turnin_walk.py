from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import yaml

from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.state import GameState
from framework.interfaces import Action


@dataclass(frozen=True, slots=True)
class WalkSegment:
    heading_deg: float
    seconds: float


@dataclass(frozen=True, slots=True)
class WalkConfig:
    segments: tuple[WalkSegment, ...]
    extra_seconds: float
    settle_seconds: float
    stick_magnitude: int
    neutral_duration_ms: int
    burst_ms: int
    resend_seconds: float


@dataclass(frozen=True, slots=True)
class WalkState:
    segment_index: int = 0
    segment_start_timestamp: float | None = None
    arrival_start_timestamp: float | None = None
    arrival_start_frame_id: int | None = None
    last_command_frame_id: int | None = None
    last_issue_timestamp: float | None = None
    phase: Literal["settle", "walk", "extra", "arrived", "not_found"] = "settle"


def _number(config: dict[str, Any], key: str, *, minimum: float, inclusive: bool = True) -> float:
    value = config.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < minimum or (not inclusive and value == minimum)):
        raise ValueError(f"{key} must be a finite number in the allowed range")
    return float(value)


def load_walk_config(path: str | Path, buttons_path: str | Path) -> WalkConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("walk"), dict):
        raise ValueError("walk must be a mapping")
    walk = data["walk"]
    segments_data = walk.get("segments")
    if not isinstance(segments_data, list) or not segments_data:
        raise ValueError("segments must be a non-empty list")
    segments = []
    for segment in segments_data:
        if not isinstance(segment, dict):
            raise ValueError("segments must contain mappings")
        heading = _number(segment, "heading_deg", minimum=-180)
        if heading > 180:
            raise ValueError("heading_deg must be between -180 and 180")
        seconds = _number(segment, "seconds", minimum=0, inclusive=False)
        if round(seconds * 1000) < 1:
            raise ValueError("seconds must be at least one millisecond")
        segments.append(WalkSegment(heading, seconds))
    magnitude = walk.get("stick_magnitude")
    if isinstance(magnitude, bool) or not isinstance(magnitude, int) or not 1 <= magnitude <= 100:
        raise ValueError("stick_magnitude must be an integer between 1 and 100")
    command = walk.get("steering_command")
    buttons = load_buttons_config(buttons_path)
    if not isinstance(command, str) or command not in buttons or buttons[command].get("type") != "move_duration":
        raise ValueError("steering_command must name a move_duration command")
    payload = build_command_registry(buttons).get(command)()
    duration = payload["move_duration"]
    if isinstance(duration, bool) or not isinstance(duration, int) or duration <= 0:
        raise ValueError("steering command duration must be positive")
    burst_ms = walk.get("burst_ms")
    if isinstance(burst_ms, bool) or not isinstance(burst_ms, int) or not 1 <= burst_ms <= 2147483647:
        raise ValueError("burst_ms must be a positive integer in controller millisecond range")
    resend_seconds = _number(walk, "resend_seconds", minimum=0, inclusive=False)
    if resend_seconds >= burst_ms / 1000:
        raise ValueError("resend_seconds must be less than burst_ms / 1000")
    return WalkConfig(
        tuple(segments), _number(walk, "extra_seconds", minimum=0),
        _number(walk, "settle_seconds", minimum=0), magnitude, duration, burst_ms, resend_seconds,
    )


def _neutral(state: GameState, config: WalkConfig) -> Action:
    return Action(state.frame_id, state.timestamp, {
        "move_x": 0, "move_y": 0, "move_duration": config.neutral_duration_ms,
    })


def next_walk_action(
    state: GameState, walk_state: WalkState, config: WalkConfig, latency_frames: int,
) -> tuple[Action | None | Literal["arrived", "not_found"], WalkState]:
    if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
        raise ValueError("latency_frames must be a non-negative integer")
    if not math.isfinite(state.timestamp):
        raise ValueError("frame timestamp must be finite")
    if walk_state.phase in ("arrived", "not_found"):
        return walk_state.phase, walk_state
    if walk_state.arrival_start_timestamp is None:
        walk_state = replace(walk_state, arrival_start_timestamp=state.timestamp, arrival_start_frame_id=state.frame_id)
    assert walk_state.arrival_start_timestamp is not None and walk_state.arrival_start_frame_id is not None
    if state.timestamp < walk_state.arrival_start_timestamp:
        raise ValueError("frame timestamp precedes arrival")

    read = state.interact_label
    read_id = state.interact_label_frame_id
    earliest = walk_state.arrival_start_frame_id
    if walk_state.last_command_frame_id is not None:
        earliest = max(earliest, walk_state.last_command_frame_id + latency_frames)
    if (read is not None and read.present and read_id == read.frame_id and read_id is not None
            and earliest <= read_id <= state.frame_id):
        return _neutral(state, config), replace(walk_state, phase="arrived", last_command_frame_id=state.frame_id)

    if walk_state.phase == "settle":
        if state.timestamp - walk_state.arrival_start_timestamp < config.settle_seconds:
            return None, walk_state
        walk_state = replace(walk_state, phase="walk")
    if walk_state.phase == "walk":
        start = walk_state.segment_start_timestamp
        if start is not None:
            if state.timestamp < start:
                raise ValueError("frame timestamp precedes segment start")
            if state.timestamp - start >= config.segments[walk_state.segment_index].seconds - 1e-9:
                walk_state = replace(walk_state, segment_index=walk_state.segment_index + 1,
                                     segment_start_timestamp=None, last_issue_timestamp=None)
            else:
                assert walk_state.last_issue_timestamp is not None
                if state.timestamp < walk_state.last_issue_timestamp:
                    raise ValueError("frame timestamp precedes last burst")
                if state.timestamp - walk_state.last_issue_timestamp < config.resend_seconds - 1e-9:
                    return None, walk_state
        if walk_state.segment_index < len(config.segments):
            segment = config.segments[walk_state.segment_index]
            angle = math.radians(segment.heading_deg)
            payload = {
                "move_x": round(math.cos(angle) * config.stick_magnitude),
                "move_y": round(math.sin(angle) * config.stick_magnitude),
                "move_duration": config.burst_ms,
            }
            return Action(state.frame_id, state.timestamp, payload), replace(
                walk_state, segment_start_timestamp=(
                    state.timestamp if walk_state.segment_start_timestamp is None else walk_state.segment_start_timestamp
                ), last_command_frame_id=state.frame_id, last_issue_timestamp=state.timestamp,
            )
        return _neutral(state, config), replace(
            walk_state, phase="extra", segment_start_timestamp=state.timestamp, last_command_frame_id=state.frame_id,
        )
    assert walk_state.phase == "extra" and walk_state.segment_start_timestamp is not None
    if state.timestamp < walk_state.segment_start_timestamp:
        raise ValueError("frame timestamp precedes extra wait")
    if state.timestamp - walk_state.segment_start_timestamp >= config.extra_seconds:
        walk_state = replace(walk_state, phase="not_found")
        return "not_found", walk_state
    return None, walk_state
