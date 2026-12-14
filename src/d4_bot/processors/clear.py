from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Mapping, TextIO

from framework.interfaces import Action, FrameProcessor, StampedFrame

from d4_bot.clear_config import ClearConfig
from d4_bot.processors.travel import TravelCounters, TravelMode, TravelProcessor
from d4_bot.processors.whisper_completion import WhisperCompletion
from d4_bot.state import GameState, GameStateUpdater


@dataclass(frozen=True, slots=True)
class ClearCounters:
    ticks: int
    red_seen_ticks: int
    silenced_reads: int


class ClearProcessor(FrameProcessor):
    def __init__(self, updater: GameStateUpdater | None, travel: TravelProcessor, config: ClearConfig,
                 *, log_stream: TextIO | None = None, seed_bearing: tuple[float, float] | None = None,
                 latency_frames: int = 0, loop_margin_frames: int = 0) -> None:
        for name, value in (("latency_frames", latency_frames), ("loop_margin_frames", loop_margin_frames)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not config.seed_walk_enabled:
            seed_bearing = None
        if seed_bearing is not None:
            if not callable(getattr(travel.non_fight, "set_seed", None)):
                raise ValueError("seed bearing requires a non-fight mode with set_seed()")
            if len(seed_bearing) != 2 or not all(
                    not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in seed_bearing
            ) or seed_bearing == (0, 0):
                raise ValueError("seed bearing must be a finite non-zero (dx, dy)")
            seed_bearing = (float(seed_bearing[0]), float(seed_bearing[1]))
        self._updater = updater
        self._travel = travel
        self._config = config
        self._log_stream = log_stream
        self._terminal_status: str | None = None
        self._latest_state: GameState | None = None
        self._ticks = 0
        self._red_seen_ticks = 0
        self._silenced_reads = 0
        self._completion = WhisperCompletion(config.silenced_confirm_reads, config.objective_fresh_seconds, log_stream)
        self._last_red_seen_timestamp: float | None = None
        self._navigate_entered_timestamp: float | None = None
        self._seed_bearing = seed_bearing
        self._seed_fresh_frames = latency_frames + loop_margin_frames
        self._seed_started: float | None = None
        self._seed_ended: float | None = None
        self._last_input_frame_id: int | None = None

    @property
    def status(self) -> str:
        return self._terminal_status or "running"

    @property
    def is_terminal(self) -> bool:
        return self._terminal_status is not None

    @property
    def terminal_status(self) -> str | None:
        return self._terminal_status

    @property
    def latest_state(self) -> GameState | None:
        return self._latest_state

    @property
    def completion_reason(self) -> str | None:
        return self._completion.reason

    @property
    def counters(self) -> ClearCounters:
        return ClearCounters(self._ticks, self._red_seen_ticks, self._silenced_reads)

    @property
    def travel_counters(self) -> TravelCounters:
        return self._travel.counters

    def process(self, frame: StampedFrame, services: Mapping[str, Any]) -> Action | None:
        if self.is_terminal:
            return None
        if self._updater is None:
            raise RuntimeError("process() requires an updater; use step() when the caller owns the GameStateUpdater")
        return self.step(frame, self._updater.update(frame), services)

    @property
    def seed_walk_active(self) -> bool:
        return self._seed_started is not None and self._seed_ended is None

    def _seed_walk(self, frame: StampedFrame, state: GameState, red: bool) -> None:
        if self._seed_bearing is None or self._seed_ended is not None:
            return
        pursue = self._travel.non_fight
        if self._seed_started is None:
            self._seed_started = frame.timestamp
            pursue.set_seed(self._seed_bearing)
            self._log(frame, "seed_walk_start", bearing=list(self._seed_bearing))
        read = state.enemy_nearby_frame_id
        fresh = read is not None and (self._last_input_frame_id is None
                                      or read >= self._last_input_frame_id + self._seed_fresh_frames)
        reason = ("red_seen" if red and fresh else
                  "timeout" if frame.timestamp - self._seed_started >= self._config.seed_walk_max_seconds else None)
        if reason is not None:
            self._seed_ended = frame.timestamp
            pursue.set_seed(None)
            self._log(frame, "seed_walk_end", reason=reason, seconds=frame.timestamp - self._seed_started)

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self.is_terminal:
            return None
        self._latest_state = state
        self._ticks += 1
        completed = self._completion.update(state)
        self._silenced_reads = self._completion.reads
        if completed:
            self._terminal_status = "whisper_complete"
            self._log_outcome(frame)
            return None
        red = self._travel.targetable_red(state, frame.timestamp)
        if red:
            self._last_red_seen_timestamp = frame.timestamp
            self._red_seen_ticks += 1
        self._seed_walk(frame, state, red)
        previous_mode = self._travel.mode
        action = self._travel.step(frame, state, services)
        if action is not None:
            self._last_input_frame_id = frame.frame_id
        if self._travel.is_terminal:
            self._terminal_status = self._travel.terminal_status
            self._log_outcome(frame)
            return action
        if state.screen_mode != "IN_WORLD" or (
            self._travel.mode == TravelMode.NAVIGATE and previous_mode != TravelMode.NAVIGATE
        ):
            self._navigate_entered_timestamp = frame.timestamp
        if self._travel.mode == TravelMode.NAVIGATE and state.screen_mode == "IN_WORLD" and not self.seed_walk_active:
            if self._navigate_entered_timestamp is None:
                self._navigate_entered_timestamp = frame.timestamp
            start = self._navigate_entered_timestamp
            if self._last_red_seen_timestamp is not None:
                start = max(start, self._last_red_seen_timestamp)
            if self._seed_ended is not None:
                start = max(start, self._seed_ended)
            if frame.timestamp - start >= self._config.respawn_wait_seconds:
                self._terminal_status = "no_targets"
                self._log_outcome(frame)
        return action

    def _log(self, frame: StampedFrame, event: str, **values: Any) -> None:
        if self._log_stream is not None:
            self._log_stream.write(json.dumps({"event": event, "frame_id": frame.frame_id, **values},
                                              allow_nan=False) + "\n")
            self._log_stream.flush()

    def _log_outcome(self, frame: StampedFrame) -> None:
        details = {"completion_reason": self.completion_reason} if self._terminal_status == "whisper_complete" else {}
        self._log(frame, "clear_outcome", outcome=self._terminal_status, **details)
