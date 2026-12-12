from __future__ import annotations

from dataclasses import dataclass
import json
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
                 *, log_stream: TextIO | None = None) -> None:
        self._updater = updater
        self._travel = travel
        self._config = config
        self._log_stream = log_stream
        self._terminal_status: str | None = None
        self._latest_state: GameState | None = None
        self._ticks = 0
        self._red_seen_ticks = 0
        self._silenced_reads = 0
        self._completion = WhisperCompletion(config.silenced_confirm_reads)
        self._last_red_seen_timestamp: float | None = None
        self._navigate_entered_timestamp: float | None = None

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
        if self._travel.targetable_red(state, frame.timestamp):
            self._last_red_seen_timestamp = frame.timestamp
            self._red_seen_ticks += 1
        previous_mode = self._travel.mode
        action = self._travel.step(frame, state, services)
        if self._travel.is_terminal:
            self._terminal_status = self._travel.terminal_status
            self._log_outcome(frame)
            return action
        if state.screen_mode != "IN_WORLD" or (
            self._travel.mode == TravelMode.NAVIGATE and previous_mode != TravelMode.NAVIGATE
        ):
            self._navigate_entered_timestamp = frame.timestamp
        if self._travel.mode == TravelMode.NAVIGATE and state.screen_mode == "IN_WORLD":
            if self._navigate_entered_timestamp is None:
                self._navigate_entered_timestamp = frame.timestamp
            start = self._navigate_entered_timestamp
            if self._last_red_seen_timestamp is not None:
                start = max(start, self._last_red_seen_timestamp)
            if frame.timestamp - start >= self._config.respawn_wait_seconds:
                self._terminal_status = "no_targets"
                self._log_outcome(frame)
        return action

    def _log_outcome(self, frame: StampedFrame) -> None:
        if self._log_stream is not None:
            self._log_stream.write(json.dumps({"event": "clear_outcome", "frame_id": frame.frame_id,
                                               "outcome": self._terminal_status}) + "\n")
            self._log_stream.flush()
