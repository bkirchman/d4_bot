from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from framework.interfaces import Action, FrameProcessor, StampedFrame

from d4_bot.clear_config import ClearConfig
from d4_bot.processors.travel import TravelCounters, TravelMode, TravelProcessor
from d4_bot.state import GameState, GameStateUpdater


@dataclass(frozen=True, slots=True)
class ClearCounters:
    ticks: int
    red_seen_ticks: int
    silenced_reads: int


class ClearProcessor(FrameProcessor):
    def __init__(self, updater: GameStateUpdater | None, travel: TravelProcessor, config: ClearConfig) -> None:
        self._updater = updater
        self._travel = travel
        self._config = config
        self._terminal_status: str | None = None
        self._latest_state: GameState | None = None
        self._ticks = 0
        self._red_seen_ticks = 0
        self._silenced_reads = 0
        self._last_silenced_frame_id: int | None = None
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
        if state.whisper_silenced is not None and state.whisper_silenced_frame_id is not None:
            if state.whisper_silenced_frame_id != self._last_silenced_frame_id:
                self._last_silenced_frame_id = state.whisper_silenced_frame_id
                self._silenced_reads = self._silenced_reads + 1 if state.whisper_silenced else 0
        if self._silenced_reads >= self._config.silenced_confirm_reads:
            self._terminal_status = "whisper_complete"
            return None
        dots = state.minimap_enemy_dots
        red = dots.by_band.get("red") if dots is not None else None
        if red is not None and red.nearest_cluster is not None:
            self._last_red_seen_timestamp = frame.timestamp
            self._red_seen_ticks += 1
        previous_mode = self._travel.mode
        action = self._travel.step(frame, state, services)
        if self._travel.is_terminal:
            self._terminal_status = self._travel.terminal_status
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
        return action
