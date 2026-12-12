from __future__ import annotations

from enum import Enum
from typing import Any, Mapping

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.map_config import MapConfig
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex


class MapFavorsState(str, Enum):
    START = "start"
    OPENING = "opening"
    READ = "read"
    CLOSING = "closing"
    TERMINAL = "terminal"


class ReadFavorsSkill:
    def __init__(
        self, commands: CommandRegistry, config: MapConfig, survival: SurvivalReflex, latency_frames: int,
        *, keep_open_below: int | None = None,
    ) -> None:
        config.validate_commands(commands)
        if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
            raise ValueError("latency_frames must be a non-negative integer")
        if keep_open_below is not None and (type(keep_open_below) is not int or keep_open_below < 0):
            raise ValueError("keep_open_below must be a non-negative integer or None")
        self._commands = commands
        self._config = config
        self._survival = survival
        self._latency_frames = latency_frames
        self._keep_open_below = keep_open_below
        self._state = MapFavorsState.START
        self._outcome: str | None = None
        self._favors: int | None = None
        self._start_timestamp: float | None = None
        self._phase_timestamp: float | None = None
        self._press_frame_id: int | None = None
        self._read_start_frame_id: int | None = None
        self._last_read_frame_id: int | None = None
        self._last_value: int | None = None
        self._agreeing_reads = 0
        self._read_failed = False

    @property
    def state(self) -> MapFavorsState:
        return self._state

    @property
    def outcome(self) -> str | None:
        return self._outcome

    @property
    def favors(self) -> int | None:
        return self._favors

    def _begin_read(self, frame: StampedFrame) -> None:
        self._state = MapFavorsState.READ
        self._phase_timestamp = frame.timestamp
        self._read_start_frame_id = frame.frame_id

    def _finish(self, outcome: str) -> None:
        self._outcome = outcome
        self._state = MapFavorsState.TERMINAL

    def _action(self, frame: StampedFrame, command: str) -> Action:
        return Action(frame.frame_id, frame.timestamp, dict(self._commands.get(command)()))

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self._outcome is not None:
            return None

        if self._state == MapFavorsState.START:
            if self._start_timestamp is None:
                self._start_timestamp = frame.timestamp
            if frame.timestamp - self._start_timestamp > self._config.open_timeout_seconds:
                self._finish("map_open_timeout")
                return None
            if state.screen_mode == "MAP":
                self._survival.expect_absence_until(frame.timestamp + self._config.session_max_seconds)
                self._begin_read(frame)
            elif state.screen_mode == "IN_WORLD":
                self._survival.expect_absence_until(frame.timestamp + self._config.session_max_seconds)
                self._press_frame_id = frame.frame_id
                self._phase_timestamp = frame.timestamp
                self._state = MapFavorsState.OPENING
                return self._action(frame, self._config.open_command)
            elif frame.timestamp - self._start_timestamp >= self._config.open_timeout_seconds:
                self._finish("map_open_timeout")
                return None
            else:
                return None

        if self._state == MapFavorsState.OPENING:
            assert self._press_frame_id is not None and self._phase_timestamp is not None
            if (
                frame.frame_id - self._press_frame_id >= self._latency_frames and state.screen_mode == "MAP"
                and frame.timestamp - self._phase_timestamp <= self._config.open_timeout_seconds
            ):
                self._begin_read(frame)
            elif frame.timestamp - self._phase_timestamp >= self._config.open_timeout_seconds:
                self._finish("map_open_timeout")
                return None
            else:
                return None

        if self._state == MapFavorsState.READ:
            assert self._phase_timestamp is not None and self._read_start_frame_id is not None
            read_frame_id = state.grim_favors_frame_id
            if (
                state.screen_mode == "MAP" and state.grim_favors is not None and read_frame_id is not None
                and read_frame_id >= self._read_start_frame_id
                and (self._last_read_frame_id is None or read_frame_id > self._last_read_frame_id)
                and frame.timestamp - self._phase_timestamp <= self._config.read_timeout_seconds
            ):
                self._last_read_frame_id = read_frame_id
                if state.grim_favors == self._last_value:
                    self._agreeing_reads += 1
                else:
                    self._last_value = state.grim_favors
                    self._agreeing_reads = 1
                if self._agreeing_reads >= self._config.favors_reads_required:
                    self._favors = state.grim_favors
                    if self._keep_open_below is not None and self._favors < self._keep_open_below:
                        self._survival.clear_expected_absence()
                        self._finish("favors_read")
                        return None
                    self._state = MapFavorsState.CLOSING
            if self._state == MapFavorsState.READ and frame.timestamp - self._phase_timestamp >= self._config.read_timeout_seconds:
                self._read_failed = True
                self._state = MapFavorsState.CLOSING
            if self._state == MapFavorsState.READ:
                return None
            self._press_frame_id = frame.frame_id
            self._phase_timestamp = frame.timestamp
            return self._action(frame, self._config.close_command)

        if self._state == MapFavorsState.CLOSING:
            assert self._press_frame_id is not None and self._phase_timestamp is not None
            if (
                frame.frame_id - self._press_frame_id >= self._latency_frames and state.screen_mode == "IN_WORLD"
                and frame.timestamp - self._phase_timestamp <= self._config.close_timeout_seconds
            ):
                self._survival.clear_expected_absence()
                self._finish("favors_unreadable" if self._read_failed else "favors_read")
            elif frame.timestamp - self._phase_timestamp >= self._config.close_timeout_seconds:
                self._finish("map_close_timeout")
        return None
