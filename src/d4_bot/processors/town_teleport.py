from __future__ import annotations

from enum import Enum
from typing import Any, Mapping

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from d4_bot.town_config import TownConfig


class TownTeleportState(str, Enum):
    START = "start"
    CASTING = "casting"
    LOADING = "loading"
    CONFIRMING = "confirming"
    TERMINAL = "terminal"


class TeleportToTownSkill:
    def __init__(
        self, commands: CommandRegistry, config: TownConfig, survival: SurvivalReflex, latency_frames: int,
    ) -> None:
        config.validate_commands(commands)
        if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
            raise ValueError("latency_frames must be a non-negative integer")
        self._commands = commands
        self._config = config
        self._survival = survival
        self._latency_frames = latency_frames
        self._state = TownTeleportState.START
        self._outcome: str | None = None
        self._start_timestamp: float | None = None
        self._phase_timestamp: float | None = None
        self._press_frame_id: int | None = None
        self._arrival_frame_id: int | None = None
        self._last_read_frame_id: int | None = None
        self._agreeing_reads = 0

    @property
    def state(self) -> TownTeleportState:
        return self._state

    @property
    def outcome(self) -> str | None:
        return self._outcome

    def _finish(self, outcome: str, *, clear_absence: bool) -> None:
        if clear_absence:
            self._survival.clear_expected_absence()
        self._outcome = outcome
        self._state = TownTeleportState.TERMINAL

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self._outcome is not None:
            return None

        if self._state == TownTeleportState.START:
            if self._start_timestamp is None:
                self._start_timestamp = frame.timestamp
            elapsed = frame.timestamp - self._start_timestamp
            if state.screen_mode == "IN_WORLD" and elapsed <= self._config.leave_timeout_seconds:
                self._survival.expect_absence_until(frame.timestamp + self._config.session_max_seconds)
                self._press_frame_id = frame.frame_id
                self._phase_timestamp = frame.timestamp
                self._state = TownTeleportState.CASTING
                return Action(frame.frame_id, frame.timestamp, dict(self._commands.get(self._config.teleport_command)()))
            if elapsed >= self._config.leave_timeout_seconds:
                self._finish("teleport_not_started", clear_absence=True)
            return None

        if self._state == TownTeleportState.CASTING:
            assert self._press_frame_id is not None and self._phase_timestamp is not None
            elapsed = frame.timestamp - self._phase_timestamp
            if (
                frame.frame_id - self._press_frame_id >= self._latency_frames
                and state.screen_mode != "IN_WORLD" and elapsed <= self._config.leave_timeout_seconds
            ):
                self._state = TownTeleportState.LOADING
                self._phase_timestamp = frame.timestamp
            elif elapsed >= self._config.leave_timeout_seconds:
                self._finish("teleport_not_started", clear_absence=True)
            return None

        if self._state == TownTeleportState.LOADING:
            assert self._phase_timestamp is not None
            elapsed = frame.timestamp - self._phase_timestamp
            if state.screen_mode == "IN_WORLD" and elapsed <= self._config.arrive_timeout_seconds:
                self._state = TownTeleportState.CONFIRMING
                self._phase_timestamp = frame.timestamp
                self._arrival_frame_id = frame.frame_id
            elif elapsed >= self._config.arrive_timeout_seconds:
                self._finish("arrival_timeout", clear_absence=False)
                return None
            else:
                return None

        if self._state == TownTeleportState.CONFIRMING:
            assert self._phase_timestamp is not None and self._arrival_frame_id is not None
            elapsed = frame.timestamp - self._phase_timestamp
            read_frame_id = state.in_town_frame_id
            if state.screen_mode != "IN_WORLD" or state.mounted:
                self._agreeing_reads = 0
            if (
                read_frame_id is not None and read_frame_id >= self._arrival_frame_id
                and (self._last_read_frame_id is None or read_frame_id > self._last_read_frame_id)
                and elapsed <= self._config.confirm_timeout_seconds
            ):
                self._last_read_frame_id = read_frame_id
                self._agreeing_reads = self._agreeing_reads + 1 if state.in_town else 0
                if self._agreeing_reads >= self._config.town_confirm_reads:
                    self._finish("in_town", clear_absence=True)
                    return None
            if elapsed >= self._config.confirm_timeout_seconds:
                self._finish("not_in_town", clear_absence=True)
        return None
