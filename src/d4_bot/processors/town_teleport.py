from __future__ import annotations

from enum import Enum
from typing import Any, Mapping

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from d4_bot.town_config import TownConfig
from d4_bot.processors.teleport_transition import TeleportTransition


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
        self._transition: TeleportTransition | None = None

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
                self._transition = TeleportTransition(
                    input_frame_id=frame.frame_id, input_timestamp=frame.timestamp,
                    latency_frames=self._latency_frames, loop_margin_frames=0,
                    cast_timeout_seconds=self._config.leave_timeout_seconds,
                    arrive_timeout_seconds=self._config.arrive_timeout_seconds,
                    confirm_timeout_seconds=self._config.confirm_timeout_seconds,
                    confirm_reads=self._config.town_confirm_reads,
                    arrival_predicate=lambda s: s.in_town,
                    read_frame=lambda s: s.in_town_frame_id,
                )
                self._state = TownTeleportState.CASTING
                return Action(frame.frame_id, frame.timestamp, dict(self._commands.get(self._config.teleport_command)()))
            if elapsed >= self._config.leave_timeout_seconds:
                self._finish("teleport_not_started", clear_absence=True)
            return None

        assert self._transition is not None
        self._transition.step(frame, state)
        outcome = self._transition.outcome
        if outcome is not None:
            translated = {"arrived": "in_town", "not_arrived": "not_in_town",
                          "cast_interrupted": "teleport_not_started"}.get(outcome, outcome)
            self._finish(translated, clear_absence=outcome != "arrival_timeout")
        else:
            self._state = TownTeleportState(self._transition.state.value)
        return None
