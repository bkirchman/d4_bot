from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Protocol, TextIO

from framework.interfaces import Action, FrameProcessor, StampedFrame

from d4_bot.processors.combat import CombatProcessor
from d4_bot.processors.whisper_completion import WhisperCompletion
from d4_bot.state import GameState, GameStateUpdater
from d4_bot.survival import SurvivalReflex
from d4_bot.travel import TravelConfig


class NonFightMode(Protocol):
    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None: ...
    def suspend(self) -> None: ...
    def resume(self) -> None: ...
    @property
    def is_suspended(self) -> bool: ...
    @property
    def is_terminal(self) -> bool: ...
    @property
    def terminal_status(self) -> str | None: ...


class TravelMode(str, Enum):
    STARTING = "starting"
    NAVIGATE = "navigate"
    FIGHT = "fight"
    TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class TravelCounters:
    episodes: int
    engagements: int
    combat_timeouts: int
    potions_used: int
    bursts_sent: int
    sustains_sent: int
    aims_sent: int
    suspends: int
    ticks: int
    stalls: int = 0
    rotation_casts: int = 0


class TravelProcessor(FrameProcessor):
    def __init__(
        self,
        updater: GameStateUpdater | None,
        non_fight: NonFightMode,
        combat: CombatProcessor,
        survival: SurvivalReflex,
        config: TravelConfig,
        latency_frames: int,
        *, stop_on_whisper_complete: bool = False, silenced_confirm_reads: int = 3,
        objective_fresh_seconds: float = 5.0, log_stream: TextIO | None = None,
    ) -> None:
        if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
            raise ValueError("latency_frames must be a non-negative int")
        if not getattr(combat, "episodic", False):
            raise ValueError("combat.episodic must be True")
        if config.min_navigate_dwell_ticks < latency_frames:
            raise ValueError(
                "travel config 'min_navigate_dwell_ticks' "
                f"({config.min_navigate_dwell_ticks}) must be >= latency_frames ({latency_frames})"
            )
        if config.reengage_cooldown_ticks < latency_frames:
            raise ValueError(
                "travel config 'reengage_cooldown_ticks' "
                f"({config.reengage_cooldown_ticks}) must be >= latency_frames ({latency_frames})"
            )

        self._updater = updater
        self._non_fight = non_fight
        self._combat = combat
        self._survival = survival
        self._config = config
        self._latency_frames = latency_frames
        if not isinstance(stop_on_whisper_complete, bool):
            raise ValueError("stop_on_whisper_complete must be a boolean")
        self._completion = (WhisperCompletion(silenced_confirm_reads, objective_fresh_seconds, log_stream)
                            if stop_on_whisper_complete else None)

        self._mode = TravelMode.STARTING
        self._terminal_status: str | None = None
        self._latest_state: GameState | None = None
        self._last_switch_reason: str | None = None
        self._last_switch_frame_id: int | None = None

        self._episodes = 0
        self._bursts_sent = 0
        self._suspends = 0
        self._ticks = 0
        self._first_timestamp: float | None = None
        self._navigate_entered_frame_id = 0
        self._last_episode_end_frame_id: int | None = None
        self._suppress_until: float | None = None
        self._stalls = 0
        self._screen_gate_suspended = False
        self._mounted_guard_complete = latency_frames == 0
        self._mounted_guard_in_world_frames = 0

    @property
    def mode(self) -> TravelMode:
        return self._mode

    @property
    def non_fight(self) -> NonFightMode:
        return self._non_fight

    @property
    def status(self) -> str:
        return self._terminal_status if self._terminal_status is not None else "running"

    @property
    def is_terminal(self) -> bool:
        return self._mode == TravelMode.TERMINAL

    @property
    def terminal_status(self) -> str | None:
        return self._terminal_status

    @property
    def completion_reason(self) -> str | None:
        return self._completion.reason if self._completion is not None else None

    @property
    def counters(self) -> TravelCounters:
        combat = self._combat.counters
        return TravelCounters(
            episodes=self._episodes,
            engagements=combat.engagements,
            combat_timeouts=combat.combat_timeouts,
            potions_used=self._survival.potions_used,
            bursts_sent=self._bursts_sent,
            sustains_sent=combat.sustains_sent,
            aims_sent=combat.aims_sent,
            suspends=self._suspends,
            ticks=self._ticks,
            stalls=self._stalls,
            rotation_casts=combat.rotation_casts,
        )

    @property
    def latest_state(self) -> GameState | None:
        return self._latest_state

    @property
    def last_switch_reason(self) -> str | None:
        return self._last_switch_reason

    @property
    def last_switch_frame_id(self) -> int | None:
        return self._last_switch_frame_id

    def targetable_red(self, state: GameState, timestamp: float) -> bool:
        selector = getattr(self._non_fight, "targetable_red", None)
        if selector is not None:
            return selector(state, timestamp)
        dots = state.minimap_enemy_dots
        red = dots.by_band.get("red") if dots is not None else None
        return red is not None and red.nearest_cluster is not None

    def _terminate(self, status: str) -> None:
        self._terminal_status = status
        self._mode = TravelMode.TERMINAL

    def _switch(self, mode: TravelMode, frame_id: int, reason: str) -> None:
        self._mode = mode
        self._last_switch_reason = reason
        self._last_switch_frame_id = frame_id

    def _suspend_non_fight(self) -> None:
        if not self._non_fight.is_suspended:
            self._non_fight.suspend()
            self._suspends += 1

    def _resume_non_fight(self) -> None:
        if self._non_fight.is_suspended:
            self._non_fight.resume()

    def process(self, frame: StampedFrame, services: Mapping[str, Any]) -> Action | None:
        if self.is_terminal:
            return None

        if self._updater is None:
            raise RuntimeError("process() requires an updater; use step() when the caller owns the GameStateUpdater")
        state = self._updater.update(frame)
        return self.step(frame, state, services)

    def step(
        self, frame: StampedFrame, state: GameState, services: Mapping[str, Any],
    ) -> Action | None:
        if self.is_terminal:
            return None

        self._latest_state = state
        self._ticks += 1
        if self._first_timestamp is None:
            self._first_timestamp = frame.timestamp

        reason = self._survival.check_terminal(frame, state)
        if reason is not None:
            self._terminate(reason)
            return None

        if self._completion is not None and self._completion.update(state):
            self._terminate("whisper_complete")
            return None

        if state.screen_mode != "IN_WORLD":
            if self._mode == TravelMode.NAVIGATE and not self._non_fight.is_suspended:
                self._suspend_non_fight()
                self._screen_gate_suspended = True
            return None

        if self._screen_gate_suspended and self._mode == TravelMode.NAVIGATE:
            self._resume_non_fight()
            self._screen_gate_suspended = False

        if not self._mounted_guard_complete:
            self._mounted_guard_in_world_frames += 1
            if state.mounted:
                self._terminate("mounted_at_start")
                return None
            if self._mounted_guard_in_world_frames >= self._latency_frames:
                self._mounted_guard_complete = True
            return None

        if frame.timestamp - self._first_timestamp >= self._config.travel_timeout_seconds:
            self._terminate("travel_timeout")
            return None

        if self._mode == TravelMode.NAVIGATE and state.health_status == "LOW":
            self._suppress_until = None

        potion = self._survival.maybe_potion(frame, state)
        if potion is not None:
            return potion

        if self._mode == TravelMode.STARTING:
            action = self._combat.step(frame, state, services)
            if self._combat.combat_state.name != "START":
                if self._combat.episode_active:
                    self._suspend_non_fight()
                    self._episodes += 1
                    self._switch(TravelMode.FIGHT, frame.frame_id, "combat_episode_started")
                else:
                    self._navigate_entered_frame_id = frame.frame_id
                    self._switch(TravelMode.NAVIGATE, frame.frame_id, "combat_started")
            return action

        if self._mode == TravelMode.NAVIGATE:
            allows_engagement = getattr(self._non_fight, "allows_engagement", None)
            if (
                state.enemy_engaged
                and not state.mounted
                and (self._suppress_until is None or frame.timestamp >= self._suppress_until)
                and (allows_engagement is None or allows_engagement(state, frame.timestamp))
                and frame.frame_id - self._navigate_entered_frame_id >= self._config.min_navigate_dwell_ticks
                and (
                    self._last_episode_end_frame_id is None
                    or frame.frame_id - self._last_episode_end_frame_id >= self._config.reengage_cooldown_ticks
                )
            ):
                self._suspend_non_fight()
                self._episodes += 1
                self._switch(TravelMode.FIGHT, frame.frame_id, "enemy_engaged")
            else:
                action = self._non_fight.step(frame, state, services)
                if isinstance(action, Action) and isinstance(action.payload, Mapping) and "move_duration" in action.payload:
                    self._bursts_sent += 1
                if self._non_fight.is_terminal:
                    self._terminate(str(self._non_fight.terminal_status))
                return action

        if self._mode == TravelMode.FIGHT:
            action = self._combat.step(frame, state, services)
            if not self._combat.episode_active:
                self._last_episode_end_frame_id = frame.frame_id
                result = self._combat.last_episode_result
                if result == "stalled":
                    self._stalls += 1
                    self._suppress_until = frame.timestamp + self._combat.stall_ignore_seconds
                    note_stall = getattr(self._non_fight, "note_stall", None)
                    if note_stall is not None:
                        note_stall(self._combat.last_stall_bearing, frame.timestamp)
                if result == "timeout" and self._combat.counters.combat_timeouts >= self._config.max_combat_timeouts:
                    self._terminate("combat_timeouts_exceeded")
                    return action
                self._resume_non_fight()
                self._navigate_entered_frame_id = frame.frame_id
                self._switch(TravelMode.NAVIGATE, frame.frame_id, f"episode_{result}")
            return action

        return None
