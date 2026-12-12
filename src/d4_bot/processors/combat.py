from __future__ import annotations

import math
import logging
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Literal, Mapping, Optional

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, FrameProcessor, StampedFrame

from d4_bot.combat.config import CombatConfig
from d4_bot.combat.loadout import CombatLoadout
from d4_bot.processors.navigation import _capture_fps_from_services, _clamp
from d4_bot.state import GameState, GameStateUpdater, StateDiff
from d4_bot.survival import SurvivalReflex


class CombatState(str, Enum):
    START = "start"
    IDLE = "idle"
    ATTACKING = "attacking"
    KILL_VERIFY = "kill_verify"
    TERMINAL = "terminal"


@dataclass(frozen=True, slots=True)
class CombatCounters:
    engagements: int
    potions_used: int
    sustains_sent: int
    openers_sent: int
    engage_casts: int
    ticks: int
    aims_sent: int
    combat_timeouts: int
    stalls: int = 0
    steps_sent: int = 0
    rotation_casts: int = 0


class CombatProcessor(FrameProcessor):
    def __init__(
        self,
        updater: GameStateUpdater | None,
        state_differ: Callable[[GameState | None, GameState], StateDiff],
        commands: CommandRegistry,
        loadout: CombatLoadout,
        config: CombatConfig,
        latency_frames: int,
        potion_cooldown_seconds: float,
        run_opener: bool = True,
        *,
        standalone_survival: bool = True,
        left_world_seconds: float | None = None,
        episodic: bool = False,
        step_command: str = "move_nav_burst",
    ) -> None:
        if episodic and standalone_survival:
            raise ValueError("episodic mode requires standalone_survival=False (the arbiter owns survival)")
        if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
            raise ValueError("latency_frames must be a non-negative integer")
        if (
            isinstance(potion_cooldown_seconds, bool)
            or not isinstance(potion_cooldown_seconds, (int, float))
            or not math.isfinite(potion_cooldown_seconds)
            or potion_cooldown_seconds < 0
        ):
            raise ValueError("potion_cooldown_seconds must be finite and non-negative")
        names = list(loadout.opener + loadout.engage)
        names.extend(step.command for step in loadout.rotation)
        if loadout.sustain is not None:
            names.append(loadout.sustain.command)
        if loadout.potion is not None:
            names.append(loadout.potion.command)
        if loadout.melee_reach_px is not None:
            names.append(step_command)
        for name in names:
            if name not in commands:
                raise ValueError(f"combat loadout uses unknown command '{name}'")
        if loadout.melee_reach_px is not None:
            step_payload = commands.get(step_command)()
            duration = step_payload.get("move_duration")
            if (set(step_payload) != {"move_x", "move_y", "move_duration"}
                    or isinstance(duration, bool) or not isinstance(duration, int) or duration <= 0):
                raise ValueError(f"step command '{step_command}' must be a bounded stick-only move")

        self._updater = updater
        self._state_differ = state_differ
        self._commands = commands
        self._loadout = loadout
        self._config = config
        self._step_command = step_command
        self._latency_frames = latency_frames
        self._episodic = episodic
        self._survival = (
            SurvivalReflex(
                commands,
                loadout.potion.command if loadout.potion is not None else None,
                potion_cooldown_seconds,
                left_world_seconds,
            )
            if standalone_survival else None
        )
        self._combat_state = CombatState.START
        self._terminal_reason: str | None = None
        self._previous_state: GameState | None = None
        self._pending: deque[tuple[str, str]] = deque(
            (name, "opener") for name in loadout.opener if run_opener
        )
        self._safety_checked = False
        self._last_opener_timestamp: float | None = None
        self._last_sustain_frame_id: int | None = None
        self._last_sustain_timestamp: float | None = None
        self._latest_frame_timestamp: float | None = None
        self._sustain_press_ms = 0
        self._last_aim_bearing: float | None = None
        self._last_episode_result: str | None = None
        self._idle_start = 0.0
        self._engagement_start = 0.0
        self._verify_start = 0
        self._engagements = 0
        self._sustains_sent = 0
        self._steps_sent = 0
        self._rotation_casts = 0
        self._rotation_last_sent: list[float | None] = [None] * len(loadout.rotation)
        self._openers_sent = 0
        self._engage_casts = 0
        self._ticks = 0
        self._aims_sent = 0
        self._combat_timeouts = 0
        self._stalls = 0
        self._bar_stalls = 0
        self._far_dot_stalls = 0
        self._static_stalls = 0
        self._last_stall_bearing: tuple[float, float] | None = None
        self._last_stall_kind: Literal["bar", "far_dot", "static_dots"] | None = None
        self._episode_start_frame_id: int | None = None
        self._stall_ref_px: int | None = None
        self._stall_window_start_timestamp: float | None = None
        self._stall_last_read_frame_id: int | None = None
        self._far_stall_start_timestamp: float | None = None
        self._far_stall_last_read_frame_id: int | None = None
        self._static_stall_start_timestamp: float | None = None
        self._static_stall_last_read_frame_id: int | None = None
        self._static_distance_ref: float | None = None
        self._static_count_ref: int | None = None

    @property
    def combat_state(self) -> CombatState:
        return self._combat_state

    @property
    def latest_state(self) -> GameState | None:
        return self._previous_state

    @property
    def status(self) -> str:
        return self._terminal_reason if self._terminal_reason is not None else "running"

    @property
    def is_terminal(self) -> bool:
        return self._combat_state == CombatState.TERMINAL

    @property
    def terminal_reason(self) -> str | None:
        return self._terminal_reason

    @property
    def episodic(self) -> bool:
        return self._episodic

    @property
    def episode_active(self) -> bool:
        if self._combat_state in (CombatState.ATTACKING, CombatState.KILL_VERIFY):
            return True
        return (
            self._combat_state == CombatState.IDLE
            and self._last_episode_result != "stalled"
            and self._latest_frame_timestamp is not None
            and self._sustain_held(self._latest_frame_timestamp)
        )

    @property
    def last_episode_result(self) -> str | None:
        return self._last_episode_result

    @property
    def bar_stalls(self) -> int:
        return self._bar_stalls

    @property
    def far_dot_stalls(self) -> int:
        return self._far_dot_stalls

    @property
    def static_stalls(self) -> int:
        return self._static_stalls

    @property
    def last_stall_bearing(self) -> tuple[float, float] | None:
        return self._last_stall_bearing

    @property
    def last_stall_kind(self) -> Literal["bar", "far_dot", "static_dots"] | None:
        return self._last_stall_kind

    @property
    def stall_ignore_seconds(self) -> float:
        return self._config.stall_ignore_seconds

    @property
    def counters(self) -> CombatCounters:
        return CombatCounters(
            engagements=self._engagements,
            potions_used=self._survival.potions_used if self._survival is not None else 0,
            sustains_sent=self._sustains_sent,
            openers_sent=self._openers_sent,
            engage_casts=self._engage_casts,
            ticks=self._ticks,
            aims_sent=self._aims_sent,
            combat_timeouts=self._combat_timeouts,
            stalls=self._stalls,
            steps_sent=self._steps_sent,
            rotation_casts=self._rotation_casts,
        )

    def process(self, frame: StampedFrame, services: Mapping[str, Any]) -> Optional[Action]:
        if self._updater is None:
            raise RuntimeError("process() requires an updater; use step() when the caller owns the GameStateUpdater")
        if not self._safety_checked:
            self._check_sustain_safety(services)
            self._safety_checked = True
        state = self._updater.update(frame)
        return self.step(frame, state, services)

    def step(
        self, frame: StampedFrame, state: GameState, services: Mapping[str, Any],
    ) -> Optional[Action]:
        if not self._safety_checked:
            self._check_sustain_safety(services)
            self._safety_checked = True
        self._state_differ(self._previous_state, state)
        self._previous_state = state
        self._latest_frame_timestamp = frame.timestamp
        self._ticks += 1
        if self.is_terminal:
            return None
        if self._survival is not None:
            terminal_reason = self._survival.check_terminal(frame, state)
            if terminal_reason is not None:
                self._terminate(terminal_reason)
                return None

        if state.screen_mode != "IN_WORLD":
            return None

        self._advance(frame, state)
        if self.is_terminal:
            return None

        if self._combat_state != CombatState.START and self._survival is not None:
            action = self._survival.maybe_potion(frame, state)
            if action is not None:
                return action

        if self._pending:
            name, kind = self._pending[0]
            action = self._action(frame, name)
            self._pending.popleft()
            if kind == "opener":
                self._last_opener_timestamp = frame.timestamp
                self._openers_sent += 1
            else:
                self._engage_casts += 1
            return action

        if self._combat_state in (CombatState.ATTACKING, CombatState.KILL_VERIFY):
            due: list[tuple[float, int]] = []
            for index, rotation in enumerate(self._loadout.rotation):
                last = self._rotation_last_sent[index]
                if last is not None and frame.timestamp < last + rotation.every_seconds:
                    continue
                prompt = state.interact_prompt
                if (prompt is not None and prompt.present
                        and 0 <= frame.frame_id - prompt.frame_id <= self._latency_frames + self._config.kill_verify_extra_ticks
                        and self._commands.get(rotation.command)().get("button_1") == 1):
                    logging.getLogger(__name__).info("rotation_skipped_interact frame_id=%s command=%s score=%s",
                                                     frame.frame_id, rotation.command, prompt.score)
                    continue
                if rotation.min_health_fraction is not None and (
                    state.health_status not in ("LOW", "OK")
                    or not state.health_liquid_found
                    or state.health_fill_fraction is None
                    or not math.isfinite(state.health_fill_fraction)
                    or not rotation.min_health_fraction <= state.health_fill_fraction <= 1
                ):
                    continue
                due.append((float("-inf") if last is None else last + rotation.every_seconds, index))
            if due:
                if self._sustain_held(frame.timestamp):
                    return None
                _, index = min(due)
                action = self._action(frame, self._loadout.rotation[index].command)
                self._rotation_last_sent[index] = frame.timestamp
                self._rotation_casts += 1
                return action

        sustain = self._loadout.sustain
        if (
            sustain is not None
            and self._combat_state in (CombatState.ATTACKING, CombatState.KILL_VERIFY)
            and (
                self._last_sustain_frame_id is None
                or frame.frame_id - self._last_sustain_frame_id >= sustain.refresh_ticks
            )
        ):
            cluster = state.minimap_enemy_dots.nearest_cluster if state.minimap_enemy_dots is not None else None
            if (self._loadout.melee_reach_px is not None and cluster is not None
                    and cluster.distance > self._loadout.melee_reach_px):
                if self._sustain_held(frame.timestamp):
                    return None
                magnitude = self._config.aim_stick_magnitude
                payload = dict(self._commands.get(self._step_command)())
                payload["move_x"] = _clamp(round(cluster.dx / cluster.distance * magnitude), -magnitude, magnitude)
                payload["move_y"] = _clamp(round(cluster.dy / cluster.distance * magnitude), -magnitude, magnitude)
                self._last_sustain_frame_id = frame.frame_id
                self._last_aim_bearing = None
                self._steps_sent += 1
                return Action(frame_id=frame.frame_id, timestamp=frame.timestamp, payload=payload)
            action = self._action(frame, sustain.command)
            if sustain.hold_behaviour == "aim" and cluster is not None and cluster.distance > 0:
                bearing = math.atan2(cluster.dy, cluster.dx)
                difference = (
                    abs(math.degrees(math.atan2(
                        math.sin(bearing - self._last_aim_bearing),
                        math.cos(bearing - self._last_aim_bearing),
                    )))
                    if self._last_aim_bearing is not None else None
                )
                if difference is None or difference >= self._config.aim_threshold_degrees:
                    magnitude = self._config.aim_stick_magnitude
                    payload = dict(action.payload)
                    payload["move_x"] = _clamp(round(cluster.dx / cluster.distance * magnitude), -magnitude, magnitude)
                    payload["move_y"] = _clamp(round(cluster.dy / cluster.distance * magnitude), -magnitude, magnitude)
                    payload["move_duration"] = self._config.aim_move_duration_ms
                    action = Action(frame_id=frame.frame_id, timestamp=frame.timestamp, payload=payload)
                    self._last_aim_bearing = bearing
                    self._aims_sent += 1
            self._last_sustain_frame_id = frame.frame_id
            self._last_sustain_timestamp = frame.timestamp
            self._sustains_sent += 1
            return action
        return None

    def _advance(self, frame: StampedFrame, state: GameState) -> None:
        if self._combat_state == CombatState.START:
            if not self._pending and (
                self._last_opener_timestamp is None
                or frame.timestamp - self._last_opener_timestamp >= self._config.opener_settle_seconds
            ):
                self._enter_idle(frame.timestamp)

        if self._combat_state == CombatState.IDLE:
            if state.enemy_engaged:
                self._combat_state = CombatState.ATTACKING
                self._engagement_start = frame.timestamp
                self._episode_start_frame_id = frame.frame_id
                self._stall_ref_px = None
                self._stall_window_start_timestamp = None
                self._stall_last_read_frame_id = None
                self._far_stall_start_timestamp = None
                self._far_stall_last_read_frame_id = None
                self._static_stall_start_timestamp = None
                self._static_stall_last_read_frame_id = None
                self._static_distance_ref = None
                self._static_count_ref = None
                self._last_episode_result = None
                self._last_sustain_frame_id = None
                self._last_aim_bearing = None
                self._rotation_last_sent = [None] * len(self._loadout.rotation)
                self._pending.extend((name, "engage") for name in self._loadout.engage)
            elif not self._episodic and frame.timestamp - self._idle_start >= self._config.idle_clear_seconds:
                self._terminate("combat_clear")
            if not self._episodic or self._combat_state != CombatState.ATTACKING:
                return

        if self._combat_state in (CombatState.ATTACKING, CombatState.KILL_VERIFY):
            if self._episodic and self._combat_state == CombatState.ATTACKING:
                read_id = state.target_bar_fill_frame_id
                if (
                    read_id is not None
                    and self._episode_start_frame_id is not None
                    and read_id >= self._episode_start_frame_id + self._latency_frames
                    and (self._stall_last_read_frame_id is None or read_id > self._stall_last_read_frame_id)
                ):
                    self._stall_last_read_frame_id = read_id
                    fill = state.target_bar_fill_px
                    if fill is None:
                        self._stall_ref_px = None
                        self._stall_window_start_timestamp = None
                    elif self._stall_ref_px is None or abs(fill - self._stall_ref_px) >= self._config.stall_min_change_px:
                        self._stall_ref_px = fill
                        self._stall_window_start_timestamp = frame.timestamp
                    elif (
                        self._stall_window_start_timestamp is not None
                        and frame.timestamp - self._stall_window_start_timestamp >= self._config.stall_window_seconds
                    ):
                        self._record_stall(frame, state, "bar")
                        return
                if state.enemy_present is True:
                    self._far_stall_start_timestamp = None
                    self._static_stall_start_timestamp = None
                else:
                    read_id = state.enemy_nearby_frame_id
                    if (
                        read_id is not None
                        and self._episode_start_frame_id is not None
                        and read_id >= self._episode_start_frame_id + self._latency_frames
                        and (self._far_stall_last_read_frame_id is None or read_id > self._far_stall_last_read_frame_id)
                    ):
                        self._far_stall_last_read_frame_id = read_id
                        dots = state.minimap_enemy_dots
                        cluster = dots.nearest_cluster if dots is not None else None
                        if cluster is None or cluster.distance < self._config.far_dot_px:
                            self._far_stall_start_timestamp = None
                        elif self._far_stall_start_timestamp is None:
                            self._far_stall_start_timestamp = frame.timestamp
                        elif frame.timestamp - self._far_stall_start_timestamp >= self._config.far_stall_window_seconds:
                            self._record_stall(frame, state, "far_dot")
                            return
                    read_id = state.enemy_nearby_frame_id
                    if (
                        read_id is not None
                        and self._episode_start_frame_id is not None
                        and read_id >= self._episode_start_frame_id + self._latency_frames
                        and (self._static_stall_last_read_frame_id is None or read_id > self._static_stall_last_read_frame_id)
                    ):
                        self._static_stall_last_read_frame_id = read_id
                        dots = state.minimap_enemy_dots
                        cluster = dots.nearest_cluster if dots is not None else None
                        if dots is None or cluster is None or dots.dots_in_radius < 1:
                            self._static_stall_start_timestamp = None
                        elif (
                            self._static_stall_start_timestamp is None
                            or self._static_distance_ref is None
                            or self._static_count_ref is None
                            or abs(cluster.distance - self._static_distance_ref) > self._config.static_distance_tolerance_px
                            or abs(dots.dots_in_radius - self._static_count_ref) > self._config.static_count_tolerance
                        ):
                            self._static_distance_ref = cluster.distance
                            self._static_count_ref = dots.dots_in_radius
                            self._static_stall_start_timestamp = frame.timestamp
                        elif frame.timestamp - self._static_stall_start_timestamp >= self._config.static_stall_window_seconds:
                            self._record_stall(frame, state, "static_dots")
                            return
            if (
                self._combat_state == CombatState.ATTACKING
                and frame.timestamp - self._engagement_start >= self._config.engagement_timeout_seconds
            ):
                if self._episodic:
                    self._combat_timeouts += 1
                    self._pending.clear()
                    self._last_sustain_frame_id = None
                    self._enter_idle(frame.timestamp)
                    self._last_episode_result = "timeout"
                else:
                    self._terminate("combat_timeout")
                return
            if self._combat_state == CombatState.ATTACKING and not state.enemy_engaged:
                self._static_stall_start_timestamp = None
                self._combat_state = CombatState.KILL_VERIFY
                self._verify_start = frame.frame_id
            if self._combat_state == CombatState.KILL_VERIFY:
                if state.enemy_engaged:
                    self._combat_state = CombatState.ATTACKING
                elif state.enemy_engaged_frame_id is not None and state.enemy_engaged_frame_id - self._verify_start >= (
                    self._latency_frames + self._config.kill_verify_extra_ticks
                ):
                    self._engagements += 1
                    self._pending.clear()
                    self._last_sustain_frame_id = None
                    self._enter_idle(frame.timestamp)
                    if self._episodic:
                        self._last_episode_result = "cleared"
                    else:
                        maximum = self._config.max_engagements
                        if maximum is not None and self._engagements >= maximum:
                            self._terminate("max_engagements")

    def _record_stall(self, frame: StampedFrame, state: GameState, kind: Literal["bar", "far_dot", "static_dots"]) -> None:
        self._stalls += 1
        if kind == "bar":
            self._bar_stalls += 1
        elif kind == "far_dot":
            self._far_dot_stalls += 1
        else:
            self._static_stalls += 1
        dots = state.minimap_enemy_dots
        cluster = dots.nearest_cluster if dots is not None else None
        self._last_stall_bearing = (cluster.dx, cluster.dy) if cluster is not None else None
        self._last_stall_kind = kind
        self._pending.clear()
        self._last_sustain_frame_id = None
        self._last_aim_bearing = None
        self._enter_idle(frame.timestamp)
        self._last_episode_result = "stalled"

    def _enter_idle(self, timestamp: float) -> None:
        self._combat_state = CombatState.IDLE
        self._idle_start = timestamp

    def _terminate(self, reason: str) -> None:
        self._combat_state = CombatState.TERMINAL
        self._terminal_reason = reason
        self._pending.clear()

    def _action(self, frame: StampedFrame, name: str) -> Action:
        return Action(
            frame_id=frame.frame_id, timestamp=frame.timestamp,
            payload=dict(self._commands.get(name)()),
        )

    def _sustain_held(self, timestamp: float) -> bool:
        return (
            self._last_sustain_timestamp is not None
            and timestamp < self._last_sustain_timestamp + self._sustain_press_ms / 1000
        )

    def _check_sustain_safety(self, services: Mapping[str, Any]) -> None:
        fps = _capture_fps_from_services(services)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("capture fps must be finite and positive")
        sustain = self._loadout.sustain
        if sustain is None:
            return
        payload = self._commands.get(sustain.command)()
        durations = [value for key, value in payload.items() if key.endswith("_duration")]
        if (
            len(durations) != 1
            or isinstance(durations[0], bool)
            or not isinstance(durations[0], int)
            or durations[0] <= 0
        ):
            raise ValueError(f"sustain command '{sustain.command}' must have one positive integer press duration")
        duration_ms = durations[0]
        self._sustain_press_ms = duration_ms
        if sustain.hold_behaviour == "aim" and self._config.aim_move_duration_ms >= duration_ms:
            raise ValueError(
                f"aim_move_duration_ms {self._config.aim_move_duration_ms} must be shorter than "
                f"the sustain press duration {duration_ms}"
            )
        refresh_ms = sustain.refresh_ticks / fps * 1000.0
        if refresh_ms > duration_ms * 0.5:
            raise ValueError(
                f"sustain refresh period {refresh_ms:g} ms must be <= half "
                f"the press duration {duration_ms:g} ms"
            )
