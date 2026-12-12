from __future__ import annotations

from enum import Enum
from typing import Any, Callable, Mapping

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.processors.map_favors import ReadFavorsSkill
from d4_bot.processors.town_teleport import TeleportToTownSkill
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from d4_bot.town_config import TownConfig
from d4_bot.turnin_config import TurnInConfig
from d4_bot.turnin_reward import choose_row, next_reward_action, steps_to_row
from d4_bot.turnin_walk import WalkState, next_walk_action


class TurnInState(str, Enum):
    TELEPORT = "teleport"
    MOUNT = "mount"
    WALK = "walk"
    INTERACT = "interact"
    REWARD = "reward"
    VERIFY = "verify"
    TERMINAL = "terminal"


class TurnInSkill:
    def __init__(
        self, commands: CommandRegistry, config: TurnInConfig, town_config: TownConfig,
        survival: SurvivalReflex, latency_frames: int, loop_margin_frames: int = 0,
        reset_crow: Callable[[], None] | None = None,
    ) -> None:
        if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
            raise ValueError("latency_frames must be a non-negative integer")
        config.validate_commands(commands)
        self._commands = commands
        self._config = config
        self._survival = survival
        self._latency = latency_frames
        if type(loop_margin_frames) is not int or loop_margin_frames < 0:
            raise ValueError("loop_margin_frames must be a non-negative integer")
        self._loop_margin = loop_margin_frames
        self._reset_crow = reset_crow
        self._teleport = TeleportToTownSkill(commands, town_config, survival, latency_frames)
        self._verify = (
            ReadFavorsSkill(commands, config.map_config, survival, latency_frames)
            if config.favors_check and config.map_config is not None else None
        )
        self._state = TurnInState.TELEPORT
        self._outcome: str | None = None
        self._reason: str | None = None
        self.verify_note: str | None = None
        self._start: float | None = None
        self._phase_start: float | None = None
        self._reward_start: float | None = None
        self._accept_start: float | None = None
        self._walk = WalkState()
        self._mount_press_frame_id: int | None = None
        self._mount_press_timestamp: float | None = None
        self._mount_retries = 0
        self._neutral_frame_id: int | None = None
        self._interact_frame_id: int | None = None
        self._last_press_frame_id: int | None = None
        self._accept_sent = False

    @property
    def state(self) -> TurnInState:
        return self._state

    @property
    def outcome(self) -> str | None:
        return self._outcome

    @property
    def reason(self) -> str | None:
        return self._reason

    @property
    def creep_step_count(self) -> int:
        return self._walk.creep_step_count

    def _finish(self, outcome: str) -> None:
        self._reason = self._state.value
        self._outcome = outcome
        self._state = TurnInState.TERMINAL

    def character_dead(self) -> None:
        if self._outcome is None:
            self._finish("character_dead")

    def _action(self, frame: StampedFrame, command: str) -> Action:
        return Action(frame.frame_id, frame.timestamp, dict(self._commands.get(command)()))

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self._outcome is not None:
            return None
        if self._start is None:
            self._start = frame.timestamp
        if frame.timestamp - self._start >= self._config.session_max_seconds:
            walking = self._state == TurnInState.WALK and self._walk.phase in ("walk", "creep")
            self._finish("timeout")
            if walking:
                return Action(frame.frame_id, frame.timestamp, {
                    "move_x": 0, "move_y": 0, "move_duration": self._config.walk.neutral_duration_ms,
                })
            return None

        if self._state == TurnInState.TELEPORT:
            action = self._teleport.step(frame, state, services)
            if self._teleport.outcome == "in_town":
                if self._config.mount.enabled and not state.mounted:
                    self._state = TurnInState.MOUNT
                    self._mount_press_frame_id = frame.frame_id
                    self._mount_press_timestamp = frame.timestamp
                    return self._action(frame, self._config.mount.command)
                self._state = TurnInState.WALK
                if self._reset_crow is not None:
                    self._reset_crow()
                self._walk = WalkState(arrival_start_timestamp=frame.timestamp, arrival_start_frame_id=frame.frame_id)
            elif self._teleport.outcome is not None:
                self._finish("teleport_failed")
            return action

        if self._state == TurnInState.MOUNT:
            assert self._mount_press_frame_id is not None and self._mount_press_timestamp is not None
            elapsed = frame.timestamp - self._mount_press_timestamp
            read_id = state.screen_mode_frame_id
            fresh = (read_id is not None
                     and self._mount_press_frame_id + self._latency <= read_id <= frame.frame_id)
            if state.mounted and fresh and elapsed <= self._config.mount.confirm_seconds + 1e-9:
                self._state = TurnInState.WALK
                if self._reset_crow is not None:
                    self._reset_crow()
                self._walk = WalkState(arrival_start_timestamp=frame.timestamp, arrival_start_frame_id=frame.frame_id)
            elif elapsed >= self._config.mount.confirm_seconds - 1e-9:
                if (not state.mounted and state.screen_mode == "IN_WORLD" and fresh
                        and self._mount_retries < self._config.mount.retry_presses):
                    self._mount_retries += 1
                    self._mount_press_frame_id = frame.frame_id
                    self._mount_press_timestamp = frame.timestamp
                    return self._action(frame, self._config.mount.command)
                self._finish("mount_failed")
            return None

        if self._state == TurnInState.WALK:
            action, self._walk = next_walk_action(state, self._walk, self._config.walk, self._latency, self._loop_margin)
            if isinstance(action, Action):
                if self._walk.phase == "arrived":
                    self._neutral_frame_id = frame.frame_id
                    self._phase_start = frame.timestamp
                return action
            if action == "not_found":
                self._finish("prompt_not_found")
            elif action == "creep_exhausted":
                self._finish("crow_not_reached")
            elif action in ("crow_icon_missing", "icon_lost", "walk_blocked"):
                self._finish(action)
            elif action == "arrived":
                self._state = TurnInState.INTERACT
            return None

        if self._state == TurnInState.INTERACT:
            assert self._phase_start is not None and self._neutral_frame_id is not None
            elapsed = frame.timestamp - self._phase_start
            if self._interact_frame_id is None:
                label, read_id = state.interact_label, state.interact_label_frame_id
                if (elapsed <= self._config.interact_wait_seconds and label is not None and label.present
                        and read_id is not None and read_id == label.frame_id
                        and self._neutral_frame_id + self._latency <= read_id <= frame.frame_id):
                    self._interact_frame_id = frame.frame_id
                    self._phase_start = frame.timestamp
                    self._survival.expect_absence_until(
                        frame.timestamp + self._config.dialog_open_seconds + self._config.reward_total_seconds,
                    )
                    return self._action(frame, "press_a")
                if elapsed >= self._config.interact_wait_seconds:
                    self._finish("prompt_not_found")
                return None
            dialog, read_id = state.reward_dialog, state.reward_dialog_frame_id
            if (elapsed <= self._config.dialog_open_seconds and dialog is not None and dialog.present
                    and read_id is not None and read_id == dialog.frame_id
                    and self._interact_frame_id + self._latency <= read_id <= frame.frame_id):
                self._state = TurnInState.REWARD
                self._reward_start = frame.timestamp
                self._last_press_frame_id = self._interact_frame_id
                return None
            if elapsed >= self._config.dialog_open_seconds:
                self._finish("reward_dialog_missing")
            return None

        if self._state == TurnInState.REWARD:
            assert self._reward_start is not None and self._last_press_frame_id is not None
            total = frame.timestamp - self._reward_start
            if total > self._config.reward_total_seconds or (
                self._accept_start is not None and frame.timestamp - self._accept_start > self._config.close_wait_seconds
            ):
                self._finish("reward_not_accepted")
                return None
            dialog = state.reward_dialog
            if not self._accept_sent or (dialog is not None and not dialog.present):
                result = next_reward_action(state, self._latency, self._last_press_frame_id, commands=self._commands)
                if result == "done":
                    if not self._accept_sent:
                        self._finish("reward_not_accepted")
                    elif self._verify is None:
                        self._survival.clear_expected_absence()
                        self._finish("turnin_done")
                    else:
                        self._survival.clear_expected_absence()
                        self._state = TurnInState.VERIFY
                    return None
                if isinstance(result, Action) and not self._accept_sent:
                    assert dialog is not None and dialog.highlighted_row is not None
                    steps = steps_to_row(dialog.highlighted_row, choose_row(dialog.rows), len(dialog.rows))
                    self._last_press_frame_id = frame.frame_id
                    if steps == 0:
                        self._accept_sent = True
                        self._accept_start = frame.timestamp
                    return result
            if total >= self._config.reward_total_seconds or (
                self._accept_start is not None and frame.timestamp - self._accept_start >= self._config.close_wait_seconds
            ):
                self._finish("reward_not_accepted")
            return None

        if self._state == TurnInState.VERIFY:
            assert self._verify is not None
            action = self._verify.step(frame, state, services)
            if self._verify.outcome is not None:
                if self._verify.outcome == "favors_read" and self._verify.favors is not None:
                    self._finish("turnin_done" if self._verify.favors <= self._config.favors_max_after
                                 else "reward_not_accepted")
                else:
                    self.verify_note = "verify_unavailable"
                    self._finish("turnin_done")
            return action
        raise RuntimeError(f"unexpected turnin state: {self._state}")
