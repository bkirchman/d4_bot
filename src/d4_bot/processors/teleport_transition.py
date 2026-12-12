from __future__ import annotations

from enum import Enum
import math
from typing import Callable

from framework.interfaces import StampedFrame

from d4_bot.state import GameState


class TeleportTransitionState(str, Enum):
    WAIT_WORLD = "wait_world"
    CASTING = "casting"
    LOADING = "loading"
    CONFIRMING = "confirming"
    TERMINAL = "terminal"


class TeleportTransition:
    def __init__(
        self, *, input_frame_id: int, input_timestamp: float, latency_frames: int,
        loop_margin_frames: int, cast_timeout_seconds: float, arrive_timeout_seconds: float,
        confirm_timeout_seconds: float, confirm_reads: int,
        arrival_predicate: Callable[[GameState], bool], wait_world: bool = False,
        read_frame: Callable[[GameState], int | None] | None = None,
        reset_confirmation: Callable[[GameState], bool] | None = None,
    ) -> None:
        for name, value in (("input_frame_id", input_frame_id), ("latency_frames", latency_frames),
                            ("loop_margin_frames", loop_margin_frames)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if isinstance(confirm_reads, bool) or not isinstance(confirm_reads, int) or confirm_reads < 1:
            raise ValueError("confirm_reads must be a positive integer")
        for name, value in (("cast_timeout_seconds", cast_timeout_seconds),
                            ("arrive_timeout_seconds", arrive_timeout_seconds),
                            ("confirm_timeout_seconds", confirm_timeout_seconds)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(input_timestamp):
            raise ValueError("input_timestamp must be finite")
        self.state = TeleportTransitionState.WAIT_WORLD if wait_world else TeleportTransitionState.CASTING
        self.outcome: str | None = None
        self._fresh_from = input_frame_id + latency_frames + loop_margin_frames
        self._timestamp = input_timestamp
        self._cast_timeout = cast_timeout_seconds
        self._arrive_timeout = arrive_timeout_seconds
        self._confirm_timeout = confirm_timeout_seconds
        self._confirm_reads = confirm_reads
        self._predicate = arrival_predicate
        self._read_frame = read_frame or (lambda state: state.frame_id)
        self._reset_confirmation = reset_confirmation or (lambda state: state.screen_mode != "IN_WORLD" or state.mounted)
        self._arrival_frame = -1
        self._last_read = -1
        self._agreeing = 0

    def _finish(self, outcome: str) -> None:
        self.outcome = outcome
        self.state = TeleportTransitionState.TERMINAL

    def step(self, frame: StampedFrame, state: GameState) -> None:
        if self.outcome is not None:
            return
        if frame.frame_id < self._fresh_from:
            return
        elapsed = frame.timestamp - self._timestamp
        fresh = True
        if state.screen_mode_frame_id is not None:
            fresh = fresh and state.screen_mode_frame_id >= self._fresh_from
        if self.state == TeleportTransitionState.WAIT_WORLD:
            if fresh and state.screen_mode == "IN_WORLD" and elapsed <= self._cast_timeout:
                self.state = TeleportTransitionState.CASTING
                self._timestamp = frame.timestamp
            elif elapsed >= self._cast_timeout:
                self._finish("cast_interrupted")
            return
        if self.state == TeleportTransitionState.CASTING:
            if fresh and state.screen_mode != "IN_WORLD" and elapsed <= self._cast_timeout:
                self.state = TeleportTransitionState.LOADING
                self._timestamp = frame.timestamp
            elif elapsed >= self._cast_timeout:
                self._finish("cast_interrupted")
            return
        if self.state == TeleportTransitionState.LOADING:
            if fresh and state.screen_mode == "IN_WORLD" and elapsed <= self._arrive_timeout:
                self.state = TeleportTransitionState.CONFIRMING
                self._timestamp = frame.timestamp
                self._arrival_frame = frame.frame_id
                elapsed = 0
            elif elapsed >= self._arrive_timeout:
                self._finish("arrival_timeout")
                return
            else:
                return
        if self.state == TeleportTransitionState.CONFIRMING:
            if self._reset_confirmation(state):
                self._agreeing = 0
            read = self._read_frame(state)
            if (fresh and read is not None and read >= self._arrival_frame and read > self._last_read
                    and elapsed <= self._confirm_timeout):
                self._last_read = read
                self._agreeing = self._agreeing + 1 if self._predicate(state) else 0
                if self._agreeing >= self._confirm_reads:
                    self._finish("arrived")
                    return
            if elapsed >= self._confirm_timeout:
                self._finish("not_arrived")
