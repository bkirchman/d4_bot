from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.recovery import RecoveryDirective, StuckMonitor
from d4_bot.state import GameState


PRE_EFFECT_SETTLING_TICKS = 2
CADENCE_TOLERANCE_MS = 1e-3


def validate_steering_config(
    commands: CommandRegistry, config: Mapping[str, Any], *, stage: str | None = None,
) -> None:
    if stage is None:
        for part in ("stick", "recovery", "timing", "direction", "payload"):
            validate_steering_config(commands, config, stage=part)
        return
    if stage == "stick":
        if int(config["stick_magnitude"]) <= 0:
            raise ValueError("navigation config stick_magnitude must be positive")
    if stage == "timing":
        interval = int(config["emission_interval_ms"])
        duration = int(config["burst_duration_ms"])
        if interval <= 0:
            raise ValueError("navigation config emission_interval_ms must be positive")
        if duration <= 0:
            raise ValueError("navigation config burst_duration_ms must be positive")
        if interval >= duration:
            raise ValueError("navigation config emission_interval_ms must be less than burst_duration_ms so bursts overlap")
    if stage == "recovery":
        window = int(config["stuck_window_ticks"])
        quiet = float(config["stuck_quiet_fraction"])
        budget = int(config["stuck_event_budget"])
        reverse = int(config["recovery_reverse_ticks"])
        count = int(config["recovery_interact_press_count"])
        interval = int(config["recovery_interact_press_interval_ticks"])
        offset = float(config["recovery_reapproach_offset_degrees"])
        ticks = int(config["recovery_reapproach_ticks"])
        if window <= 0:
            raise ValueError("navigation config stuck_window_ticks must be a positive integer")
        if quiet <= 0.0 or quiet > 1.0:
            raise ValueError("navigation config stuck_quiet_fraction must be greater than 0.0 and at most 1.0")
        if budget <= 0:
            raise ValueError("navigation config stuck_event_budget must be a positive integer")
        if reverse <= 0:
            raise ValueError("navigation config recovery_reverse_ticks must be a positive integer")
        if count <= 0:
            raise ValueError("navigation config recovery_interact_press_count must be a positive integer")
        if interval <= 0:
            raise ValueError("navigation config recovery_interact_press_interval_ticks must be a positive integer")
        if offset <= 0.0 or offset >= 90.0:
            raise ValueError("navigation config recovery_reapproach_offset_degrees must be greater than 0 and less than 90")
        offsets = config.get("recovery_reapproach_offsets_degrees")
        if offsets is not None and (not isinstance(offsets, list) or not offsets or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < abs(v) < 180
            for v in offsets
        )):
            raise ValueError("navigation config recovery_reapproach_offsets_degrees must contain nonzero angles below 180")
        if ticks <= 0:
            raise ValueError("navigation config recovery_reapproach_ticks must be a positive integer")
        if (count - 1) * interval > reverse:
            raise ValueError(
                "navigation config recovery interact schedule exceeds reverse duration "
                f"(recovery_interact_press_count={count}, recovery_interact_press_interval_ticks={interval}, "
                f"recovery_reverse_ticks={reverse})"
            )
    if stage == "direction":
        change = float(config["significant_direction_change_degrees"])
        if change <= 0:
            raise ValueError("navigation config significant_direction_change_degrees must be positive")
        if change > 180:
            raise ValueError("navigation config significant_direction_change_degrees must be <= 180.0")
    if stage == "payload":
        name = str(config["steering_command"])
        steering_command_factory = commands.get(name)
        press_b_command_factory = commands.get("press_b")
        steering_payload = dict(steering_command_factory())
        if "move_duration" not in steering_payload:
            raise ValueError(f"steering command '{name}' must include move_duration in payload")
        steering_duration_ms = int(steering_payload["move_duration"])
        if steering_duration_ms <= 0:
            raise ValueError("steering move_duration must be positive")
        burst_duration_ms = int(config["burst_duration_ms"])
        if steering_duration_ms != burst_duration_ms:
            raise ValueError(
                "navigation config burst_duration_ms must match steering command move_duration "
                f"(burst_duration_ms={burst_duration_ms}, move_duration={steering_duration_ms})"
            )
        press_b_payload = dict(press_b_command_factory())
        if not any(key.startswith("button_") for key in press_b_payload):
            raise ValueError("press_b command payload must include a button_* field")
        if not any(key.startswith("button_") and key.endswith("_duration") for key in press_b_payload):
            raise ValueError("press_b command payload must include a button_*_duration field")


@dataclass(frozen=True, slots=True)
class SteeringVector:
    x: float
    y: float


@dataclass(slots=True)
class ActiveRecoveryRung:
    directive: RecoveryDirective
    started_frame_id: int
    duration_ticks: int
    base_bearing: SteeringVector | None
    reapproach_left: bool
    press_schedule_ticks: tuple[int, ...]
    emitted_press_offsets: set[int] = field(default_factory=set)
    reapproach_offset_degrees: float | None = None


class SteeringDriver:
    def __init__(
        self, commands: CommandRegistry, latency_frames: int, config: Mapping[str, Any],
        stuck_monitor: StuckMonitor,
    ) -> None:
        self._latency_frames = latency_frames
        self._stuck_monitor = stuck_monitor
        self._timed_stuck = config.get("stuck_window_seconds") is not None
        self._last_input_frame_id: int | None = None
        self._steering_command_name = str(config["steering_command"])
        self._steering_command_factory = commands.get(self._steering_command_name)
        self._press_b_command_factory = commands.get("press_b")
        self._stick_magnitude = int(config["stick_magnitude"])
        self._emission_interval_ms = int(config["emission_interval_ms"])
        self._significant_direction_change_degrees = float(config["significant_direction_change_degrees"])
        self._recovery_reverse_ticks = int(config["recovery_reverse_ticks"])
        self._recovery_reapproach_ticks = int(config["recovery_reapproach_ticks"])
        self._recovery_reapproach_offset_degrees = float(config["recovery_reapproach_offset_degrees"])
        self._reapproach_offsets = config.get("recovery_reapproach_offsets_degrees")
        self._reapproach_index = 0
        self.last_significant_change_frame_id: int | None = None
        self.last_burst_frame_id: int | None = None
        self.last_emission_attempt_frame_id: int | None = None
        self.last_emission_attempt_timestamp: float | None = None
        self._last_cadence_frame_timestamp: float | None = None
        self.previous_burst_direction: SteeringVector | None = None
        self.last_emission_sig_change = False
        self.last_emission_stale_reuse = False
        self.last_skip_emission_frame_id: int | None = None
        self.last_skip_emission_stale_ticks: int | None = None
        self.active_recovery: ActiveRecoveryRung | None = None
        self.last_recovery_rung_frame_id: int | None = None
        self.reapproach_left_next = True

    def reset_transient(self) -> None:
        self.active_recovery = None
        self._stuck_monitor.reset_window()
        self.previous_burst_direction = None
        self.last_emission_attempt_frame_id = None
        self.last_emission_attempt_timestamp = None
        self._last_cadence_frame_timestamp = None

    def in_pre_effect_window(self, frame_id: int) -> bool:
        # TODO: latency ticks represent different elapsed times at different capture frame rates.
        if self.last_significant_change_frame_id is None:
            return False
        return frame_id < self.last_significant_change_frame_id + self._latency_frames + PRE_EFFECT_SETTLING_TICKS

    def direction_stale_after_frame_id(self) -> int | None:
        if self.last_significant_change_frame_id is None:
            return None
        return self.last_significant_change_frame_id + self._latency_frames

    def emit_on_cadence(
        self, frame: StampedFrame, services: Mapping[str, Any],
        resolve_direction: Callable[[], tuple[SteeringVector | None, bool, int, bool]],
    ) -> Action | None:
        self.last_emission_sig_change = False
        self.last_emission_stale_reuse = False
        timestamp = frame.timestamp
        valid_timestamp = isinstance(timestamp, (int, float)) and math.isfinite(timestamp)
        previous_frame_timestamp = self._last_cadence_frame_timestamp
        self._last_cadence_frame_timestamp = timestamp if valid_timestamp else None
        if self.last_emission_attempt_frame_id is not None:
            previous_timestamp = self.last_emission_attempt_timestamp
            if (
                valid_timestamp
                and previous_timestamp is not None and math.isfinite(previous_timestamp)
                and timestamp >= previous_timestamp
                and (previous_frame_timestamp is None or timestamp >= previous_frame_timestamp)
            ):
                elapsed_ms = (timestamp - previous_timestamp) * 1000.0
            else:
                fps = _capture_fps_from_services(services)
                elapsed_ms = (frame.frame_id - self.last_emission_attempt_frame_id) * (1000.0 / fps)
            if elapsed_ms + CADENCE_TOLERANCE_MS < self._emission_interval_ms:
                return None
        self.last_emission_attempt_frame_id = frame.frame_id
        self.last_emission_attempt_timestamp = timestamp if isinstance(timestamp, (int, float)) else None
        steering, stale_reuse, stale_ticks, stale_exhausted = resolve_direction()
        if steering is None:
            if stale_exhausted:
                self.last_skip_emission_frame_id = frame.frame_id
                self.last_skip_emission_stale_ticks = stale_ticks
            return None
        return self._emit_steering_action(frame, steering, stale_reuse)

    def _emit_steering_action(self, frame: StampedFrame, steering: SteeringVector, stale_reuse: bool) -> Action:
        payload = dict(self._steering_command_factory())
        if "move_duration" not in payload:
            raise ValueError(f"steering command '{self._steering_command_name}' must include move_duration in payload")
        duration_ms = int(payload["move_duration"])
        if duration_ms <= 0:
            raise ValueError("steering move_duration must be positive")
        payload["move_x"] = _clamp(int(round(steering.x * self._stick_magnitude)), -self._stick_magnitude, self._stick_magnitude)
        payload["move_y"] = _clamp(int(round(steering.y * self._stick_magnitude)), -self._stick_magnitude, self._stick_magnitude)
        sig_change = self.previous_burst_direction is None or (
            _angle_difference_degrees(self.previous_burst_direction, steering) > self._significant_direction_change_degrees
        )
        action = Action(frame_id=frame.frame_id, timestamp=frame.timestamp, payload=payload)
        self.last_burst_frame_id = frame.frame_id
        self._last_input_frame_id = frame.frame_id
        self.last_emission_sig_change = sig_change
        self.last_emission_stale_reuse = stale_reuse
        self.last_skip_emission_frame_id = None
        self.last_skip_emission_stale_ticks = None
        self.previous_burst_direction = steering
        if sig_change:
            self.last_significant_change_frame_id = frame.frame_id
        return action

    def tick_recovery(
        self, frame: StampedFrame, state: GameState, resolve_bearing: Callable[[], SteeringVector | None],
        *, guide_visible: bool | None = None,
    ) -> tuple[Action | None, str | None, bool, bool]:
        if self.active_recovery is not None:
            action, finished = self._tick_active_recovery(frame)
            return action, None, False, finished
        pre_effect_elapsed = not self.in_pre_effect_window(frame.frame_id)
        if self._timed_stuck and self._last_input_frame_id is not None:
            pre_effect_elapsed = pre_effect_elapsed and frame.frame_id >= self._last_input_frame_id + self._latency_frames
        if guide_visible is None:
            directive = self._stuck_monitor.update(state, pre_effect_elapsed=pre_effect_elapsed)
        else:
            directive = self._stuck_monitor.update(
                state, pre_effect_elapsed=pre_effect_elapsed, guide_visible=guide_visible,
            )
        if directive is None:
            return None, None, False, False
        if directive.terminal_status is not None:
            return None, directive.terminal_status, False, False
        execution = self._build_recovery_execution(frame, directive, resolve_bearing)
        if execution is None:
            return None, None, False, False
        self.last_recovery_rung_frame_id = frame.frame_id
        self.active_recovery = execution
        action, finished = self._tick_active_recovery(frame)
        return action, None, True, finished

    def _build_recovery_execution(
        self, frame: StampedFrame, directive: RecoveryDirective,
        resolve_bearing: Callable[[], SteeringVector | None],
    ) -> ActiveRecoveryRung | None:
        press_schedule = tuple(int(value) for value in directive.parameters.get("press_schedule_ticks", ()))
        if directive.rung == 1:
            return ActiveRecoveryRung(directive, frame.frame_id, 1, None, True, press_schedule)
        bearing = resolve_bearing()
        if bearing is None:
            return None
        if directive.rung == 2:
            return ActiveRecoveryRung(directive, frame.frame_id, self._recovery_reverse_ticks, bearing, True, press_schedule)
        if directive.rung == 3:
            reapproach_left = self.reapproach_left_next
            self.reapproach_left_next = not self.reapproach_left_next
            execution = ActiveRecoveryRung(
                directive, frame.frame_id, self._recovery_reverse_ticks + self._recovery_reapproach_ticks,
                bearing, reapproach_left, (),
            )
            if self._reapproach_offsets is not None:
                execution.reapproach_offset_degrees = self._reapproach_offsets[self._reapproach_index % len(self._reapproach_offsets)]
                self._reapproach_index += 1
            return execution
        return None

    def _tick_active_recovery(self, frame: StampedFrame) -> tuple[Action | None, bool]:
        active = self.active_recovery
        if active is None:
            return None, False
        elapsed_ticks = frame.frame_id - active.started_frame_id
        if elapsed_ticks >= active.duration_ticks:
            self.active_recovery = None
            return None, True
        press_now = elapsed_ticks in active.press_schedule_ticks and elapsed_ticks not in active.emitted_press_offsets
        movement_vector = self._recovery_movement_vector(active, elapsed_ticks)
        action = self._emit_recovery_action(frame, movement_vector, emit_press_b=press_now)
        if press_now:
            active.emitted_press_offsets.add(elapsed_ticks)
        return action, False

    def _recovery_movement_vector(self, active: ActiveRecoveryRung, elapsed_ticks: int) -> SteeringVector | None:
        if active.directive.rung == 1 or active.base_bearing is None:
            return None
        if active.directive.rung == 2:
            return SteeringVector(x=-active.base_bearing.x, y=-active.base_bearing.y)
        if active.directive.rung == 3:
            if elapsed_ticks < self._recovery_reverse_ticks:
                return SteeringVector(x=-active.base_bearing.x, y=-active.base_bearing.y)
            signed_offset = active.reapproach_offset_degrees
            if signed_offset is None:
                signed_offset = self._recovery_reapproach_offset_degrees if active.reapproach_left else -self._recovery_reapproach_offset_degrees
            return _rotate_vector(active.base_bearing, signed_offset)
        return None

    def _emit_recovery_action(
        self, frame: StampedFrame, movement_vector: SteeringVector | None, *, emit_press_b: bool,
    ) -> Action | None:
        payload: dict[str, Any] = {}
        if movement_vector is not None:
            steering_payload = dict(self._steering_command_factory())
            steering_payload["move_x"] = _clamp(
                int(round(movement_vector.x * self._stick_magnitude)), -self._stick_magnitude, self._stick_magnitude,
            )
            steering_payload["move_y"] = _clamp(
                int(round(movement_vector.y * self._stick_magnitude)), -self._stick_magnitude, self._stick_magnitude,
            )
            payload.update(steering_payload)
            self.last_burst_frame_id = frame.frame_id
        if emit_press_b:
            payload.update(dict(self._press_b_command_factory()))
        if not payload:
            return None
        self._last_input_frame_id = frame.frame_id
        return Action(frame_id=frame.frame_id, timestamp=frame.timestamp, payload=payload)


def _capture_fps_from_services(services: Mapping[str, Any]) -> float:
    capture = services.get("capture")
    fps = getattr(capture, "fps", None)
    if fps is None:
        raise ValueError("services['capture'].fps is required for steering duration tick conversion")
    return float(fps)


def _clamp(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def _angle_difference_degrees(previous: SteeringVector, current: SteeringVector) -> float:
    dot = (previous.x * current.x) + (previous.y * current.y)
    det = (previous.x * current.y) - (previous.y * current.x)
    angle = math.degrees(math.atan2(det, dot))
    return abs(angle)


def _rotate_vector(vector: SteeringVector, offset_degrees: float) -> SteeringVector:
    radians = math.radians(offset_degrees)
    cos_v = math.cos(radians)
    sin_v = math.sin(radians)
    rotated_x = (vector.x * cos_v) - (vector.y * sin_v)
    rotated_y = (vector.x * sin_v) + (vector.y * cos_v)
    magnitude = math.hypot(rotated_x, rotated_y)
    if magnitude <= 0.0:
        return vector
    return SteeringVector(x=rotated_x / magnitude, y=rotated_y / magnitude)
