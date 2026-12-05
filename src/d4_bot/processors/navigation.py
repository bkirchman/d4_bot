from __future__ import annotations

import math
from enum import Enum
from typing import Any, Callable, Mapping, Optional

from framework.contrib.content_loops import CommandRegistry
from framework.contrib.ml import Detection
from framework.interfaces import Action, FrameProcessor, StampedFrame

from d4_bot.navigation_config import validate_pin_homing_config
from d4_bot.recovery import StuckMonitor
from d4_bot.state import GameState, GameStateUpdater, StateDiff
from d4_bot.steering import (
    ActiveRecoveryRung, PRE_EFFECT_SETTLING_TICKS, SteeringDriver, SteeringVector,
    _angle_difference_degrees, _capture_fps_from_services, _clamp, _rotate_vector, validate_steering_config,
)


class NavigationState(str, Enum):
    STEERING = "steering"
    PRE_EFFECT = "pre_effect"
    STUCK_RECOVERY = "stuck_recovery"
    SEARCHING = "searching"
    ARRIVED = "arrived"


class NavigationProcessor(FrameProcessor):
    def __init__(
        self,
        updater: GameStateUpdater | None,
        state_differ: Callable[[GameState | None, GameState], StateDiff],
        commands: CommandRegistry,
        latency_frames: int,
        config: dict[str, Any],
    ) -> None:
        if latency_frames < 0:
            raise ValueError("latency_frames must be non-negative")

        self._updater = updater
        self._state_differ = state_differ
        self._latency_frames = latency_frames

        self._steering_command_name = str(_require_config_key(config, "steering_command"))
        self._stick_magnitude = int(_require_config_key(config, "stick_magnitude"))
        self._character_anchor_x = int(_require_config_key(config, "character_anchor_x"))
        self._character_anchor_y = int(_require_config_key(config, "character_anchor_y"))
        self._search_grace_ticks = int(_require_config_key(config, "search_grace_ticks"))
        self._arrival_confirm_ticks = int(_require_config_key(config, "arrival_confirm_ticks"))
        self._nav_arrow_only_arrival_backstop_ticks = int(
            _require_config_key(config, "nav_arrow_only_arrival_backstop_ticks")
        )
        self._stuck_window_ticks = int(_require_config_key(config, "stuck_window_ticks"))
        self._stuck_quiet_fraction = float(_require_config_key(config, "stuck_quiet_fraction"))
        self._stuck_event_budget = int(_require_config_key(config, "stuck_event_budget"))
        self._recovery_reverse_ticks = int(_require_config_key(config, "recovery_reverse_ticks"))
        self._recovery_interact_press_count = int(_require_config_key(config, "recovery_interact_press_count"))
        self._recovery_interact_press_interval_ticks = int(
            _require_config_key(config, "recovery_interact_press_interval_ticks")
        )
        self._recovery_reapproach_offset_degrees = float(
            _require_config_key(config, "recovery_reapproach_offset_degrees")
        )
        self._recovery_reapproach_ticks = int(_require_config_key(config, "recovery_reapproach_ticks"))
        self._emission_interval_ms = int(_require_config_key(config, "emission_interval_ms"))
        self._burst_duration_ms = int(_require_config_key(config, "burst_duration_ms"))
        self._significant_direction_change_degrees = float(
            _require_config_key(config, "significant_direction_change_degrees")
        )
        self._stale_direction_tolerance_ticks = int(_require_config_key(config, "stale_direction_tolerance_ticks"))
        self._target_class_name = config.get("target_class_name")
        validate_pin_homing_config(config)
        self._minimap_center_x = config["minimap_center_x"]
        self._minimap_center_y = config["minimap_center_y"]
        self._pin_homing_enabled = config["pin_homing_enabled"]
        self._pin_arrival_radius_px = config["pin_arrival_radius_px"]
        self._pin_arrival_confirm_ticks = config["pin_arrival_confirm_ticks"]
        self._pin_progress_min_px = config["pin_progress_min_px"]
        self._pin_progress_window_ticks = config["pin_progress_window_ticks"]

        validate_steering_config(commands, config, stage="stick")
        if self._character_anchor_x <= 0:
            raise ValueError("navigation config character_anchor_x must be a positive integer")
        if self._character_anchor_y <= 0:
            raise ValueError("navigation config character_anchor_y must be a positive integer")
        if self._search_grace_ticks <= 0:
            raise ValueError("navigation config search_grace_ticks must be positive")
        if self._arrival_confirm_ticks <= 0:
            raise ValueError("navigation config arrival_confirm_ticks must be positive")
        if self._nav_arrow_only_arrival_backstop_ticks <= 0:
            raise ValueError("navigation config nav_arrow_only_arrival_backstop_ticks must be positive")
        if self._nav_arrow_only_arrival_backstop_ticks <= self._arrival_confirm_ticks:
            raise ValueError(
                "navigation config nav_arrow_only_arrival_backstop_ticks must be greater than "
                "arrival_confirm_ticks "
                f"(nav_arrow_only_arrival_backstop_ticks={self._nav_arrow_only_arrival_backstop_ticks}, "
                f"arrival_confirm_ticks={self._arrival_confirm_ticks})"
            )
        validate_steering_config(commands, config, stage="recovery")
        validate_steering_config(commands, config, stage="timing")
        validate_steering_config(commands, config, stage="direction")
        # At 60 fps, 120 ticks is 2 seconds of dead reckoning; this ceiling guards against typos causing indefinite blind walking.
        if self._stale_direction_tolerance_ticks < 1 or self._stale_direction_tolerance_ticks > 120:
            raise ValueError("navigation config stale_direction_tolerance_ticks must be between 1 and 120")

        validate_steering_config(commands, config, stage="payload")

        self._stuck_monitor = StuckMonitor(
            latency_frames=latency_frames,
            config=config,
            recovery_reverse_ticks=self._recovery_reverse_ticks,
            recovery_interact_press_count=self._recovery_interact_press_count,
            recovery_interact_press_interval_ticks=self._recovery_interact_press_interval_ticks,
        )
        self._steering_driver = SteeringDriver(commands, latency_frames, config, self._stuck_monitor)

        self._state = NavigationState.STEERING
        self._terminal_status: str | None = None
        self._suspended = False
        self._prev_state: GameState | None = None

        self._search_started_frame_id: int | None = None
        self._nav_lost_started_frame_id: int | None = None

        self._last_known_good_direction: SteeringVector | None = None
        self._last_known_good_direction_frame_id: int | None = None
        self._last_non_stale_detection_observed_frame_id: int | None = None

        self._stale_ticks_since_non_stale_detection = 0
        self._both_lost_ticks: int = 0
        self._nav_arrow_lost_ticks: int = 0
        self._target_acquired: bool = False
        self._arrival_via_backstop: bool = False
        self._arrival_reason: str | None = None
        self._pin_near_ticks = 0
        self._pin_homing_emitted_frame_id: int | None = None
        self._pin_progress_start_frame_id: int | None = None
        self._pin_progress_start_distance: float | None = None
        self._selected_pin_direction = False

    @property
    def nav_state(self) -> NavigationState:
        return self._state

    @property
    def terminal_status(self) -> str | None:
        return self._terminal_status

    @property
    def last_burst_frame_id(self) -> int | None:
        return self._steering_driver.last_burst_frame_id

    @property
    def nav_guide_lost_frame_id(self) -> int | None:
        return self._nav_lost_started_frame_id

    @property
    def last_significant_change_frame_id(self) -> int | None:
        return self._steering_driver.last_significant_change_frame_id

    @property
    def stale_ticks_since_non_stale_detection(self) -> int:
        return self._stale_ticks_since_non_stale_detection

    @property
    def last_emission_sig_change(self) -> bool:
        return self._steering_driver.last_emission_sig_change

    @property
    def last_emission_stale_reuse(self) -> bool:
        return self._steering_driver.last_emission_stale_reuse

    @property
    def last_skip_emission_frame_id(self) -> int | None:
        return self._steering_driver.last_skip_emission_frame_id

    @property
    def last_skip_emission_stale_ticks(self) -> int | None:
        return self._steering_driver.last_skip_emission_stale_ticks

    @property
    def both_lost_ticks(self) -> int:
        return self._both_lost_ticks

    @property
    def nav_arrow_lost_ticks(self) -> int:
        return self._nav_arrow_lost_ticks

    @property
    def target_acquired(self) -> bool:
        return self._target_acquired

    @property
    def arrival_via_backstop(self) -> bool:
        return self._arrival_via_backstop

    @property
    def arrival_reason(self) -> str | None:
        return self._arrival_reason

    @property
    def active_recovery_rung(self) -> int | None:
        if self._steering_driver.active_recovery is None:
            return None
        return self._steering_driver.active_recovery.directive.rung

    @property
    def stuck_event_count(self) -> int:
        return self._stuck_monitor.stuck_event_count

    @property
    def last_recovery_rung_frame_id(self) -> int | None:
        return self._steering_driver.last_recovery_rung_frame_id

    @property
    def _reapproach_left_next(self) -> bool:
        return self._steering_driver.reapproach_left_next

    @property
    def latest_state(self) -> GameState | None:
        return self._prev_state

    @property
    def status(self) -> str:
        return self._terminal_status or "running"

    @property
    def is_terminal(self) -> bool:
        return self._terminal_status is not None

    @property
    def is_suspended(self) -> bool:
        """Whether navigation is paused pending an explicit resume."""
        return self._suspended

    def suspend(self) -> None:
        """Pause navigation without changing its state; terminal processors are unchanged."""
        if self._suspended or self.is_terminal:
            return
        self._suspended = True

    def resume(self) -> None:
        """Resume with fresh transient state, preserving run-wide outcomes and latency history."""
        if not self._suspended:
            return
        self._suspended = False
        self._steering_driver.reset_transient()
        if not self.is_terminal:
            self._state = NavigationState.STEERING
        self._last_known_good_direction = None
        self._last_known_good_direction_frame_id = None
        self._search_started_frame_id = None
        self._nav_lost_started_frame_id = None
        self._both_lost_ticks = 0
        self._nav_arrow_lost_ticks = 0
        self._pin_near_ticks = 0
        self._reset_pin_progress()
        self._prev_state = None
        self._last_non_stale_detection_observed_frame_id = None
        self._stale_ticks_since_non_stale_detection = 0

    def process(
        self,
        frame: StampedFrame,
        services: Mapping[str, Any],
    ) -> Optional[Action]:
        if self.is_terminal:
            return None

        if self._updater is None:
            raise RuntimeError("process() requires an updater; use step() when the caller owns the GameStateUpdater")
        state = self._updater.update(frame)
        return self.step(frame, state, services)

    def step(
        self,
        frame: StampedFrame,
        state: GameState,
        services: Mapping[str, Any],
    ) -> Optional[Action]:
        if self._suspended:
            raise RuntimeError(
                "NavigationProcessor.step() called while suspended; call resume() first"
            )
        if self.is_terminal:
            return None

        self._state_differ(self._prev_state, state)
        self._prev_state = state
        self._update_stale_ticks_metric(frame.frame_id, state)

        # F-NAV-1 arrival requires consecutive lost-guide ticks; any visible guide clears streak.
        if state.nav_arrows:
            self._nav_lost_started_frame_id = None

        self._update_arrival_counters(state)

        if self._state is NavigationState.ARRIVED:
            return None

        if (not self._steering_driver.in_pre_effect_window(frame.frame_id)) and self._target_acquired:
            if self._try_arrival(state):
                return None

        pin_available = self._pin_homing_enabled and self._pin_distance(state) is not None
        recovery_kwargs = {"guide_visible": True} if pin_available and not state.nav_arrows else {}
        recovery_action, terminal_status, recovery_started, recovery_finished = self._steering_driver.tick_recovery(
            frame, state, lambda: self._resolve_recovery_bearing(frame, state), **recovery_kwargs,
        )
        if terminal_status is not None:
            self._terminal_status = terminal_status
        if recovery_started:
            self._state = NavigationState.STUCK_RECOVERY
            self._reset_pin_progress()
        if recovery_finished and not self.is_terminal:
            self._state = NavigationState.STEERING
        if recovery_action is not None:
            return recovery_action
        if self.is_terminal:
            return None
        if self._steering_driver.active_recovery is not None:
            return None

        if self._update_pin_progress(frame, state):
            return None

        if self._state is NavigationState.SEARCHING:
            if not pin_available:
                return self._tick_searching(frame, state)
            self._state = NavigationState.STEERING
            self._search_started_frame_id = None

        self._selected_pin_direction = False
        action = self._steering_driver.emit_on_cadence(
            frame, services, lambda: self._select_direction_for_emission(frame, state),
        )
        if action is not None and self._selected_pin_direction and self._pin_homing_emitted_frame_id is None:
            self._pin_homing_emitted_frame_id = frame.frame_id

        if self._steering_driver.in_pre_effect_window(frame.frame_id):
            self._state = NavigationState.PRE_EFFECT
            return action

        if self._state is NavigationState.PRE_EFFECT:
            self._state = NavigationState.STEERING

        # STEERING no-arrows decision (outside PRE_EFFECT): arrival path vs searching path.
        if not state.nav_arrows and self._stale_tolerance_exhausted(frame.frame_id) and not pin_available:
            return self._handle_missing_nav_guide(frame)

        return action

    def _tick_searching(self, frame: StampedFrame, state: GameState) -> Optional[Action]:
        if state.nav_arrows:
            self._state = NavigationState.STEERING
            self._search_started_frame_id = None
            self._nav_lost_started_frame_id = None
            self._both_lost_ticks = 0
            self._nav_arrow_lost_ticks = 0
            return None

        if self._search_started_frame_id is None:
            self._search_started_frame_id = frame.frame_id
            return None

        # Keep searching alive after target acquisition so the nav-arrow-only backstop
        # can fire. With search_grace_ticks=24 and backstop=300, unsuppressed guide_lost
        # would terminate 276 ticks before the backstop and make it dead code.
        if (
            self._target_acquired
            and self._nav_arrow_lost_ticks < self._nav_arrow_only_arrival_backstop_ticks
        ):
            return None

        if (frame.frame_id - self._search_started_frame_id) >= self._search_grace_ticks:
            self._terminal_status = "guide_lost"

        return None

    def _handle_missing_nav_guide(self, frame: StampedFrame) -> Optional[Action]:
        if self._nav_lost_started_frame_id is None:
            self._nav_lost_started_frame_id = frame.frame_id

        self._state = NavigationState.SEARCHING
        self._search_started_frame_id = frame.frame_id
        return None

    def _update_arrival_counters(self, state: GameState) -> None:
        nav_lost = not state.nav_arrows
        pin_lost = not state.pin_visible
        if not nav_lost or not pin_lost:
            self._target_acquired = True
        self._nav_arrow_lost_ticks = self._nav_arrow_lost_ticks + 1 if nav_lost else 0
        self._both_lost_ticks = self._both_lost_ticks + 1 if (nav_lost and pin_lost) else 0
        distance = self._pin_distance(state)
        near = distance is not None and distance <= self._pin_arrival_radius_px
        self._pin_near_ticks = self._pin_near_ticks + 1 if near else 0

    def _try_arrival(self, state: GameState) -> bool:
        if self._both_lost_ticks >= self._arrival_confirm_ticks:
            self._state = NavigationState.ARRIVED
            self._terminal_status = "arrived"
            self._arrival_reason = "pin_gone"
            return True
        if self._pin_homing_enabled and self._pin_near_ticks >= self._pin_arrival_confirm_ticks:
            self._state = NavigationState.ARRIVED
            self._terminal_status = "arrived"
            self._arrival_reason = "pin_near"
            return True
        if self._nav_arrow_lost_ticks >= self._nav_arrow_only_arrival_backstop_ticks:
            distance = self._pin_distance(state)
            if distance is not None and distance <= self._pin_arrival_radius_px:
                self._state = NavigationState.ARRIVED
                self._terminal_status = "arrived"
                self._arrival_reason = "pin_near"
            else:
                self._terminal_status = "pin_not_reached"
            return True
        return False

    def _pin_distance(self, state: GameState) -> float | None:
        if not state.pin_visible or state.pin_position is None:
            return None
        return math.hypot(
            state.pin_position[0] - self._minimap_center_x,
            state.pin_position[1] - self._minimap_center_y,
        )

    def _reset_pin_progress(self) -> None:
        self._pin_homing_emitted_frame_id = None
        self._pin_progress_start_frame_id = None
        self._pin_progress_start_distance = None

    def _update_pin_progress(self, frame: StampedFrame, state: GameState) -> bool:
        distance = self._pin_distance(state)
        detection = _select_freshest_non_stale_detection(
            state.nav_arrows, self._target_class_name,
            self._steering_driver.direction_stale_after_frame_id(), state.nav_arrows_frame_id,
        )
        if (
            not self._pin_homing_enabled or distance is None
            or distance <= self._pin_arrival_radius_px
            or (detection is not None and self._steering_from_detection(frame, detection) is not None)
        ):
            self._reset_pin_progress()
            return False
        if self._pin_homing_emitted_frame_id is None:
            return False
        if frame.frame_id < self._pin_homing_emitted_frame_id + self._latency_frames + PRE_EFFECT_SETTLING_TICKS:
            return False
        if self._pin_progress_start_frame_id is None:
            self._pin_progress_start_frame_id = frame.frame_id
            self._pin_progress_start_distance = distance
        elif frame.frame_id - self._pin_progress_start_frame_id >= self._pin_progress_window_ticks:
            assert self._pin_progress_start_distance is not None
            if self._pin_progress_start_distance - distance < self._pin_progress_min_px:
                self._terminal_status = "pin_not_reached"
                return True
            self._pin_progress_start_frame_id = frame.frame_id
            self._pin_progress_start_distance = distance
        return False

    def _select_direction_for_emission(
        self,
        frame: StampedFrame,
        state: GameState,
    ) -> tuple[SteeringVector | None, bool, int, bool]:
        distance = self._pin_distance(state)
        if self._pin_homing_enabled and distance is not None and distance <= self._pin_arrival_radius_px:
            return None, False, self._stale_ticks_since_non_stale_detection, False
        target_detection = _select_freshest_non_stale_detection(
            detections=state.nav_arrows,
            target_class_name=self._target_class_name,
            stale_after_frame_id=self._steering_driver.direction_stale_after_frame_id(),
            fallback_frame_id=state.nav_arrows_frame_id,
        )

        if target_detection is not None:
            steering = self._steering_from_detection(frame, target_detection)
            if steering is not None:
                self._last_known_good_direction = steering
                self._last_known_good_direction_frame_id = frame.frame_id
                return steering, False, 0, False
            if not self._pin_homing_enabled:
                return None, False, self._stale_ticks_since_non_stale_detection, False

        stale_ticks = self._stale_ticks_since_non_stale_detection
        if self._last_known_good_direction is not None and self._last_known_good_direction_frame_id is not None:
            stale_ticks = frame.frame_id - self._last_known_good_direction_frame_id
            if stale_ticks <= self._stale_direction_tolerance_ticks:
                return self._last_known_good_direction, True, stale_ticks, False

        if self._pin_homing_enabled and distance is not None and state.pin_position is not None:
            self._selected_pin_direction = True
            return SteeringVector(
                (state.pin_position[0] - self._minimap_center_x) / distance,
                (state.pin_position[1] - self._minimap_center_y) / distance,
            ), False, stale_ticks, False

        return None, False, stale_ticks, self._last_known_good_direction is not None

    def _stale_tolerance_exhausted(self, frame_id: int) -> bool:
        if self._last_known_good_direction_frame_id is None:
            return True
        return (frame_id - self._last_known_good_direction_frame_id) > self._stale_direction_tolerance_ticks

    def _update_stale_ticks_metric(self, frame_id: int, state: GameState) -> None:
        target_detection = _select_freshest_non_stale_detection(
            detections=state.nav_arrows,
            target_class_name=self._target_class_name,
            stale_after_frame_id=self._steering_driver.direction_stale_after_frame_id(),
            fallback_frame_id=state.nav_arrows_frame_id,
        )
        if target_detection is not None:
            self._last_non_stale_detection_observed_frame_id = frame_id
            self._stale_ticks_since_non_stale_detection = 0
            return

        if self._last_non_stale_detection_observed_frame_id is None:
            self._stale_ticks_since_non_stale_detection = 0
            return

        self._stale_ticks_since_non_stale_detection = frame_id - self._last_non_stale_detection_observed_frame_id

    def _resolve_recovery_bearing(self, frame: StampedFrame, state: GameState) -> SteeringVector | None:
        steering, _, _, _ = self._select_direction_for_emission(frame, state)
        if steering is not None:
            return steering
        return self._last_known_good_direction

    def _steering_from_detection(self, frame: StampedFrame, detection: Detection) -> SteeringVector | None:
        x, y, w, h = detection.bbox
        arrow_center_x = x + (w / 2.0)
        arrow_center_y = y + (h / 2.0)

        frame_height, frame_width = frame.frame.shape[:2]
        if self._character_anchor_x >= frame_width:
            raise ValueError(
                "navigation config character_anchor_x is out of bounds for captured frame: "
                f"character_anchor_x={self._character_anchor_x}, frame_dimensions={frame_width}x{frame_height}"
            )
        if self._character_anchor_y >= frame_height:
            raise ValueError(
                "navigation config character_anchor_y is out of bounds for captured frame: "
                f"character_anchor_y={self._character_anchor_y}, frame_dimensions={frame_width}x{frame_height}"
            )

        anchor_x = float(self._character_anchor_x)
        anchor_y = float(self._character_anchor_y)

        delta_x = arrow_center_x - anchor_x
        delta_y = arrow_center_y - anchor_y
        magnitude = math.hypot(delta_x, delta_y)
        if magnitude <= 0.0:
            return None

        return SteeringVector(x=(delta_x / magnitude), y=(delta_y / magnitude))


def _require_config_key(config: dict[str, Any], key: str) -> Any:
    if key not in config:
        raise ValueError(f"navigation config missing required key '{key}'")
    return config[key]


def _select_target_detection(
    detections: list[Detection],
    target_class_name: object,
) -> Detection | None:
    filtered = detections
    if isinstance(target_class_name, str) and target_class_name:
        filtered = [det for det in detections if det.class_name == target_class_name]

    if not filtered:
        return None

    return max(filtered, key=lambda det: det.confidence)


def _select_freshest_non_stale_detection(
    detections: list[Detection],
    target_class_name: object,
    stale_after_frame_id: int | None,
    fallback_frame_id: int | None,
) -> Detection | None:
    filtered = detections
    if isinstance(target_class_name, str) and target_class_name:
        filtered = [det for det in detections if det.class_name == target_class_name]

    if not filtered:
        return None

    eligible: list[Detection] = []
    for detection in filtered:
        origin_frame_id = _detection_origin_frame_id(detection, fallback_frame_id)
        if stale_after_frame_id is None or origin_frame_id > stale_after_frame_id:
            eligible.append(detection)

    if not eligible:
        return None

    return max(
        eligible,
        key=lambda det: (_detection_origin_frame_id(det, fallback_frame_id), det.confidence),
    )


def _detection_origin_frame_id(detection: Detection, fallback_frame_id: int | None) -> int:
    detection_frame_id = getattr(detection, "frame_id", None)
    if isinstance(detection_frame_id, int):
        return detection_frame_id
    if fallback_frame_id is not None:
        return fallback_frame_id
    return -1


def _duration_ms_to_ticks(duration_ms: int, fps: float) -> int:
    if duration_ms <= 0:
        raise ValueError("duration_ms must be positive")
    if fps <= 0:
        raise ValueError("capture fps must be positive")
    return max(1, int(math.ceil((duration_ms / 1000.0) * fps)))
