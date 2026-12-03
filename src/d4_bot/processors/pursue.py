from __future__ import annotations

from typing import Any, Mapping

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.recovery import StuckMonitor
from d4_bot.state import GameState
from d4_bot.steering import SteeringDriver, SteeringVector, validate_steering_config


class PursueMode:
    def __init__(
        self, commands: CommandRegistry, latency_frames: int, navigation_config: dict[str, Any],
        pursue_stop_radius_px: int,
    ) -> None:
        if latency_frames < 0:
            raise ValueError("latency_frames must be non-negative")
        if isinstance(pursue_stop_radius_px, bool) or not isinstance(pursue_stop_radius_px, int) or pursue_stop_radius_px < 0:
            raise ValueError("pursue_stop_radius_px must be a non-negative integer")
        validate_steering_config(commands, navigation_config)
        reverse = int(navigation_config["recovery_reverse_ticks"])
        count = int(navigation_config["recovery_interact_press_count"])
        interval = int(navigation_config["recovery_interact_press_interval_ticks"])
        self._stuck_monitor = StuckMonitor(
            latency_frames, navigation_config, recovery_reverse_ticks=reverse,
            recovery_interact_press_count=count, recovery_interact_press_interval_ticks=interval,
        )
        self._driver = SteeringDriver(commands, latency_frames, navigation_config, self._stuck_monitor)
        self._stop_radius = pursue_stop_radius_px
        self._suspended = False
        self._terminal_status: str | None = None
        self.bursts_sent = 0
        self.ticks = 0
        self.pursuing_ticks = 0
        self.pursuing = False
        self.last_bearing: tuple[float, float, float] | None = None

    @property
    def is_suspended(self) -> bool:
        return self._suspended

    @property
    def is_terminal(self) -> bool:
        return self._terminal_status is not None

    @property
    def terminal_status(self) -> str | None:
        return self._terminal_status

    @property
    def stuck_event_count(self) -> int:
        return self._stuck_monitor.stuck_event_count

    def suspend(self) -> None:
        if not self.is_terminal:
            self._suspended = True

    def resume(self) -> None:
        if self._suspended:
            self._suspended = False
            self._driver.reset_transient()
            self.pursuing = False

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self._suspended:
            raise RuntimeError("PursueMode.step() called while suspended; call resume() first")
        if self.is_terminal:
            return None
        self.ticks += 1
        dots = state.minimap_enemy_dots
        red = dots.by_band.get("red") if dots is not None else None
        cluster = red.nearest_cluster if red is not None else None
        self.pursuing = cluster is not None and cluster.distance > self._stop_radius
        if self.pursuing:
            self.pursuing_ticks += 1
        steering = None
        if self.pursuing and cluster is not None:
            stale_after = self._driver.direction_stale_after_frame_id()
            if state.enemy_nearby_frame_id is not None and (
                stale_after is None or state.enemy_nearby_frame_id > stale_after
            ):
                steering = SteeringVector(cluster.dx / cluster.distance, cluster.dy / cluster.distance)
        if self._driver.active_recovery is not None or self.pursuing:
            action, terminal, _, _ = self._driver.tick_recovery(
                frame, state, lambda: steering or self._driver.previous_burst_direction,
                guide_visible=self.pursuing,
            )
            if terminal is not None:
                self._terminal_status = terminal
            if action is not None or self.is_terminal or self._driver.active_recovery is not None:
                return action
        if not self.pursuing:
            self._stuck_monitor.reset_window()
            return None
        action = self._driver.emit_on_cadence(frame, services, lambda: (steering, False, 0, False))
        if action is not None:
            assert cluster is not None
            self.last_bearing = (cluster.dx, cluster.dy, cluster.distance)
            self.bursts_sent += 1
        return action
