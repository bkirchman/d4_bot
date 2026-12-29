from __future__ import annotations

import math
import json
from typing import Any, Mapping, TextIO

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.detectors.minimap_enemy_dots import ClusterBearing
from d4_bot.recovery import StuckMonitor
from d4_bot.state import GameState
from d4_bot.steering import SteeringDriver, SteeringVector, validate_steering_config


class PursueMode:
    def __init__(
        self, commands: CommandRegistry, latency_frames: int, navigation_config: dict[str, Any],
        pursue_stop_radius_px: int, *, stall_exclusion_seconds: float | None = None,
        stall_exclusion_degrees: float | None = None,
        max_wall_exclusions: int | None = None,
        log_stream: TextIO | None = None,
        target_bands: tuple[str, ...] = ("red",), keep_walking: bool = False,
    ) -> None:
        if latency_frames < 0:
            raise ValueError("latency_frames must be non-negative")
        if isinstance(pursue_stop_radius_px, bool) or not isinstance(pursue_stop_radius_px, int) or pursue_stop_radius_px < 0:
            raise ValueError("pursue_stop_radius_px must be a non-negative integer")
        if (not isinstance(target_bands, tuple) or not target_bands
                or any(not isinstance(band, str) or not band for band in target_bands)
                or len(set(target_bands)) != len(target_bands)):
            raise ValueError("target_bands must be a non-empty tuple of unique names")
        if type(keep_walking) is not bool:
            raise ValueError("keep_walking must be a boolean")
        if (stall_exclusion_seconds is None) != (stall_exclusion_degrees is None):
            raise ValueError("both stall exclusion settings are required together")
        for name, value in (("stall_exclusion_seconds", stall_exclusion_seconds),
                            ("stall_exclusion_degrees", stall_exclusion_degrees)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value <= 0
                or (name == "stall_exclusion_degrees" and value > 180)
            ):
                raise ValueError(f"{name} must be finite and positive, and degrees at most 180")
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
        self.target_bands = target_bands
        self.keep_walking = keep_walking
        self.walking_no_target = False
        self._stall_exclusion_seconds = stall_exclusion_seconds
        self._stall_exclusion_degrees = stall_exclusion_degrees
        if max_wall_exclusions is not None and (type(max_wall_exclusions) is not int or max_wall_exclusions < 0):
            raise ValueError("max_wall_exclusions must be a non-negative integer")
        self.max_wall_exclusions = max_wall_exclusions
        self.wall_exclusions = 0
        self.log_stream = log_stream
        self._excluded_bearing: float | None = None
        self._exclusion_until: float | None = None
        self._pursuit_exclusions = 0
        self._suspended = False
        self._terminal_status: str | None = None
        self.bursts_sent = 0
        self.ticks = 0
        self.pursuing_ticks = 0
        self.pursuing = False
        self.last_bearing: tuple[float, float, float] | None = None
        self._seed: SteeringVector | None = None

    def set_seed(self, bearing: tuple[float, float] | None) -> None:
        """Walk this map-px bearing (north-up, y down, as minimap offsets) while no red target exists."""
        if bearing is None:
            self._seed = None
            return
        length = math.hypot(bearing[0], bearing[1])
        if not math.isfinite(length) or length == 0:
            raise ValueError("seed bearing must be a finite non-zero vector")
        self._seed = SteeringVector(bearing[0] / length, bearing[1] / length)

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

    @property
    def pursuit_exclusions(self) -> int:
        return self._pursuit_exclusions

    def note_stall(self, bearing: tuple[float, float] | None, timestamp: float) -> None:
        self._excluded_bearing = None
        self._exclusion_until = None
        if bearing is None or bearing == (0, 0):
            return
        if self._stall_exclusion_seconds is None or self._stall_exclusion_degrees is None:
            raise ValueError("stall exclusion configuration is required")
        self._excluded_bearing = math.atan2(bearing[1], bearing[0])
        self._exclusion_until = timestamp + self._stall_exclusion_seconds
        self._pursuit_exclusions += 1
        self._log("stall_exclusion", timestamp=timestamp, bearing=bearing, wall_exclusions=self.wall_exclusions)

    def _log(self, event: str, **values: Any) -> None:
        if self.log_stream is not None:
            self.log_stream.write(json.dumps({"event": event, **values}, allow_nan=False) + "\n")
            self.log_stream.flush()

    def _exclusion_active(self, timestamp: float) -> bool:
        return self._exclusion_until is not None and timestamp < self._exclusion_until

    def _target(self, state: GameState, timestamp: float) -> ClusterBearing | None:
        dots = state.minimap_enemy_dots
        if not self._exclusion_active(timestamp):
            clusters = (dots.by_band[band].nearest_cluster for band in self.target_bands
                        if dots is not None and band in dots.by_band)
            return min((cluster for cluster in clusters if cluster is not None),
                       key=lambda cluster: cluster.distance, default=None)
        if dots is None:
            return None
        if dots.bearing_radius_px is None:
            raise ValueError("minimap dot result must include bearing_radius_px during stall exclusion")
        assert self._excluded_bearing is not None and self._stall_exclusion_degrees is not None
        candidates = []
        for dot in dots.dots:
            distance = math.hypot(dot.dx, dot.dy)
            if dot.band not in self.target_bands or distance == 0 or distance > dots.bearing_radius_px:
                continue
            angle = math.atan2(dot.dy, dot.dx)
            difference = abs(math.degrees(math.atan2(
                math.sin(angle - self._excluded_bearing), math.cos(angle - self._excluded_bearing)
            )))
            if difference > self._stall_exclusion_degrees:
                candidates.append((distance, dot))
        if not candidates:
            return None
        distance, dot = min(candidates, key=lambda item: item[0])
        return ClusterBearing(dot.dx, dot.dy, distance, dot.est_count)

    def targetable_red(self, state: GameState, timestamp: float) -> bool:
        return self._target(state, timestamp) is not None

    def allows_engagement(self, state: GameState, timestamp: float) -> bool:
        dots = state.minimap_enemy_dots
        if not self._exclusion_active(timestamp) or state.enemy_present or state.health_status == "LOW" or dots is None:
            return True
        if any(dot.band not in self.target_bands for dot in dots.dots) or not dots.dots:
            return True
        return self.targetable_red(state, timestamp)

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
        cluster = self._target(state, frame.timestamp)
        if self.keep_walking and cluster is not None and cluster.distance <= self._stop_radius:
            self.pursuing = False
            self.walking_no_target = False
            self._driver.reset_transient()
            return None
        seeding = self._seed is not None and cluster is None
        walking = (self.keep_walking and cluster is None and not seeding
                   and (self.last_bearing is not None or self._exclusion_active(frame.timestamp)))
        self.walking_no_target = walking
        self.pursuing = (cluster is not None and cluster.distance > self._stop_radius) or seeding or walking
        if self.pursuing:
            self.pursuing_ticks += 1
        steering = self._seed if seeding else None
        if walking:
            if self._exclusion_active(frame.timestamp):
                assert self._excluded_bearing is not None
                steering = SteeringVector(-math.cos(self._excluded_bearing), -math.sin(self._excluded_bearing))
            else:
                assert self.last_bearing is not None
                x, y = self.last_bearing[:2]
                length = math.hypot(x, y)
                steering = SteeringVector(x / length, y / length)
        if self.pursuing and cluster is not None:
            stale_after = self._driver.direction_stale_after_frame_id()
            if state.enemy_nearby_frame_id is not None and (
                stale_after is None or state.enemy_nearby_frame_id > stale_after
            ):
                steering = SteeringVector(cluster.dx / cluster.distance, cluster.dy / cluster.distance)
        if self._exclusion_active(frame.timestamp) and cluster is None and not walking:
            self._driver.reset_transient()
            self._stuck_monitor.reset_window()
            return None
        if self._driver.active_recovery is not None or self.pursuing:
            action, terminal, started, _ = self._driver.tick_recovery(
                frame, state, lambda: steering or self._driver.previous_burst_direction,
                guide_visible=self.pursuing,
            )
            if started:
                active = self._driver.active_recovery
                offset = None
                if active is not None and active.directive.rung == 3:
                    offset = active.reapproach_offset_degrees
                    if offset is None:
                        offset = (self._driver._recovery_reapproach_offset_degrees if active.reapproach_left
                                  else -self._driver._recovery_reapproach_offset_degrees)
                self._log("stuck_event", frame_id=frame.frame_id,
                          bearing=(cluster.dx, cluster.dy) if cluster is not None else None,
                          rung=active.directive.rung if active else None, offset=offset,
                          wall_exclusions=self.wall_exclusions)
            if terminal is not None:
                bearing = ((cluster.dx, cluster.dy) if cluster is not None else
                           self.last_bearing[:2] if self.last_bearing is not None else None)
                self._log("stuck_event", frame_id=frame.frame_id,
                          bearing=bearing,
                          rung=4, offset=None, wall_exclusions=self.wall_exclusions)
                if (terminal == "stuck_unrecoverable" and self.max_wall_exclusions is not None
                        and self.wall_exclusions < self.max_wall_exclusions and bearing is not None):
                    self.wall_exclusions += 1
                    self.note_stall(bearing, frame.timestamp)
                    self._stuck_monitor.reset()
                    self._driver.reset_transient()
                    self.pursuing = False
                    return None
                self._terminal_status = terminal
            if action is not None or self.is_terminal or self._driver.active_recovery is not None:
                return action
        if not self.pursuing:
            self._stuck_monitor.reset_window()
            return None
        action = self._driver.emit_on_cadence(frame, services, lambda: (steering, False, 0, False))
        if action is not None:
            if cluster is not None:
                self.last_bearing = (cluster.dx, cluster.dy, cluster.distance)
            elif not walking or self._exclusion_active(frame.timestamp):
                assert steering is not None
                self.last_bearing = (steering.x, steering.y, 1.0)
            self.bursts_sent += 1
        return action
