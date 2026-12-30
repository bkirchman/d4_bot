from __future__ import annotations

import math
import json
from typing import Any, Callable, Mapping, TextIO

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.detectors.minimap_enemy_dots import ClusterBearing
from d4_bot.recovery import StuckMonitor
from d4_bot.state import GameState
from d4_bot.steering import SteeringDriver, SteeringVector, validate_steering_config
from d4_bot.wall_router import WallRouter


class PursueMode:
    def __init__(
        self, commands: CommandRegistry, latency_frames: int, navigation_config: dict[str, Any],
        pursue_stop_radius_px: int, *, stall_exclusion_seconds: float | None = None,
        stall_exclusion_degrees: float | None = None,
        max_wall_exclusions: int | None = None,
        log_stream: TextIO | None = None,
        target_bands: tuple[str, ...] = ("red",), keep_walking: bool = False,
        router: WallRouter | None = None,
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
        self.router = router
        self._pending_stall: tuple[tuple[float, float], float] | None = None
        self._no_target_since: float | None = None
        self._roam_retry_frame_id = -1
        if router is not None:
            router.end_route("restart")  # spots outlive a rebuilt child; its route does not
            router.end_roam("restart")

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
        if self.router is not None and bearing is not None and bearing != (0, 0):
            self._pending_stall = (bearing, timestamp)  # the next step has a current frame to look for walls
        else:
            self._exclude(bearing, timestamp)

    def _exclude(self, bearing: tuple[float, float] | None, timestamp: float) -> None:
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

    def _trapped_dot(self, offset: tuple[float, float]) -> bool:
        return self.router is not None and self.router.trap_blocks(offset)

    def _target(self, state: GameState, timestamp: float) -> ClusterBearing | None:
        dots = state.minimap_enemy_dots
        excluded = self._exclusion_active(timestamp)
        if not excluded and not (dots is not None and any(self._trapped_dot((dot.dx, dot.dy)) for dot in dots.dots)):
            clusters = (dots.by_band[band].nearest_cluster for band in self.target_bands
                        if dots is not None and band in dots.by_band)
            return min((cluster for cluster in clusters if cluster is not None),
                       key=lambda cluster: cluster.distance, default=None)
        if dots is None:
            return None
        if excluded and dots.bearing_radius_px is None:
            raise ValueError("minimap dot result must include bearing_radius_px during stall exclusion")
        skip = self._excluded(timestamp)
        candidates = []
        for dot in dots.dots:
            distance = math.hypot(dot.dx, dot.dy)
            if dot.band not in self.target_bands or distance == 0 or (
                    dots.bearing_radius_px is not None and distance > dots.bearing_radius_px):
                continue
            if not (skip is not None and skip((dot.dx, dot.dy))) and not self._trapped_dot((dot.dx, dot.dy)):
                candidates.append((distance, dot))
        if not candidates:
            return None
        distance, dot = min(candidates, key=lambda item: item[0])
        return ClusterBearing(dot.dx, dot.dy, distance, dot.est_count)

    def targetable_red(self, state: GameState, timestamp: float) -> bool:
        return self._target(state, timestamp) is not None

    def allows_engagement(self, state: GameState, timestamp: float) -> bool:
        if self.router is not None and (self.router.active or self.router.escaping):
            return state.enemy_present or state.health_status == "LOW" or self.router.engagement_allowed(state)
        dots = state.minimap_enemy_dots
        if not self._exclusion_active(timestamp) or state.enemy_present or state.health_status == "LOW" or dots is None:
            return True
        if any(dot.band not in self.target_bands for dot in dots.dots) or not dots.dots:
            return True
        return self.targetable_red(state, timestamp)

    def suspend(self) -> None:
        if not self.is_terminal:
            self._suspended = True
            if self.router is not None:
                self.router.pause_escape()
                self.router.end_roam("fight")

    def resume(self) -> None:
        if self._suspended:
            self._suspended = False
            self._driver.reset_transient()
            self.pursuing = False
            self._no_target_since = None
            if self.router is not None:
                self.router.end_route("fight")

    def _resolve_stalled_fight(self, frame: StampedFrame, state: GameState) -> None:
        """Route to the dot behind the wall that stalled the fight, else exclude its bearing."""
        assert self.router is not None and self._pending_stall is not None
        (bearing, timestamp), self._pending_stall = self._pending_stall, None
        if self._stall_exclusion_degrees is not None and not self.router.escaping:
            angle = math.atan2(bearing[1], bearing[0])
            dot = next((dot for dot in self.router.target_dots(frame, state)
                        if _degrees_between((dot.dx, dot.dy), angle) <= self._stall_exclusion_degrees), None)
            if (dot is not None and self.router.blocked(frame, (dot.dx, dot.dy))
                    and self.router.start(frame, state, frame.timestamp, goal=(dot.dx, dot.dy))):
                self._excluded_bearing = None
                self._exclusion_until = None
                return
        self._exclude(bearing, timestamp)

    def _excluded(self, timestamp: float) -> Callable[[tuple[float, float]], bool] | None:
        if not self._exclusion_active(timestamp):
            return None
        angle, degrees = self._excluded_bearing, self._stall_exclusion_degrees
        assert angle is not None and degrees is not None
        return lambda offset: _degrees_between(offset, angle) <= degrees

    def _reroute(self, frame: StampedFrame, state: GameState, *, terminal: bool) -> bool:
        """Learn a wall where the push stalled, then escape or route; False leaves recovery as it is."""
        router, pushed = self.router, self._driver.previous_burst_direction
        if router is None or pushed is None:
            return False
        router.add_spot((pushed.x, pushed.y))
        if router.escaping:
            # Recovery rungs still run during an escape, but never end the child.
            if router.escape_stalled(frame.timestamp) or not terminal:
                return False
        elif router.trapped(frame.timestamp) and router.start_escape(frame, frame.timestamp):
            pass
        elif router.active:
            goal = router.goal
            ended = router.stalled(frame, state, frame.timestamp)
            if ended == "max_stalls":
                assert goal is not None
                self._exclude(goal, frame.timestamp)
                self.pursuing = False
                self._driver.reset_transient()
                self._stuck_monitor.reset()
                return True
            if ended is not None:
                return False
        elif router.roaming:
            if router.roam_stalled(frame, frame.timestamp):
                router.start_roam(frame, frame.timestamp)
            if not router.roaming:
                return False
        elif not router.start(frame, state, frame.timestamp, skip=self._excluded(frame.timestamp)):
            return False
        self._driver.active_recovery = None
        if terminal:
            self._stuck_monitor.reset()
        else:
            self._stuck_monitor.reset_window()
        return True

    def _update_roam(self, frame: StampedFrame, has_target: bool) -> None:
        """Start roaming after a while with nothing to chase; any target ends it."""
        router = self.router
        assert router is not None
        if has_target:
            self._no_target_since = None
            router.roam_requested = False
            router.end_roam("target", frame.timestamp)
            return
        if self._no_target_since is None:
            self._no_target_since = frame.timestamp
        if router.roaming or router.active or router.escaping:
            return
        if not (router.roam_requested
                or frame.timestamp - self._no_target_since >= router.settings.roam_after_seconds):
            return
        stale_after = self._driver.direction_stale_after_frame_id()
        if (stale_after is not None and frame.frame_id <= stale_after) or frame.frame_id < self._roam_retry_frame_id:
            return
        if not router.start_roam(frame, frame.timestamp):
            self._roam_retry_frame_id = frame.frame_id + router.settings.scroll_every_frames

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self._suspended:
            raise RuntimeError("PursueMode.step() called while suspended; call resume() first")
        if self.is_terminal:
            return None
        self.ticks += 1
        if self.router is not None:
            if self.router.progressed():
                self._stuck_monitor.reset()
            if self._pending_stall is not None:
                self._resolve_stalled_fight(frame, state)
        cluster = self._target(state, frame.timestamp)
        if self.router is not None and self.keep_walking:
            self._update_roam(frame, cluster is not None or self._seed is not None)
        escaping = self.router is not None and self.router.escaping
        roaming = self.router is not None and self.router.roaming
        routing = escaping or roaming or (self.router is not None and self.router.active)
        if not routing and self.keep_walking and cluster is not None and cluster.distance <= self._stop_radius:
            self.pursuing = False
            self.walking_no_target = False
            self._driver.reset_transient()
            return None
        seeding = self._seed is not None and cluster is None
        walking = (self.keep_walking and cluster is None and not seeding and not routing
                   and (self.last_bearing is not None or self._exclusion_active(frame.timestamp)))
        self.walking_no_target = walking or roaming
        self.pursuing = (cluster is not None and cluster.distance > self._stop_radius) or seeding or walking or routing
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
        if self.pursuing and cluster is not None and not escaping:
            stale_after = self._driver.direction_stale_after_frame_id()
            if state.enemy_nearby_frame_id is not None and (
                stale_after is None or state.enemy_nearby_frame_id > stale_after
            ):
                steering = SteeringVector(cluster.dx / cluster.distance, cluster.dy / cluster.distance)
        if self._exclusion_active(frame.timestamp) and cluster is None and not walking and not routing:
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
                if self._reroute(frame, state, terminal=False):
                    return None
            if terminal is not None:
                bearing = ((cluster.dx, cluster.dy) if cluster is not None else
                           self.last_bearing[:2] if self.last_bearing is not None else None)
                self._log("stuck_event", frame_id=frame.frame_id,
                          bearing=bearing,
                          rung=4, offset=None, wall_exclusions=self.wall_exclusions)
                if terminal == "stuck_unrecoverable" and self._reroute(frame, state, terminal=True):
                    return None
                if (terminal == "stuck_unrecoverable" and self.max_wall_exclusions is not None
                        and self.wall_exclusions < self.max_wall_exclusions and bearing is not None):
                    self.wall_exclusions += 1
                    self._exclude(bearing, frame.timestamp)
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
        routed: SteeringVector | None = None

        def resolve():
            nonlocal routed
            router = self.router
            if router is None or seeding:
                return steering, False, 0, False
            stale_after = self._driver.direction_stale_after_frame_id()
            if stale_after is not None and frame.frame_id <= stale_after:
                return None if router.active or router.escaping or router.roaming else steering, False, 0, False
            if router.roaming:
                routed = router.roam_steering(frame, frame.timestamp)
                if routed is None and not router.roaming and router.start_roam(frame, frame.timestamp):
                    routed = router.roam_steering(frame, frame.timestamp)
                return routed or steering, False, 0, False
            if (not router.active and not router.escaping and cluster is not None
                    and router.spot_blocks((cluster.dx, cluster.dy))):
                router.start(frame, state, frame.timestamp, skip=self._excluded(frame.timestamp))
            was_escaping = router.escaping
            routed = router.steering(frame, state, frame.timestamp)
            # The target seen during an escape is what led into the trap.
            return routed if was_escaping else routed or steering, False, 0, False

        action = self._driver.emit_on_cadence(frame, services, resolve)
        if action is not None:
            if routed is not None:
                self.last_bearing = (routed.x, routed.y, 1.0)
            elif cluster is not None:
                self.last_bearing = (cluster.dx, cluster.dy, cluster.distance)
            elif not walking or self._exclusion_active(frame.timestamp):
                assert steering is not None
                self.last_bearing = (steering.x, steering.y, 1.0)
            self.bursts_sent += 1
        return action


def _degrees_between(offset: tuple[float, float], angle: float) -> float:
    difference = math.atan2(offset[1], offset[0]) - angle
    return abs(math.degrees(math.atan2(math.sin(difference), math.cos(difference))))
