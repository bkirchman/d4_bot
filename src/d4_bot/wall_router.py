"""Routes around walls after a stall. Owns the learned spots and the active route; sends no input."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, TextIO

import cv2
import numpy as np

from framework.interfaces import StampedFrame

from d4_bot.detectors.minimap_enemy_dots import DotBlob
from d4_bot.minimap_walls import (Offset, Route, WallMap, find_route, minimap_shift, pale_floor, reachable_floor,
                                  read_walls, straight_line_clear)
from d4_bot.minimap_walls_config import MinimapWallsConfig
from d4_bot.state import GameState
from d4_bot.steering import SteeringVector


class _Path:
    """Follows points that scroll with the map; index is how far along the player is."""

    def __init__(self, points) -> None:
        self.points = [list(point) for point in points]
        self.index = 0

    def _ahead(self, start: int, reach: float) -> int:
        """The furthest point within reach along the path, and at least the next one."""
        end, length = start, 0.0
        while end + 1 < len(self.points):
            length += math.dist(self.points[end], self.points[end + 1])
            if length > reach and end > start:
                break
            end += 1
        return end

    def advance(self, reach: float) -> None:
        window = range(self._ahead(self.index, reach), self.index - 1, -1)
        self.index = min(window, key=lambda i: math.hypot(*self.points[i]))

    def target(self, reach: float) -> Offset:
        self.advance(reach)
        index = self._ahead(self.index, reach)
        while index + 1 < len(self.points) and math.hypot(*self.points[index]) < 1:
            index += 1
        return self.points[index][0], self.points[index][1]

    def remaining(self) -> float:
        rest = self.points[self.index:]
        return math.hypot(*rest[0]) + sum(math.dist(a, b) for a, b in zip(rest, rest[1:]))

    def done(self, reach: float) -> bool:
        return self.index == len(self.points) - 1 and math.hypot(*self.points[-1]) <= reach


def _crosses(offset: Offset, x: float, y: float, radius: float) -> bool:
    """Whether the line from the player to offset passes within radius of (x, y)."""
    length_squared = offset[0] ** 2 + offset[1] ** 2
    along = 0.0 if not length_squared else max(0.0, min(1.0, (x * offset[0] + y * offset[1]) / length_squared))
    return math.hypot(x - along * offset[0], y - along * offset[1]) <= radius


class WallRouter:
    """Positions are minimap px from the player, as of the last tracked frame."""

    def __init__(
        self, config: MinimapWallsConfig, stop_radius_px: int, target_bands: tuple[str, ...],
        log_stream: TextIO | None = None, image_dir: Path | None = None, stuck_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.settings = config.router
        self.stop_radius_px = stop_radius_px
        self.target_bands = target_bands
        self.log_stream = log_stream
        self.image_dir = image_dir
        self._images = 0
        self.stuck_dir = stuck_dir
        self._stuck_images = 0
        self._stuck_image_at = -math.inf
        self._trail: list[list[float]] = []  # walked points, oldest first
        self._stall_points: list[list[float]] = []  # dx, dy, added
        self._zones: list[list[float]] = []  # dx, dy, added
        self._path: _Path | None = None  # the last planned route
        self._escape: _Path | None = None
        self._trap = [0.0, 0.0]
        self._escape_stalls = 0
        self._escape_started = 0.0
        self._escape_steered = 0.0
        self._escape_paused = False
        self._escape_retry_at = -math.inf
        self._spots: list[list[float]] = []  # dx, dy, radius, added, stall number
        self._stalls = 0
        self._goal: Offset | None = None
        self._route_started = 0.0
        self._route_stalls = 0
        self._stalled_at: list[float] | None = None
        self._latest: StampedFrame | None = None
        self._key: np.ndarray | None = None
        self._applied = (0.0, 0.0)
        self._tracked_frame_id = -1
        self._bad_reads = 0
        self._walls: WallMap | None = None
        self._walls_frame_id = -1
        self._followed: list[list[list[float]]] = []  # other owners' points that scroll with the map
        self._roam: list[float] | None = None  # goal
        self._roam_path: _Path | None = None
        self._roam_started = 0.0
        self._roam_stalls = 0
        self._roam_failed: list[list[float]] = []  # dx, dy, added
        self.roam_requested = False  # roam without waiting

    @property
    def roaming(self) -> bool:
        return self._roam is not None

    @property
    def roam_goal(self) -> Offset | None:
        return None if self._roam is None else (self._roam[0], self._roam[1])

    def follow(self, points: list[list[float]]) -> None:
        """Keep a list of [x, y, ...] points on the map; it is emptied when the scroll is lost."""
        self._followed.append(points)

    def track(self, frame: StampedFrame) -> None:
        """Bring everything up to date with this frame. A bad reading is left to the regular samples."""
        self._track(frame, tentative=True)

    def walled(self, frame: StampedFrame, offset: Offset) -> bool:
        """Whether map walls, not learned spots, block the straight line to offset."""
        return not straight_line_clear(self._read(frame), offset, self.config)

    @property
    def active(self) -> bool:
        return self._goal is not None

    @property
    def goal(self) -> Offset | None:
        return self._goal

    @property
    def escaping(self) -> bool:
        return self._escape is not None

    @property
    def trail(self) -> tuple[Offset, ...]:
        return tuple((dx, dy) for dx, dy in self._trail)

    @property
    def spots(self) -> tuple[tuple[float, float, float], ...]:
        return tuple((dx, dy, radius) for dx, dy, radius, *_ in self._spots)

    def observe(self, frame: StampedFrame, in_world: bool) -> None:
        if not in_world:
            self.clear("not_in_world")
            return
        self._latest = frame
        self._expire(frame.timestamp)
        if self._key is None or frame.frame_id - self._tracked_frame_id >= self.settings.scroll_every_frames:
            self._track(frame)

    def add_spot(self, direction: tuple[float, float]) -> None:
        """A short piece of wall across the direction that was pushed, just ahead of the player."""
        length = math.hypot(*direction)
        if length == 0 or self._latest is None:
            return
        frame = self._latest
        self._track(frame)
        x, y = direction[0] / length, direction[1] / length
        ahead = self.settings.spot_distance_px
        self._stalls += 1
        self._spots = [spot for spot in self._spots if spot[4] > self._stalls - self.settings.max_spot_stalls]
        for side in (-1, 0, 1):
            offset = side * self.settings.spot_spacing_px
            self._spots.append([x * ahead - y * offset, y * ahead + x * offset,
                                self.settings.spot_radius_px, frame.timestamp, self._stalls])
        self._stalled_at = [0.0, 0.0]
        self._stall_points = [point for point in self._stall_points
                              if frame.timestamp - point[2] <= self.settings.escape_window_seconds]
        self._stall_points.append([0.0, 0.0, frame.timestamp])
        self._log("wall_spot", frame, direction=[round(x, 3), round(y, 3)], spots=len(self._spots),
                  trail_points=len(self._trail), stalls_nearby=self._stalls_nearby(frame.timestamp))
        if frame.timestamp - self._stuck_image_at >= self.settings.stuck_image_seconds:
            if self.save_stuck(frame, "stall"):
                self._stuck_image_at = frame.timestamp

    def _stalls_nearby(self, timestamp: float) -> int:
        return sum(timestamp - added <= self.settings.escape_window_seconds
                   and math.hypot(dx, dy) <= self.settings.escape_radius_px
                   for dx, dy, added in self._stall_points)

    def trapped(self, timestamp: float) -> bool:
        return self._stalls_nearby(timestamp) >= self.settings.escape_after_stalls

    def start_escape(self, frame: StampedFrame, timestamp: float) -> bool:
        """Retrace the trail; False if it is too short or an escape just failed."""
        if (self.escaping or timestamp < self._escape_retry_at
                or len(self._trail) < self.settings.escape_min_trail_points):
            return False
        self._latest = frame
        self.end_route("escape", timestamp)
        self.end_roam("escape", timestamp)
        self._log("escape_start", frame, trail_points=len(self._trail),
                  stalls_nearby=self._stalls_nearby(timestamp))
        self._escape = _Path(reversed(self._trail))
        self._trap = [0.0, 0.0]
        self._escape_stalls = 0
        self._escape_started = self._escape_steered = timestamp
        self._escape_paused = False
        self._read(frame)
        self.save_stuck(frame, "escape")
        return True

    def escape_stalled(self, timestamp: float) -> bool:
        """Count a stall while escaping; True if that ended the escape."""
        self._escape_stalls += 1
        if self._escape_stalls < self.settings.escape_max_stalls:
            return False
        self.end_escape("escape_failed", timestamp)
        return True

    def pause_escape(self) -> None:
        """Time until the next steering call does not count towards the escape."""
        self._escape_paused = self.escaping

    def end_escape(self, reason: str, timestamp: float) -> None:
        if self._escape is None:
            return
        path, self._escape = self._escape, None
        if self._latest is not None:
            self._log("escape_end", self._latest, reason=reason,
                      seconds=round(timestamp - self._escape_started, 2))
        self._stall_points.clear()
        if reason == "escape_failed":
            self._escape_retry_at = timestamp + self.settings.escape_retry_seconds
        self._zones.append([*self._trap, timestamp])
        # What was not retraced still leads to where the player is.
        path.advance(self.config.lookahead_px)
        self._trail = [list(point) for point in reversed(path.points[path.index:])]

    def _escape_steering(self, frame: StampedFrame, timestamp: float) -> SteeringVector | None:
        if self._escape_paused:
            self._escape_started += timestamp - self._escape_steered
            self._escape_paused = False
        self._escape_steered = timestamp
        self._track(frame)
        if self._escape is None:
            return None
        if math.hypot(*self._trap) >= self.settings.escape_distance_px:
            self.end_escape("escaped", timestamp)
            return None
        if timestamp - self._escape_started >= self.settings.escape_max_seconds:
            self.end_escape("escape_failed", timestamp)
            return None
        self._read(frame)  # for engagement_allowed
        x, y = self._escape.target(self.config.lookahead_px)
        length = math.hypot(x, y)
        if self._escape.done(self.settings.trail_spacing_px) or not length:
            self.end_escape("escaped", timestamp)
            return None
        return SteeringVector(x / length, y / length)

    def _zone_circles(self) -> list[tuple[float, float, float]]:
        """Trap zones the player is not inside."""
        radius = self.settings.trap_radius_px
        return [(dx, dy, radius) for dx, dy, _ in self._zones
                if math.hypot(dx, dy) > radius + self.config.wall_margin_px]

    def trap_blocks(self, offset: Offset) -> bool:
        """Whether the straight line to offset crosses a trap zone."""
        return any(_crosses(offset, dx, dy, radius) for dx, dy, radius in self._zone_circles())

    def progressed(self) -> bool:
        """True once when the player has moved far enough from the last stall."""
        if self._stalled_at is None or math.hypot(*self._stalled_at) < self.settings.progress_reset_px:
            return False
        self._stalled_at = None
        return True

    def start(
        self, frame: StampedFrame, state: GameState, timestamp: float, goal: Offset | None = None,
        skip: Callable[[Offset], bool] | None = None,
    ) -> bool:
        """Route to the target dot (or the given goal) with the shortest route."""
        self._latest = frame
        self._track(frame)
        if goal is None:
            candidates = [(dot.dx, dot.dy) for dot in self.target_dots(frame, state)
                          if skip is None or not skip((dot.dx, dot.dy))][:self.settings.goal_candidates]
        else:
            candidates = [goal]
        walls = self._read(frame)
        routes = [(route.length, target, route) for target in candidates
                  if (route := self._find_route(walls, target)) is not None]
        if not routes:
            return False
        length, target, route = min(routes, key=lambda item: item[:2])
        if not self.active:
            self._route_stalls = 0
        self._route_started = timestamp
        self._goal = target
        self._path = _Path(route.points)
        self._log("route_start", frame, goal=[round(value, 1) for value in target],
                  straight=round(math.hypot(*target), 1), length=round(length, 1), readable=walls.readable,
                  clarity=round(walls.clarity, 3), edge_share=round(walls.edge_share, 4), spots=len(self._spots))
        self._save_minimap(frame)
        return True

    def steering(self, frame: StampedFrame, state: GameState, timestamp: float) -> SteeringVector | None:
        """Direction to the look-ahead waypoint, or None after ending the route or escape."""
        if self._escape is not None:
            self._latest = frame
            return self._escape_steering(frame, timestamp)
        if self._goal is None:
            return None
        self._latest = frame
        if timestamp - self._route_started >= self.settings.route_max_seconds:
            self.end_route("timeout", timestamp)
            return None
        self._track(frame)
        if self._goal is None:
            return None
        waypoint = self._plan(frame, state, timestamp)
        if waypoint is None:
            return None
        x, y = waypoint
        length = math.hypot(x, y)
        if length == 0:
            self.end_route("no_route", timestamp)
            return None
        return SteeringVector(x / length, y / length)

    def stalled(self, frame: StampedFrame, state: GameState, timestamp: float) -> str | None:
        """Replan after a stall on a route. Returns why the route ended, if it did."""
        if self._goal is None:
            return None
        self._latest = frame
        self._route_stalls += 1
        if self._route_stalls >= self.settings.route_max_stalls:
            self.end_route("max_stalls", timestamp)
            return "max_stalls"
        self._track(frame)
        if self._goal is None:
            return "lost_scroll"
        return None if self._plan(frame, state, timestamp) is not None else "no_route"

    def target_dots(self, frame: StampedFrame, state: GameState) -> list[DotBlob]:
        """Target dots still to be reached, nearest first."""
        dots = state.minimap_enemy_dots
        if dots is None:
            return []
        self._latest = frame
        self._track(frame)
        return sorted((dot for dot in dots.dots if dot.band in self.target_bands
                       and not self.trap_blocks((dot.dx, dot.dy))
                       and not self._reached(frame, (dot.dx, dot.dy))),
                      key=lambda dot: math.hypot(dot.dx, dot.dy))

    def _reached(self, frame: StampedFrame, offset: Offset) -> bool:
        """Inside the stop radius with nothing in between."""
        return (math.hypot(*offset) <= self.stop_radius_px
                and straight_line_clear(self._read(frame), offset, self.config, self.spots))

    def spot_blocks(self, offset: Offset) -> bool:
        """Whether the straight line to offset crosses a learned spot."""
        margin = self.config.wall_margin_px
        return any(_crosses(offset, dx, dy, radius + margin) for dx, dy, radius, *_ in self._spots)

    def blocked(self, frame: StampedFrame, offset: Offset) -> bool:
        """Whether walls or spots block the straight line to offset."""
        self._latest = frame
        self._track(frame)
        return not straight_line_clear(self._read(frame), offset, self.config, self.spots)

    def engagement_allowed(self, state: GameState) -> bool:
        """Whether a dot in reach is on this side of the walls last seen."""
        dots = state.minimap_enemy_dots
        if dots is None or self._walls is None:
            return True
        return any(
            math.hypot(dot.dx, dot.dy) <= self.settings.engage_radius_px
            and straight_line_clear(self._walls, (dot.dx, dot.dy), self.config, self.spots)
            for dot in dots.dots
        )

    def end_route(self, reason: str, timestamp: float | None = None) -> None:
        if self._goal is None:
            return
        self._goal = None
        if self._latest is not None:
            now = self._latest.timestamp if timestamp is None else timestamp
            read = ({} if self._walls is None else
                    {"readable": self._walls.readable, "edge_share": round(self._walls.edge_share, 4)})
            self._log("route_end", self._latest, reason=reason, seconds=round(now - self._route_started, 2), **read)

    def start_roam(self, frame: StampedFrame, timestamp: float) -> bool:
        """Pick unexplored floor to walk to; False if the map gives none."""
        if not self.settings.roam_enabled:
            return False
        self._latest = frame
        self._track(frame)
        walls = self._roam_walls(frame)
        if walls is None:
            return False
        choice = self._roam_choice(walls)
        if choice is None:
            return False
        goal, border = choice
        route = self._find_route(walls, goal)
        if route is None:
            return False
        self._roam, self._roam_path = list(goal), _Path(route.points)
        self._roam_started, self._roam_stalls, self.roam_requested = timestamp, 0, False
        self._log("roam_start", frame, goal=[round(value, 1) for value in goal],
                  length=round(route.length, 1), border=border)
        return True

    def roam_steering(self, frame: StampedFrame, timestamp: float) -> SteeringVector | None:
        """Direction along the roam path, or None after ending it."""
        if self._roam is None:
            return None
        self._latest = frame
        if timestamp - self._roam_started >= self.settings.route_max_seconds:
            self._abandon_roam("timeout", timestamp)
            return None
        self._track(frame)
        if self._roam is None:
            return None
        if math.hypot(*self._roam) <= self.settings.roam_reach_px:
            self.end_roam("reached", timestamp)
            return None
        waypoint = self._roam_waypoint(frame, timestamp)
        if waypoint is None:
            return None
        length = math.hypot(*waypoint)
        if not length:
            self._abandon_roam("no_route", timestamp)
            return None
        return SteeringVector(waypoint[0] / length, waypoint[1] / length)

    def roam_stalled(self, frame: StampedFrame, timestamp: float) -> bool:
        """Replan after a stall while roaming; True if that ended this goal."""
        if self._roam is None:
            return False
        self._latest = frame
        self._roam_stalls += 1
        if self._roam_stalls >= self.settings.route_max_stalls:
            self._abandon_roam("max_stalls", timestamp)
            return True
        self._track(frame)
        return self._roam is None or self._roam_waypoint(frame, timestamp) is None

    def end_roam(self, reason: str, timestamp: float | None = None) -> None:
        if self._roam is None:
            return
        self._roam = self._roam_path = None
        if self._latest is not None:
            now = self._latest.timestamp if timestamp is None else timestamp
            self._log("roam_end", self._latest, reason=reason, seconds=round(now - self._roam_started, 2))

    def _abandon_roam(self, reason: str, timestamp: float) -> None:
        """End a goal that could not be reached, and don't pick it again."""
        assert self._roam is not None
        self._roam_failed.append([*self._roam, timestamp])
        self.end_roam(reason, timestamp)

    def _roam_walls(self, frame: StampedFrame) -> WallMap | None:
        """The wall map with floor outside the Helltide blocked, or None if the map can't be read."""
        walls = self._read(frame)
        if not walls.readable:
            return None
        pale = pale_floor(frame.frame, walls, self.config)
        return None if pale is None else replace(walls, wall=walls.wall | pale)

    def _roam_choice(self, walls: WallMap) -> tuple[Offset, bool] | None:
        """(goal, whether it is at the minimap edge)."""
        zones = self._zone_circles()
        newest = max((spot[4] for spot in self._spots), default=0)
        for spots in (self.spots, [tuple(spot[:3]) for spot in self._spots if spot[4] == newest]):
            offsets, distances = reachable_floor(walls, self.config, [*spots, *zones])
            keep = distances > self.settings.roam_reach_px
            if keep.any():
                break
        else:
            return None
        offsets, distances = offsets[keep], distances[keep]
        visited = np.array([(0.0, 0.0), *self.trail, *((x, y) for x, y, _ in self._roam_failed)])
        gap = np.full(len(offsets), np.inf)
        for point in visited:
            np.minimum(gap, np.hypot(*(offsets - point).T), out=gap)
        height, width = walls.wall.shape
        pixels = offsets + walls.origin
        edge = np.minimum(pixels, (width - 1, height - 1) - pixels).min(axis=1) <= self.settings.roam_border_px
        fresh = gap > self.settings.roam_trail_skip_px
        if fresh.any():
            pool = fresh & edge if (fresh & edge).any() else fresh
            index = int(np.argmax(np.where(pool, distances, -1.0)))
        else:
            index = int(np.argmax(gap))
        return (float(offsets[index, 0]), float(offsets[index, 1])), bool(edge[index])

    def _roam_waypoint(self, frame: StampedFrame, timestamp: float) -> Offset | None:
        assert self._roam is not None and self._roam_path is not None
        walls = self._roam_walls(frame)
        if walls is None:
            self.end_roam("unreadable", timestamp)
            return None
        self._roam_path.advance(self.config.lookahead_px)
        gx, gy = round(walls.origin[0] + self._roam[0]), round(walls.origin[1] + self._roam[1])
        height, width = walls.wall.shape
        route = None
        if not (0 <= gx < width and 0 <= gy < height):
            if not self._roam_path.done(self.settings.trail_spacing_px):
                return self._roam_path.target(self.config.lookahead_px)
        else:
            route = self._find_route(walls, (self._roam[0], self._roam[1]))
        if route is None:
            self._abandon_roam("no_route", timestamp)
            return None
        self._roam_path = _Path(route.points)
        return route.waypoint

    def clear(self, reason: str) -> None:
        """Forget everything learned."""
        self.end_route(reason)
        self.end_roam(reason)
        self.roam_requested = False
        self._roam_failed.clear()
        for points in self._followed:
            points.clear()
        if self._escape is not None and self._latest is not None:
            self._log("escape_end", self._latest, reason=reason,
                      seconds=round(self._latest.timestamp - self._escape_started, 2))
        self._escape = None
        self._escape_retry_at = -math.inf
        self._trail.clear()
        self._stall_points.clear()
        self._zones.clear()
        self._path = None
        self._spots.clear()
        self._stalled_at = None
        self._latest = None
        self._key = None
        self._walls = None
        self._walls_frame_id = -1
        self._tracked_frame_id = -1
        self._bad_reads = 0

    def _plan(self, frame: StampedFrame, state: GameState, timestamp: float) -> Offset | None:
        """The next waypoint, or None after ending the route."""
        assert self._goal is not None
        near = [(math.dist((dot.dx, dot.dy), self._goal), dot.dx, dot.dy)
                for dot in (state.minimap_enemy_dots.dots if state.minimap_enemy_dots else ())
                if dot.band in self.target_bands]
        distance, x, y = min(near, default=(math.inf, 0.0, 0.0))
        if self._path is not None:
            self._path.advance(self.config.lookahead_px)
        if distance <= self.settings.goal_track_px:
            self._goal = (x, y)
        elif self._path is None or self._path.remaining() <= self.settings.detour_min_px:
            self.end_route("dot_gone", timestamp)
            return None
        if self._reached(frame, self._goal):
            self.end_route("reached", timestamp)
            return None
        walls = self._read(frame)
        gx, gy = round(walls.origin[0] + self._goal[0]), round(walls.origin[1] + self._goal[1])
        height, width = walls.wall.shape
        if self._path is not None and not (0 <= gx < width and 0 <= gy < height):
            if not self._path.done(self.settings.trail_spacing_px):
                return self._path.target(self.config.lookahead_px)
            route = None
        else:
            route = self._find_route(walls, self._goal)
        if route is None:
            self.end_route("no_route", timestamp)
            return None
        self._path = _Path(route.points)
        return route.waypoint

    def _find_route(self, walls: WallMap, goal: Offset) -> Route | None:
        """Route around every remembered spot, else around the newest stall's only. Trap zones stay."""
        zones = self._zone_circles()
        route = find_route(walls, goal, self.config, [*self.spots, *zones])
        if route is not None or not self._spots:
            return route
        newest = max(spot[4] for spot in self._spots)
        if all(spot[4] == newest for spot in self._spots):
            return None
        return find_route(walls, goal, self.config,
                          [*(spot[:3] for spot in self._spots if spot[4] == newest), *zones])

    def _save_minimap(self, frame: StampedFrame) -> None:
        if self.image_dir is None or self._images >= self.settings.max_route_images:
            return
        self._images += 1
        x, y, width, height = self.config.roi
        try:
            self.image_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.image_dir / f"route_{frame.frame_id:08d}.png"),
                        frame.frame[y:y + height, x:x + width])
        except (OSError, cv2.error):
            pass  # diagnostics must never stop the bot

    def save_stuck(self, frame: StampedFrame, kind: str) -> bool:
        if self.stuck_dir is None or self._stuck_images >= self.settings.max_stuck_images:
            return False
        self._stuck_images += 1
        try:
            self.stuck_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(self.stuck_dir / f"{kind}_{frame.frame_id:08d}.jpg"), frame.frame)
        except (OSError, cv2.error):
            pass  # diagnostics must never stop the bot
        return True

    def _read(self, frame: StampedFrame) -> WallMap:
        if self._walls is None or frame.frame_id != self._walls_frame_id:
            walls = read_walls(frame.frame, self.config)
            if not walls.readable:
                walls = WallMap(np.zeros_like(walls.wall), walls.clarity, False, walls.origin, walls.edge_share)
            self._walls, self._walls_frame_id = walls, frame.frame_id
        return self._walls

    def _record_trail(self) -> None:
        if self._escape is None and (not self._trail
                                     or math.hypot(*self._trail[-1]) >= self.settings.trail_spacing_px):
            self._trail.append([0.0, 0.0])
            del self._trail[:-self.settings.trail_max_points]

    def _track(self, frame: StampedFrame, tentative: bool = False) -> None:
        """Move everything remembered with the map."""
        if self._key is None:
            self._key = frame.frame.copy()
            self._applied = (0.0, 0.0)
            self._tracked_frame_id = frame.frame_id
            self._record_trail()
            return
        if frame.frame_id == self._tracked_frame_id:
            return
        dx, dy, confidence = minimap_shift(self._key, frame.frame, self.config)
        step = (dx - self._applied[0], dy - self._applied[1])
        if confidence < self.settings.min_confidence or math.hypot(*step) > self.settings.max_step_px:
            if tentative:
                return
            self._bad_reads += 1
            self._tracked_frame_id = frame.frame_id
            if self._bad_reads >= self.settings.lost_scroll_reads:
                self.clear("lost_scroll")
                self._latest = frame
            return
        self._bad_reads = 0
        self._tracked_frame_id = frame.frame_id
        for point in (*self._spots, *self._trail, *self._stall_points, *self._zones, self._trap,
                      *self._roam_failed, *(point for points in self._followed for point in points),
                      *([self._roam] if self._roam is not None else ()),
                      *(self._roam_path.points if self._roam_path is not None else ()),
                      *(self._path.points if self._path is not None else ()),
                      *(self._escape.points if self._escape is not None else ())):
            point[0] += step[0]
            point[1] += step[1]
        if self._goal is not None:
            self._goal = (self._goal[0] + step[0], self._goal[1] + step[1])
        if self._stalled_at is not None:
            self._stalled_at = [self._stalled_at[0] + step[0], self._stalled_at[1] + step[1]]
        self._applied = (dx, dy)
        if math.hypot(dx, dy) > self.settings.rekey_px:
            self._key, self._applied = frame.frame.copy(), (0.0, 0.0)
        self._record_trail()

    def _expire(self, timestamp: float) -> None:
        self._zones = [zone for zone in self._zones if timestamp - zone[2] < self.settings.trap_seconds]
        self._roam_failed = [goal for goal in self._roam_failed
                             if timestamp - goal[2] < self.settings.spot_ttl_seconds]
        self._spots = [spot for spot in self._spots
                       if timestamp - spot[3] < self.settings.spot_ttl_seconds
                       and math.hypot(spot[0], spot[1]) <= self.settings.spot_max_distance_px]

    def _log(self, event: str, frame: StampedFrame, **values: Any) -> None:
        if self.log_stream is not None:
            self.log_stream.write(json.dumps({"event": event, "frame_id": frame.frame_id,
                                              "timestamp": frame.timestamp, **values}, allow_nan=False) + "\n")
            self.log_stream.flush()
