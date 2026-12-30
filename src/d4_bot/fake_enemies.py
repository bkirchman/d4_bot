"""Learns map icons that read as enemy dots: they never move, show no health bar and give no cinders."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Callable

from framework.interfaces import StampedFrame

from d4_bot.detectors.minimap_enemy_dots import DotBlob
from d4_bot.state import GameState
from d4_bot.wall_router import WallRouter


@dataclass(frozen=True, slots=True)
class FakeEnemyConfig:
    enabled: bool
    seconds: float
    match_px: float
    miss_seconds: float
    forget_seconds: float
    ignore_px: float
    blocked_seconds: float

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("fake_enemies enabled must be a boolean")
        for field in fields(self)[1:]:
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"fake_enemies {field.name} must be a finite positive number")


@dataclass(slots=True)
class _Info:
    band: str
    area: int
    seen_at: float
    collected: float = 0.0
    counted_at: float | None = None


class FakeEnemies:
    """Positions are minimap px from the player; the router moves them with the map and empties them."""

    def __init__(self, settings: FakeEnemyConfig, router: WallRouter, latency_frames: int,
                 log: Callable[..., None]) -> None:
        self.settings, self.router, self.latency_frames, self._log = settings, router, latency_frames, log
        self._candidates: list[list[Any]] = []  # dx, dy, _Info
        self._spots: list[list[float]] = []  # dx, dy, expires
        self._read_id = -1
        router.follow(self._candidates)
        router.follow(self._spots)

    @property
    def spots(self) -> tuple[tuple[float, float], ...]:
        return tuple((x, y) for x, y, _ in self._spots)

    def reset(self) -> None:
        """A real enemy is about: start the candidates over."""
        self._candidates.clear()

    def dot_filter(self, frame: StampedFrame) -> Callable[[DotBlob], bool] | None:
        """For GameStateUpdater: which dots of this frame to ignore."""
        _, _, width, height = self.router.config.roi
        if any(abs(point[0]) <= width / 2 and abs(point[1]) <= height / 2
               for point in (*self._spots, *self._candidates)):
            self.router.track(frame)
        self._spots[:] = [spot for spot in self._spots if frame.timestamp < spot[2]]
        if not self._spots:
            return None
        return lambda dot: any(math.hypot(dot.dx - x, dot.dy - y) <= self.settings.ignore_px
                               for x, y, _ in self._spots)

    def observe(self, frame: StampedFrame, state: GameState, fight_since: int | None) -> None:
        """Count how long each close dot has sat still in a fight. fight_since is None outside FIGHT."""
        if state.enemy_present:
            self.reset()
            return
        if fight_since is None:
            for *_, info in self._candidates:
                info.counted_at = None
        read = state.enemy_nearby_frame_id
        if read is None or read <= self._read_id or state.minimap_enemy_dots is None:
            return
        self._read_id = read
        counting = fight_since is not None and read >= fight_since + self.latency_frames
        now = frame.timestamp
        unmatched = list(self._candidates)
        for dot in state.minimap_enemy_dots.dots:
            if (dot.band not in self.router.target_bands
                    or math.hypot(dot.dx, dot.dy) > self.router.settings.engage_radius_px):
                continue
            near = [(math.hypot(dot.dx - x, dot.dy - y), i) for i, (x, y, _) in enumerate(unmatched)]
            distance, i = min(near, default=(math.inf, 0))
            if distance > self.settings.match_px:
                self._candidates.append([dot.dx, dot.dy, _Info(dot.band, dot.area, now)])
                candidate = self._candidates[-1]
            else:
                candidate = unmatched.pop(i)
            info = candidate[2]
            info.seen_at = now
            if not counting:
                continue
            if info.counted_at is not None:
                gap = now - info.counted_at
                info.collected = info.collected + gap if gap <= self.settings.miss_seconds else 0.0
            info.counted_at = now
        self._candidates[:] = [candidate for candidate in self._candidates
                               if now - candidate[2].seen_at <= self.settings.forget_seconds]
        for candidate in list(self._candidates):
            # The sum of frame steps falls a rounding error short of the threshold.
            if candidate in self._candidates and candidate[2].collected >= self.settings.seconds - 1e-6:
                self._mark(frame, candidate)

    def _mark(self, frame: StampedFrame, candidate: list[Any]) -> None:
        x, y, info = candidate
        blocked = self.router.walled(frame, (x, y))
        self._spots.append([x, y, frame.timestamp + self.settings.blocked_seconds if blocked else math.inf])
        self._candidates[:] = [other for other in self._candidates
                               if math.hypot(other[0] - x, other[1] - y) > self.settings.ignore_px]
        self._log(frame, "fake_enemy", offset=[round(x, 1), round(y, 1)], band=info.band, area=info.area,
                  walls_blocked=blocked)
        self.router.save_stuck(frame, "fake")
        self.router.roam_requested = True
