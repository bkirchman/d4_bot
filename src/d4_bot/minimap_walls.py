"""Walls, routes and scroll read from the minimap. Offsets are minimap px from the player, y down."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np

from d4_bot.minimap_walls_config import MinimapWallsConfig


Offset = tuple[float, float]


@dataclass(frozen=True, slots=True)
class WallMap:
    wall: np.ndarray
    clarity: float
    readable: bool
    origin: tuple[int, int]
    edge_share: float = 0.0


@dataclass(frozen=True, slots=True)
class Route:
    points: tuple[Offset, ...]
    length: float
    waypoint: Offset


def _crop(frame_image: np.ndarray, config: MinimapWallsConfig) -> np.ndarray:
    x, y, width, height = config.roi
    return frame_image[y:y + height, x:x + width]


def _disk(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def _ignored_mask(crop: np.ndarray, config: MinimapWallsConfig) -> np.ndarray:
    """Enemy dots (with outlines) and the player arrow."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    dots = np.zeros(crop.shape[:2], dtype=np.uint8)
    for color in config.dot_colors:
        low, high = color.hue_range
        for lower, upper in ((low, high),) if low <= high else ((low, 179), (0, high)):
            dots |= cv2.inRange(hsv, np.array((lower, color.saturation_min, color.value_min)),
                                np.array((upper, 255, 255)))
    if config.dot_dilate_px:
        dots = cv2.dilate(dots, _disk(config.dot_dilate_px))
    height, width = crop.shape[:2]
    cv2.circle(dots, (width // 2, height // 2), config.player_radius_px, 255, -1)
    return dots > 0


def _outline_mask(crop: np.ndarray, config: MinimapWallsConfig, grow: int) -> np.ndarray:
    """Near-black icon outlines, without large areas of dark terrain."""
    outlines = (crop.max(axis=2) < config.outline_value_max).astype(np.uint8)
    outlines &= 1 - cv2.morphologyEx(outlines, cv2.MORPH_OPEN, _disk(config.outline_open_px))
    if grow:
        outlines = cv2.dilate(outlines, _disk(grow))
    return outlines > 0


def read_walls(frame_image: np.ndarray, config: MinimapWallsConfig) -> WallMap:
    crop = _crop(frame_image, config)
    green = cv2.medianBlur(crop[:, :, 1], config.blur_kernel)
    ignored = _ignored_mask(crop, config)
    values = green[~ignored]
    threshold, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = values <= threshold
    # Otsu separability (0-1). A raw brightness gap rates some faint maps above clear dim ones.
    clarity = 0.0
    if dark.any() and not dark.all():
        share = float(dark.mean())
        gap = float(values[~dark].mean() - values[dark].mean())
        clarity = share * (1 - share) * gap * gap / float(values.var())
    # An icon outline read as wall can seal a narrow passage, so it counts as floor. It stays in the
    # clarity sample: leaving it out rates faint maps almost as high as clear ones.
    floor = ignored | _outline_mask(crop, config, config.outline_dilate_px)

    def opened(excluded: np.ndarray) -> np.ndarray:
        mask = ((green <= threshold) & ~excluded).astype(np.uint8)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((config.open_kernel,) * 2, np.uint8))

    wall = opened(floor)
    # Faint maps turn the ripple overlay into ragged walls, which can still split well by brightness.
    # Measured before outlines are cut out: that punches holes in dim terrain between hatch lines.
    whole = opened(ignored)
    edge_share = float((whole - cv2.erode(whole, np.ones((3, 3), np.uint8))).mean())
    height, width = green.shape
    readable = clarity >= config.clarity_min and edge_share <= config.wall_edge_max
    return WallMap(wall > 0, clarity, readable, (width // 2, height // 2), edge_share)


def pale_floor(frame_image: np.ndarray, wall_map: WallMap, config: MinimapWallsConfig) -> np.ndarray | None:
    """Floor much less red than the floor around the player: outside the Helltide. None if there is none near."""
    crop = _crop(frame_image, config)
    blurred = cv2.medianBlur(crop, config.blur_kernel).astype(np.int16)
    redness = blurred[:, :, 2] - blurred[:, :, 1]
    floor = ~wall_map.wall & ~_ignored_mask(crop, config)
    height, width = floor.shape
    ys, xs = np.ogrid[:height, :width]
    ox, oy = wall_map.origin
    near = floor & (np.hypot(xs - ox, ys - oy) <= config.router.roam_floor_radius_px)
    if not near.any():
        return None
    pale = floor & (redness < config.router.roam_floor_ratio * float(np.median(redness[near])))
    # White and grey map icons are pale too; a small patch away from the edge is one of those.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(pale.astype(np.uint8), connectivity=8)
    left, top, w, h, area = stats.T
    keep = ((area >= config.router.roam_pale_min_area) | (left == 0) | (top == 0)
            | (left + w == width) | (top + h == height))
    keep[0] = False
    return keep[labels]


def planning_mask(
    wall_map: WallMap, config: MinimapWallsConfig, extra_blocked: Iterable[tuple[float, float, float]] = (),
) -> np.ndarray:
    """Walls inflated by the margin, with a small free area around the player."""
    mask = wall_map.wall.astype(np.uint8)
    if config.wall_margin_px:
        mask = cv2.dilate(mask, _disk(config.wall_margin_px))
    ox, oy = wall_map.origin
    cv2.circle(mask, (ox, oy), config.player_free_px, 0, -1)
    # Learned spots go on after the free area: they are usually right next to the player.
    for dx, dy, radius in extra_blocked:
        cv2.circle(mask, (round(ox + dx), round(oy + dy)), math.ceil(radius) + config.wall_margin_px, 1, -1)
    mask[oy, ox] = 0
    return mask > 0


def _clear(blocked: np.ndarray, start: Offset, end: Offset) -> bool:
    steps = max(1, math.ceil(2 * math.dist(start, end)))
    xs = np.rint(np.linspace(start[0], end[0], steps + 1)).astype(int)
    ys = np.rint(np.linspace(start[1], end[1], steps + 1)).astype(int)
    height, width = blocked.shape
    if xs.min() < 0 or ys.min() < 0 or xs.max() >= width or ys.max() >= height:
        return False
    return not blocked[ys, xs].any()


def straight_line_clear(
    wall_map: WallMap, goal_offset: Offset, config: MinimapWallsConfig,
    extra_blocked: Iterable[tuple[float, float, float]] = (),
) -> bool:
    ox, oy = wall_map.origin
    return _clear(planning_mask(wall_map, config, extra_blocked), (ox, oy), (ox + goal_offset[0], oy + goal_offset[1]))


def _astar(free: np.ndarray, start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]]:
    height, width = free.shape
    open_cells = free.tolist()
    diagonal = math.sqrt(2)
    moves = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, diagonal), (1, -1, diagonal), (-1, 1, diagonal), (-1, -1, diagonal))

    def remaining(x: int, y: int) -> float:
        dx, dy = abs(x - goal[0]), abs(y - goal[1])
        return max(dx, dy) + (diagonal - 1) * min(dx, dy)

    cost = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    queue = [(remaining(*start), 0.0, start)]
    while queue:
        _, spent, cell = heapq.heappop(queue)
        if cell == goal:
            path = [cell]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1]
        if spent > cost[cell]:
            continue
        x, y = cell
        for dx, dy, step in moves:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height) or not open_cells[ny][nx]:
                continue
            if dx and dy and not (open_cells[y][nx] and open_cells[ny][x]):
                continue  # no cutting through wall corners
            total = spent + step
            if total < cost.get((nx, ny), math.inf):
                cost[(nx, ny)] = total
                parent[(nx, ny)] = cell
                heapq.heappush(queue, (total + remaining(nx, ny), total, (nx, ny)))
    return []


def reachable_floor(
    wall_map: WallMap, config: MinimapWallsConfig, extra_blocked: Iterable[tuple[float, float, float]] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Offsets of the route-grid cells that can be walked to, and how far each is along the floor."""
    blocked = planning_mask(wall_map, config, extra_blocked)
    ox, oy = wall_map.origin
    cell, half = config.cell_px, config.cell_px // 2
    free = (~blocked[half::cell, half::cell]).tolist()
    rows, columns = len(free), len(free[0])
    start = (min(ox // cell, columns - 1), min(oy // cell, rows - 1))
    free[start[1]][start[0]] = True
    diagonal = math.sqrt(2)
    moves = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, diagonal), (1, -1, diagonal), (-1, 1, diagonal), (-1, -1, diagonal))
    cost = {start: 0.0}
    queue = [(0.0, start)]
    while queue:
        spent, (x, y) = heapq.heappop(queue)
        if spent > cost[(x, y)]:
            continue
        for dx, dy, step in moves:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < columns and 0 <= ny < rows) or not free[ny][nx]:
                continue
            if dx and dy and not (free[y][nx] and free[ny][x]):
                continue
            total = spent + step
            if total < cost.get((nx, ny), math.inf):
                cost[(nx, ny)] = total
                heapq.heappush(queue, (total, (nx, ny)))
    offsets = np.array([(half + cell * x - ox, half + cell * y - oy) for x, y in cost], dtype=float)
    return offsets, cell * np.array(list(cost.values()))


def find_route(
    wall_map: WallMap, goal_offset: Offset, config: MinimapWallsConfig,
    extra_blocked: Iterable[tuple[float, float, float]] = (),
) -> Route | None:
    blocked = planning_mask(wall_map, config, extra_blocked)
    height, width = blocked.shape
    ox, oy = wall_map.origin
    goal = (ox + goal_offset[0], oy + goal_offset[1])
    if not (0 <= round(goal[0]) < width and 0 <= round(goal[1]) < height):
        return None
    cell, half = config.cell_px, config.cell_px // 2
    free = ~blocked[half::cell, half::cell]
    start = (min(ox // cell, free.shape[1] - 1), min(oy // cell, free.shape[0] - 1))
    free[start[1], start[0]] = True

    ys, xs = np.nonzero(free)
    distances = np.hypot(half + cell * xs - goal[0], half + cell * ys - goal[1])
    nearest = int(np.argmin(distances))
    goal_blocked = bool(blocked[round(goal[1]), round(goal[0])])
    if distances[nearest] > (config.goal_snap_px if goal_blocked else cell):
        return None
    end = (int(xs[nearest]), int(ys[nearest]))
    # Without corner cutting, 8-connected reachability equals 4-connected reachability.
    _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    if labels[start[1], start[0]] != labels[end[1], end[0]]:
        return None

    cells = _astar(free, start, end)
    points = [(0.0, 0.0)] + [(float(half + cell * x - ox), float(half + cell * y - oy)) for x, y in cells[1:]]
    if not goal_blocked:
        if len(points) > 1:
            points.pop()
        points.append((float(goal_offset[0]), float(goal_offset[1])))
    elif len(points) == 1:
        points.append((float(half + cell * end[0] - ox), float(half + cell * end[1] - oy)))
    length = 0.0
    waypoint = points[1]
    for previous, point in zip(points, points[1:]):
        length += math.dist(previous, point)
        if length <= config.lookahead_px and _clear(blocked, (ox, oy), (ox + point[0], oy + point[1])):
            waypoint = point
    return Route(tuple(points), length, waypoint)


def minimap_shift(
    previous_image: np.ndarray, current_image: np.ndarray, config: MinimapWallsConfig,
) -> tuple[float, float, float]:
    """How far the map content scrolled between two frames: (dx, dy, confidence).

    Patches vote, so screen-fixed overlay lines that match "no movement" in
    some of them are outvoted. Confidence is the share of patches that agree.
    """
    previous, current = (_crop(image, config)[:, :, 1] for image in (previous_image, current_image))
    if not previous.shape == current.shape == (config.roi[3], config.roi[2]):
        return 0.0, 0.0, 0.0
    size, search = config.shift_patch_px, config.shift_search_px
    shifts = []
    for y in config.shift_patch_y:
        for x in config.shift_patch_x:
            patch = previous[y:y + size, x:x + size]
            if patch.std() < config.shift_patch_min_std:
                continue
            window = current[y - search:y + size + search, x - search:x + size + search]
            _, score, _, location = cv2.minMaxLoc(cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED))
            if score >= config.shift_match_min:
                shifts.append((location[0] - search, location[1] - search))
    if len(shifts) < config.shift_min_patches:
        return 0.0, 0.0, 0.0
    votes = np.array(shifts, dtype=float)
    kept = votes[np.hypot(*(votes - np.median(votes, axis=0)).T) <= config.shift_agree_px]
    if not len(kept):
        return 0.0, 0.0, 0.0
    dx, dy = kept.mean(axis=0)
    total = len(config.shift_patch_x) * len(config.shift_patch_y)
    return float(dx), float(dy), len(kept) / total
