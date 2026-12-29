"""Offline scoring of minimap wall reading on recordings. No controller input.

    python scripts/diag_minimap_walls.py frames/helltide_run_02 [...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from d4_bot.detectors import build_detectors, load_rois  # noqa: E402
from d4_bot.detectors.minimap_enemy_dots import MinimapEnemyDotsDetector  # noqa: E402
from d4_bot.minimap_walls import find_route, minimap_shift, planning_mask, read_walls  # noqa: E402
from d4_bot.minimap_walls_config import load_minimap_walls_config, load_minimap_walls_values  # noqa: E402

CONFIG_DIR = ROOT / "configs"


def timed(function, *args):
    start = time.perf_counter()
    result = function(*args)
    return result, 1000 * (time.perf_counter() - start)


class Scorer:
    def __init__(self) -> None:
        self.config = load_minimap_walls_config(CONFIG_DIR)
        self.diag = load_minimap_walls_values(CONFIG_DIR)["diag"]
        rois = load_rois(CONFIG_DIR / "rois.yaml")
        screen = build_detectors(CONFIG_DIR / "detectors", rois, {}, include=("screen_mode",))
        self.screen = screen["screen_mode"].detector
        dots = yaml.safe_load((CONFIG_DIR / "detectors" / "minimap_enemy_dots.yaml").read_text())
        self.dots = MinimapEnemyDotsDetector(rois["minimap"], dots)

    def load(self, run: Path, number: int) -> np.ndarray | None:
        image = cv2.imread(str(run / "frames" / f"frame_{number:08}.jpg"))
        if image is None or self.screen(image).raw_mode != "IN_WORLD":
            return None
        return image

    def nearest_dot(self, image: np.ndarray) -> tuple[float, float] | None:
        dots = self.dots.detect(image).dots
        return (dots[0].dx, dots[0].dy) if dots else None

    def walked(self, run: Path, last: int) -> list[dict]:
        """Place where the player walks next onto the start frame's minimap."""
        step = self.diag["walk_step_frames"]
        shifts: dict[int, tuple[float, float]] = {}
        previous, previous_number = None, None
        for number in range(1, last + 1, step):
            image = self.load(run, number)
            if image is not None and previous is not None:
                dx, dy, confidence = minimap_shift(previous, image, self.config)
                if confidence >= self.diag["shift_min_confidence"]:
                    shifts[previous_number] = (dx, dy)
            previous, previous_number = image, number
        samples = []
        tolerance = self.diag["floor_tolerance_px"]
        for start in range(1, last + 1, self.diag["walk_start_every_frames"]):
            image = self.load(run, start)
            if image is None:
                continue
            wall_map = read_walls(image, self.config)
            height, width = wall_map.wall.shape
            to_floor = cv2.distanceTransform(wall_map.wall.astype(np.uint8), cv2.DIST_L2, 5)
            x, y = wall_map.origin
            spots = floor = near = 0
            number = start
            while number in shifts and number - start < self.diag["walk_to_frames"]:
                # The map scrolls opposite to the player.
                x, y = x - shifts[number][0], y - shifts[number][1]
                number += step
                column, row = round(x), round(y)
                if (number - start < self.diag["walk_from_frames"] or not (0 <= column < width and 0 <= row < height)
                        or math.dist((x, y), wall_map.origin) <= self.config.player_radius_px):
                    continue
                spots += 1
                floor += not wall_map.wall[row, column]
                near += to_floor[row, column] <= tolerance
            samples.append({"frame": start, "clarity": wall_map.clarity, "readable": wall_map.readable,
                            "spots": spots, "floor": int(floor), "near": int(near)})
        return samples

    def stuck(self, run: Path) -> list[dict]:
        log = run / "farm.jsonl"
        if not log.exists():
            return []
        events = []
        for line in log.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event") != "stuck_event" or not event.get("bearing"):
                continue
            image = self.load(run, event["frame_id"])
            if image is None:
                continue
            wall_map = read_walls(image, self.config)
            bearing = event["bearing"]
            length = math.hypot(*bearing)
            ox, oy = wall_map.origin
            ahead = any(
                wall_map.wall[round(oy + d * bearing[1] / length), round(ox + d * bearing[0] / length)]
                for d in range(self.diag["wall_ahead_px"] + 1)
            )
            record = {"frame": event["frame_id"], "readable": wall_map.readable, "wall_ahead": bool(ahead)}
            goal = self.nearest_dot(image)
            if goal is not None:
                route = find_route(wall_map, goal, self.config)
                record["route"] = route is not None
                if route is not None:
                    record["ratio"] = route.length / max(1.0, math.hypot(*goal))
            events.append(record)
        return events

    def sample(self, run: Path, last: int) -> tuple[list[dict], list[float], list[float]]:
        frames, read_ms, route_ms = [], [], []
        for number in range(1, last + 1, self.diag["sample_every_frames"]):
            image = self.load(run, number)
            if image is None:
                continue
            wall_map, elapsed = timed(read_walls, image, self.config)
            read_ms.append(elapsed)
            goal = self.nearest_dot(image)
            if goal is not None:
                route_ms.append(timed(find_route, wall_map, goal, self.config)[1])
            frames.append({"frame": number, "clarity": wall_map.clarity, "readable": wall_map.readable})
        return frames, read_ms, route_ms

    def annotate(self, run: Path, number: int, out: Path) -> str | None:
        image = self.load(run, number)
        if image is None:
            return None
        wall_map = read_walls(image, self.config)
        scale = self.diag["image_scale"]
        x, y, width, height = self.config.roi
        canvas = cv2.resize(image[y:y + height, x:x + width], None, fx=scale, fy=scale,
                            interpolation=cv2.INTER_CUBIC)
        wall = cv2.resize(wall_map.wall.astype(np.uint8), None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_NEAREST)
        cv2.drawContours(canvas, cv2.findContours(wall, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0],
                         -1, (255, 255, 0), 1)
        goal = self.stuck_bearing(run, number) or self.nearest_dot(image)
        route = None

        def point(offset):
            return (round((wall_map.origin[0] + offset[0]) * scale), round((wall_map.origin[1] + offset[1]) * scale))

        if goal is not None:
            route = find_route(wall_map, goal, self.config)
            cv2.line(canvas, point((0, 0)), point(goal), (0, 0, 255), 2)
            cv2.circle(canvas, point(goal), 3 * scale, (0, 0, 255), 2)
        if route is not None:
            cv2.polylines(canvas, [np.array([point(p) for p in route.points], np.int32)], False, (0, 200, 0), 3)
            cv2.circle(canvas, point(route.waypoint), 2 * scale, (0, 200, 0), -1)
        label = f"{run.name} {number} clarity={wall_map.clarity:.2f} readable={wall_map.readable}"
        if goal is not None and route is None:
            label += " NO ROUTE"
        cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        path = out / f"{run.name}_{number:08}.png"
        cv2.imwrite(str(path), canvas)
        return path.name

    def stuck_bearing(self, run: Path, number: int) -> tuple[float, float] | None:
        log = run / "farm.jsonl"
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                if event.get("event") == "stuck_event" and event["frame_id"] == number and event.get("bearing"):
                    return tuple(event["bearing"])
        return None


def share(part: int, whole: int) -> float | None:
    return round(100 * part / whole, 1) if whole else None


def percentiles(values: list[float]) -> list[float]:
    return [round(float(np.percentile(values, q)), 1) for q in (50, 95)] if values else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "frames" / "_logs" / "walls")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scorer = Scorer()
    results, candidates, all_read, all_route = {}, [], [], []
    for run in args.runs:
        last = max(int(path.stem.split("_")[1]) for path in (run / "frames").glob("frame_*.jpg"))
        frames, read_ms, route_ms = scorer.sample(run, last)
        walked, stuck = scorer.walked(run, last), scorer.stuck(run)
        all_read += read_ms
        all_route += route_ms
        candidates += [(entry["clarity"], run, entry["frame"]) for entry in frames if entry["readable"]]
        readable = [entry for entry in walked if entry["readable"]]
        spots = sum(entry["spots"] for entry in readable)
        routed = [event for event in stuck if event.get("route")]
        summary = {
            "frames": len(frames),
            "unreadable_pct": share(sum(not entry["readable"] for entry in frames), len(frames)),
            "walked_spots": spots,
            "floor_pct": share(sum(entry["floor"] for entry in readable), spots),
            "near_floor_pct": share(sum(entry["near"] for entry in readable), spots),
            "stuck_events": len(stuck),
            "stuck_wall_ahead": sum(event["wall_ahead"] for event in stuck),
            "stuck_with_dot": sum("route" in event for event in stuck),
            "stuck_routed": len(routed),
            "stuck_ratio_median_max": [round(float(np.median([e["ratio"] for e in routed])), 2),
                                       round(max(e["ratio"] for e in routed), 2)] if routed else [],
            "read_ms_p50_p95": percentiles(read_ms),
            "route_ms_p50_p95": percentiles(route_ms),
        }
        print(run.name, json.dumps(summary))
        results[run.name] = {"summary": summary, "frames": frames, "walked": walked, "stuck": stuck}
    print("all read_ms", percentiles(all_read), "route_ms", percentiles(all_route))

    by_name = {run.name: run for run in args.runs}
    images = []
    for name, numbers in scorer.diag["image_frames"].items():
        if name in by_name:
            images += [scorer.annotate(by_name[name], number, args.out) for number in numbers]
    chosen: list[tuple[str, int]] = []
    for _, run, number in sorted(candidates, key=lambda item: item[0]):
        if len(images) + len(chosen) >= scorer.diag["image_count"]:
            break
        # Spread the hardest frames over different places.
        if all(name != run.name or abs(number - other) > 600 for name, other in chosen):
            chosen.append((run.name, number))
    images += [scorer.annotate(by_name[name], number, args.out) for name, number in chosen]
    results["images"] = images
    (args.out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print("images", images)


if __name__ == "__main__":
    main()
