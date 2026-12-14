"""Print baseline red-dot features and min/median/max summaries from recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from d4_bot.detectors import load_rois
from d4_bot.detectors.minimap_enemy_dots import MinimapEnemyDotsDetector


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("area", "center_h", "center_s", "center_v", "blob_v",
            "ring_contrast", "ring_h", "ring_s", "ring_v")


def blob_features(image: np.ndarray, detector: MinimapEnemyDotsDetector) -> list[dict[str, float]]:
    """Measure each accepted red component against its Euclidean 3-6 px ring."""
    x, y, width, height = detector.roi
    hsv = cv2.cvtColor(image[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)
    band = next(band for band in detector.bands if band.name == "red")
    lo, hi = band.hue_range
    ranges = ((lo, hi),) if lo <= hi else ((lo, 179), (0, hi))
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, (lower, band.saturation_min, band.value_min), (upper, 255, 255))
    _, labels, _, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    rows = []
    for dot in detector.detect(image).dots:
        if dot.band != "red":
            continue
        cx, cy = dot.dx + detector.center[0], dot.dy + detector.center[1]
        index = 1 + int(np.argmin(np.sum((centroids[1:] - (cx, cy)) ** 2, axis=1)))
        component = labels == index
        distance = cv2.distanceTransform((~component).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        ring = hsv[(distance > 3) & (distance <= 6)]
        if not len(ring):
            raise ValueError(f"empty ring around red blob at {(cx, cy)}")
        center = hsv[round(cy), round(cx)]
        blob_v = float(hsv[component, 2].mean())
        ring_v = float(ring[:, 2].mean())
        angles = ring[:, 0].astype(float) * (2 * np.pi / 180)
        hue = float(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()) * (180 / (2 * np.pi)) % 180)
        rows.append(dict(zip(
            ("dx", "dy", *FEATURES),
            (dot.dx, dot.dy, dot.area, *map(float, center), blob_v,
             blob_v - ring_v, hue, float(ring[:, 1].mean()), ring_v),
        )))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    if args.first < 0 or args.step < 1 or (args.last is not None and args.last < args.first):
        parser.error("invalid frame range or step")
    config = yaml.safe_load((ROOT / "configs" / "detectors" / "minimap_enemy_dots.yaml").read_text())
    for band in config["bands"]:
        band.pop("mean_value_min", None)
    roi = tuple(load_rois(ROOT / "configs" / "rois.yaml")["minimap"])
    detector = MinimapEnemyDotsDetector(roi, config)
    for recording in args.recordings:
        paths = sorted((recording / "frames").glob("frame_*.jpg"))
        paths = [p for p in paths if int(p.stem.split("_")[-1]) >= args.first
                 and (args.last is None or int(p.stem.split("_")[-1]) <= args.last)][::args.step]
        if not paths:
            parser.error(f"no frames found in {recording}")
        rows = []
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"could not read {path}")
            for row in blob_features(image, detector):
                rows.append(row)
                print(json.dumps({"recording": recording.name, "frame": path.stem, **row}))
        print(json.dumps({
            "recording": recording.name, "event": "summary", "frames": len(paths), "blobs": len(rows),
            "features": {key: [float(value) for value in np.percentile([r[key] for r in rows], [0, 50, 100])]
                         for key in FEATURES} if rows else {},
        }))


if __name__ == "__main__":
    main()
