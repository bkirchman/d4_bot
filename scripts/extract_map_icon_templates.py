from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("waypoint_frames", type=Path)
    parser.add_argument("city_frames", type=Path)
    parser.add_argument("--fight-frames", type=Path,
                        default=ROOT / "frames" / "wl_w1d_fight_icon" / "frames")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs" / "detectors" / "map_icons.yaml").read_text(encoding="utf-8"))
    for kind, state, frames, number in (
        ("waypoint", "plain", args.waypoint_frames, 7373),
        ("waypoint", "selected", args.waypoint_frames, 7373),
        ("city", "plain", args.city_frames, 96),
        ("city", "selected", args.city_frames, 387),
        ("whisper_fight", "plain", args.fight_frames, 299),
        ("whisper_fight", "selected", args.fight_frames, 1047),
    ):
        spec = config[kind][state]
        path = frames / f"frame_{number:08}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"failed to load frame: {path}")
        x, y, w, h = spec["crop"]
        crop = image[y:y + h, x:x + w]
        if crop.shape[:2] != (h, w):
            raise ValueError(f"{kind}.{state} crop does not fit frame")
        if kind == "whisper_fight":
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[2:-2, 2:-2] = 255
        elif kind == "waypoint" and state == "plain":
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(mask, (13, 13), 11, 255, -1)
            mask[15:, :] = 0
        else:
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, (80, 35, 100), (110 if kind == "waypoint" else 105, 255, 255))
        output = ROOT / spec["template"]
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), np.dstack((crop, mask))):
            raise OSError(f"failed to write template: {output}")


if __name__ == "__main__":
    main()
