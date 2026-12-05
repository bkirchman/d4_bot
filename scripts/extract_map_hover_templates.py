from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("--city-frames", type=Path, default=ROOT / "frames" / "wl_w1c_city_card" / "frames")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "configs" / "detectors" / "map_hover.yaml").read_text(encoding="utf-8"))
    sources = {
        "reticle": 1440, "whisper": 5815, "waypoint": 7373, "action": 5815,
        "corner": 5815, "waypoint_corner": 7373, "waypoint_tall": 483,
    }
    for name, number in sources.items():
        frames = args.city_frames if name == "waypoint_tall" else args.frames
        frame_path = frames / f"frame_{number:08}.jpg"
        image = cv2.imread(str(frame_path))
        if image is None:
            raise ValueError(f"failed to load frame: {frame_path}")
        x, y, width, height = config[name]["crop"]
        crop = image[y:y + height, x:x + width]
        if crop.shape[:2] != (height, width):
            raise ValueError(f"{name} crop does not fit in frame")
        if name == "reticle":
            mask = np.zeros((height, width), dtype=np.uint8)
            mask[:20, 20:64] = 255
            mask[24:57, :17] = 255
            mask[24:57, 67:] = 255
            mask[65:, 20:64] = 255
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            mask[gray < 155] = 0
            crop = np.dstack((crop, mask))
        path = ROOT / config[name]["template"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), crop):
            raise OSError(f"failed to write template: {path}")


if __name__ == "__main__":
    main()
