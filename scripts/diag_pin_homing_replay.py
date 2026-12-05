from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from framework.interfaces import StampedFrame
from d4_bot.detectors.minimap_pin import MinimapPinDetector
from d4_bot.navigation_config import validate_pin_homing_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay minimap pin bearings without capture or controller")
    parser.add_argument("frames_dir", type=Path)
    args = parser.parse_args()

    config_dir = REPO_ROOT / "configs"
    config = yaml.safe_load((config_dir / "navigation.yaml").read_text(encoding="utf-8-sig"))["navigation"]
    validate_pin_homing_config(config)
    template = Path(config["minimap_pin_template_path"])
    if not template.is_absolute():
        template = config_dir / template
    detector = MinimapPinDetector(config, template)

    paths = sorted(path for path in args.frames_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise RuntimeError(f"no image frames found in {args.frames_dir}")
    for path in paths:
        digits = "".join(char for char in path.stem if char.isdigit())
        if not digits:
            raise ValueError(f"frame filename does not contain an id: {path.name}")
        frame_id = int(digits)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise RuntimeError(f"failed to load frame '{path}'")
        result = detector.update(StampedFrame(frame_id=frame_id, timestamp=0.0, frame=image))
        offset = None
        bearing = None
        distance = None
        if result.pin_position is not None:
            offset = (
                result.pin_position[0] - config["minimap_center_x"],
                result.pin_position[1] - config["minimap_center_y"],
            )
            bearing = math.degrees(math.atan2(offset[1], offset[0]))
            distance = math.hypot(*offset)
        print(
            f"{path.stem}: pin_visible={result.pin_visible} pin_position={result.pin_position} "
            f"offset={offset} bearing_degrees={bearing} distance={distance}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
