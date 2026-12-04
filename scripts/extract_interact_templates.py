from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frame", type=Path)
    args = parser.parse_args()
    image = cv2.imread(str(args.frame))
    if image is None:
        raise ValueError(f"failed to load frame: {args.frame}")
    config = yaml.safe_load((ROOT / "configs" / "detectors" / "interact_label.yaml").read_text(encoding="utf-8"))
    for name in ("title", "prompt"):
        x, y, width, height = config[name]["crop"]
        crop = image[y:y + height, x:x + width]
        if crop.shape[:2] != (height, width):
            raise ValueError(f"{name} crop does not fit in frame")
        path = ROOT / config[name]["template"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), crop):
            raise OSError(f"failed to write template: {path}")


if __name__ == "__main__":
    main()
