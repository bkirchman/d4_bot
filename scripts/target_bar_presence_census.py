from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from d4_bot.detectors import load_bordered_bar_detector, load_rois


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure target-bar presence across census frames")
    parser.add_argument("census_root", nargs="?", type=Path, default=REPO_ROOT / "frames" / "census")
    parser.add_argument("--verbose-folders", nargs="+", default=[], metavar="FOLDER")
    args = parser.parse_args()

    if not args.census_root.is_dir():
        raise FileNotFoundError(f"census root is not a directory: {args.census_root}")

    config_dir = REPO_ROOT / "configs"
    rois = load_rois(config_dir / "rois.yaml")
    detector = load_bordered_bar_detector(config_dir / "detectors" / "target_bar_presence.yaml", rois)
    verbose_folders = set(args.verbose_folders)

    for folder in sorted(path for path in args.census_root.iterdir() if path.is_dir()):
        present = 0
        absent = 0
        for frame_path in sorted((folder / "frames").glob("*.jpg")):
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"failed to load frame image: {frame_path}")
            result = detector.detector(frame)
            if result.present:
                present += 1
            else:
                absent += 1
            if folder.name in verbose_folders:
                print(f"{folder.name}/{frame_path.name}: present={result.present} run_length={result.run_length}")
        print(f"{folder.name}: present={present} absent={absent} total={present + absent}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
