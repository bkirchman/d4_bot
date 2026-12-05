from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import yaml

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.map_hover import MapHoverDetector
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()
    if args.step < 1:
        parser.error("--step must be positive")
    config_dir = ROOT / "configs"
    rois = load_rois(config_dir / "rois.yaml")
    config = yaml.safe_load((config_dir / "detectors" / "map_hover.yaml").read_text(encoding="utf-8"))
    config["cadence"] = 1
    hover = MapHoverDetector(config, rois, ROOT)
    screen = build_detectors(config_dir / "detectors", rois, {}, include=["screen_mode"])["screen_mode"]
    start = end = None
    current = None
    rects: list[tuple[int, int, int, int]] = []

    def report() -> None:
        if start is None or current is None:
            return
        bounds = None if not rects else tuple((min(v), max(v)) for v in zip(*rects))
        print(f"{start}-{end}: reticle={current[0]} kind={current[1]} rect_ranges={bounds}", flush=True)

    for path in sorted(args.frames.glob("frame_*.jpg")):
        number = int(path.stem.removeprefix("frame_"))
        if number % args.step:
            continue
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"failed to load frame: {path}")
        frame = StampedFrame(number, float(number), image)
        mode = screen.update(frame)
        result = hover.update(frame)
        assert result is not None
        state = (
            result.reticle_present if mode is not None and mode.mode == "MAP" else False,
            result.card_kind if mode is not None and mode.mode == "MAP" else None,
        )
        if state != current or (end is not None and number != end + args.step):
            report()
            start, current, rects = number, state, []
        end = number
        if state[1] is not None and result.card_rect is not None:
            rects.append(result.card_rect)
    report()


if __name__ == "__main__":
    main()
