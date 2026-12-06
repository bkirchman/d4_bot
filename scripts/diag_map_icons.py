from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import yaml

from d4_bot.detectors import load_rois
from d4_bot.detectors.map_icons import MapIconsDetector
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("--first", type=int, default=1400)
    parser.add_argument("--last", type=int, default=7200)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()
    if args.first < 0 or args.last < args.first or args.step < 1:
        parser.error("invalid frame range or step")
    configs = ROOT / "configs"
    config = yaml.safe_load((configs / "detectors" / "map_icons.yaml").read_text(encoding="utf-8"))
    config["cadence"] = 1
    detector = MapIconsDetector(config, load_rois(configs / "rois.yaml"), ROOT)
    counts: dict[str, Counter[int]] = {
        f"{kind}.{state}": Counter()
        for kind in ("waypoint", "city", "whisper_fight") for state in ("plain", "selected")
    }
    active: dict[str, list[int]] = {name: [] for name in counts}
    samples = missing = capped = 0
    for number in range(args.first, args.last + 1, args.step):
        path = args.frames / f"frame_{number:08}.jpg"
        if not path.exists():
            missing += 1
            continue
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"failed to load frame: {path}")
        result = detector.update(StampedFrame(number, float(number), image))
        assert result is not None
        samples += 1
        capped += len(result.candidates) == config["max_candidates"]
        for name, histogram in counts.items():
            kind, state = name.split(".")
            count = sum(c.kind == kind and c.state == state for c in result.candidates)
            histogram[count] += 1
            if count:
                active[name].append(number)
    print(f"samples={samples} missing={missing} capped={capped} step={args.step}")
    for name in counts:
        runs: list[tuple[int, int]] = []
        for number in active[name]:
            if runs and number == runs[-1][1] + args.step:
                runs[-1] = (runs[-1][0], number)
            else:
                runs.append((number, number))
        print(f"{name} histogram={dict(sorted(counts[name].items()))} ranges={runs}")


if __name__ == "__main__":
    main()
