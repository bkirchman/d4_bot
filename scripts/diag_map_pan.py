from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.map_pan import MapPanDetector, MapPanResult
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]
SPANS = {
    "W1": ("wl_w1_map_pan_whisper", {
        "zoom_out": (740, 870), "zoom_in": (980, 1020),
        "left_tap": (1580, 1630), "f1640_1660": (1640, 1660),
        "f1620_1700": (1620, 1700), "right_tap": (2420, 2480),
        "left_hold": (2989, 3127), "requested_3060_3110": (3060, 3110),
        "right_hold": (3251, 3389),
    }),
    "W1c": ("wl_w1c_city_card", {"city_card": (1, 1161)}),
    "W1d": ("wl_w1d_fight_icon", {"fight_icon": (1, 2992)}),
}


def report(label: str, spans: dict[str, tuple[int, int]], results: dict[int, MapPanResult]) -> None:
    print(label, flush=True)
    for name, (first, last) in spans.items():
        selected = [results[n] for n in range(first, last + 1) if n in results]
        valid = [r for r in selected if r.valid]
        print(f"  {name} f{first}-{last}: dx={sum(r.dx for r in valid):.2f} "
              f"dy={sum(r.dy for r in valid):.2f} valid={len(valid)}/{len(selected)}", flush=True)
    runs: list[list[MapPanResult]] = []
    for number, result in sorted(results.items()):
        if result.valid and math.hypot(result.dx, result.dy) >= 1:
            if not runs or runs[-1][-1].frame_id != number - result.span_frames:
                runs.append([])
            runs[-1].append(result)
    runs.sort(key=lambda run: sum(math.hypot(r.dx, r.dy) for r in run), reverse=True)
    for run in runs[:10]:
        print(f"  motion f{run[0].frame_id}-{run[-1].frame_id}: "
              f"dx={sum(r.dx for r in run):.2f} dy={sum(r.dy for r in run):.2f} "
              f"path={sum(math.hypot(r.dx, r.dy) for r in run):.2f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay map-pan recordings and sum valid map motion.")
    parser.add_argument("--recording", choices=list(SPANS), action="append",
                        help="recording to replay; repeat to select multiple (default: all)")
    parser.add_argument("--cadence", type=int, default=None, help="override configured detector cadence")
    args = parser.parse_args()
    if args.cadence is not None and args.cadence < 1:
        parser.error("--cadence must be positive")
    cv2.setNumThreads(2)
    config_dir = ROOT / "configs"
    rois = load_rois(config_dir / "rois.yaml")
    for label in args.recording or SPANS:
        folder, spans = SPANS[label]
        recording = ROOT / "frames" / folder
        overrides = {"detectors": {"map_pan": {"cadence": args.cadence}}} if args.cadence is not None else {}
        detector = build_detectors(config_dir / "detectors", rois, overrides, include=["map_pan"])["map_pan"]
        assert isinstance(detector, MapPanDetector)
        wanted = {n for start, end in spans.values() for n in range(max(1, start - detector.cadence), end + 1)}
        results: dict[int, MapPanResult] = {}
        seen: set[int] = set()
        with (recording / "actions.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                metadata = json.loads(line)
                number = metadata["frame_id"]
                if number not in wanted:
                    continue
                path = recording / "frames" / f"frame_{number:08}.jpg"
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError(f"failed to load frame: {path}")
                seen.add(number)
                result = detector.update(StampedFrame(number, metadata["timestamp"], image))
                if result is not None:
                    results[number] = result
        missing = wanted - seen
        if missing:
            raise ValueError(f"{label} missing {len(missing)} frames, first: {min(missing)}")
        print(f"cadence={detector.cadence}; sums include complete measurement intervals ending in each span")
        report(label, spans, results)


if __name__ == "__main__":
    main()
