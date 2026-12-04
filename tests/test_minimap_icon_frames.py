from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest
import yaml

from d4_bot.detectors import load_rois
from d4_bot.detectors.minimap_enemy_dots import MinimapEnemyDotsDetector


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs" / "detectors" / "minimap_enemy_dots.yaml").read_text())


def _detectors(roi: tuple[int, int, int, int]) -> tuple[MinimapEnemyDotsDetector, MinimapEnemyDotsDetector]:
    bands = [{key: value for key, value in band.items() if key != "icon_min_area"} for band in CONFIG["bands"]]
    return MinimapEnemyDotsDetector(roi, CONFIG), MinimapEnemyDotsDetector(roi, {**CONFIG, "bands": bands})


@pytest.mark.parametrize("run", ["m2_r1_nav_fight", "combat_run_13"])
def test_recorded_frames_preserve_nearby_signal(run: str) -> None:
    directory = ROOT / "frames" / run / "frames"
    paths = sorted(path for path in directory.glob("frame_*.jpg") if int(path.stem.split("_")[-1]) % 30 == 0)
    if not paths:
        pytest.skip(f"recorded frames not present: {directory}")
    roi = tuple(load_rois(ROOT / "configs" / "rois.yaml")["minimap"])
    filtered, legacy = _detectors(roi)
    differences = []
    ignored = []
    for path in paths:
        image = cv2.imread(str(path))
        assert image is not None, f"could not read {path}"
        old, new = legacy.detect(image), filtered.detect(image)
        if new.icons_ignored:
            ignored.append((path.name, new.icons_ignored))
        if (old.dots_in_radius, old.present) != (new.dots_in_radius, new.present):
            differences.append((path.name, old.dots_in_radius, old.present, new.dots_in_radius, new.present))
    print(f"{run}: sampled={len(paths)} ignored={ignored} differences={differences}")
    assert not differences


def test_clear_run_minimap_icon_samples() -> None:
    directory = ROOT / "frames" / "clear_run_09"
    events_path = directory / "clear_events.jsonl"
    if not events_path.exists() or not (directory / "minimap").is_dir():
        pytest.skip(f"clear run samples not present: {directory}")
    events = [
        event for event in (json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines())
        if event.get("event") == "minimap_sample" and event["frame_id"] >= 228
    ]
    assert events
    filtered, legacy = _detectors((0, 0, 290, 210))
    counts = {}
    log_differences = []
    for event in events:
        frame_id = event["frame_id"]
        path = directory / "minimap" / f"frame_{frame_id}.png"
        image = cv2.imread(str(path))
        assert image is not None, f"could not read {path}"
        old, new = legacy.detect(image), filtered.detect(image)
        removed = sum(
            dot.band == "orange" and dot.area >= 42
            and dot.dx ** 2 + dot.dy ** 2 <= CONFIG["radius_px"] ** 2
            for dot in old.dots
        )
        assert new.icons_ignored >= 2, frame_id
        assert new.dots_in_radius == old.dots_in_radius - removed, frame_id
        counts[frame_id] = (event["dots_in_radius"], new.dots_in_radius, new.icons_ignored, removed)
        if old.dots_in_radius != event["dots_in_radius"]:
            log_differences.append((frame_id, event["dots_in_radius"], old.dots_in_radius))
        if 228 <= frame_id <= 978 or 1233 <= frame_id <= 1308:
            assert removed == 1, frame_id
            assert new.dots_in_radius == event["dots_in_radius"] - 1, frame_id
    assert counts[228][:2] == (3, 2)
    assert counts[288][:2] == (1, 0)
    print(f"clear_run_09: sampled={len(events)} examples="
          f"{[(n, counts[n]) for n in (228, 258, 288, 963, 1023, 1188, 1233)]} "
          f"logged_vs_crop_differences={log_differences}")
