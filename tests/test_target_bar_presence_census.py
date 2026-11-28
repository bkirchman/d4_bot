from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "target_bar_presence_census.py"


def test_census_counts_every_frame_and_limits_verbose_output(tmp_path: Path) -> None:
    config_dir = REPO_ROOT / "configs"
    rois = yaml.safe_load((config_dir / "rois.yaml").read_text(encoding="utf-8"))
    cfg = yaml.safe_load(
        (config_dir / "detectors" / "target_bar_presence.yaml").read_text(encoding="utf-8")
    )
    x, y, width, height = rois[cfg["roi"]]
    blank = np.zeros((y + height, x + width, 3), dtype=np.uint8)
    bar = blank.copy()
    bar[y + 2 : y + 2 + cfg["min_row_gap"], x : x + cfg["min_run"] + 20] = 255

    for name in ("verbose", "quiet"):
        frames = tmp_path / name / "frames"
        frames.mkdir(parents=True)
        assert cv2.imwrite(str(frames / "present.jpg"), bar)
        assert cv2.imwrite(str(frames / "absent.jpg"), blank)
    (tmp_path / "empty").mkdir()

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path), "--verbose-folders", "verbose"],
        text=True,
        capture_output=True,
        check=True,
    )

    assert "empty: present=0 absent=0 total=0" in result.stdout
    assert "quiet: present=1 absent=1 total=2" in result.stdout
    assert "verbose: present=1 absent=1 total=2" in result.stdout
    assert "verbose/present.jpg: present=True run_length=" in result.stdout
    assert "verbose/absent.jpg: present=False run_length=None" in result.stdout
    assert "quiet/present.jpg" not in result.stdout


def test_census_reports_unreadable_frame(tmp_path: Path) -> None:
    frames = tmp_path / "broken" / "frames"
    frames.mkdir(parents=True)
    (frames / "bad.jpg").write_bytes(b"not an image")

    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path)],
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    assert "failed to load frame image" in result.stderr


def test_census_reports_missing_root(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path / "missing")],
        text=True,
        capture_output=True,
    )

    assert result.returncode != 0
    assert "census root is not a directory" in result.stderr
