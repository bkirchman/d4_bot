import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from diag_enemy_dots import blob_features
from test_minimap_enemy_dots import CONFIG, _detector


def test_blob_features_measures_component_and_three_to_six_pixel_ring():
    bands = [dict(band) for band in CONFIG["bands"]]
    bands[1].pop("mean_value_min")
    hsv = np.full((210, 290, 3), (5, 160, 100), dtype=np.uint8)
    hsv[100:103, 140:143] = (3, 180, 154)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    rows = blob_features(image, _detector(bands=bands))
    assert len(rows) == 1
    row = rows[0]
    assert row["area"] == 9
    assert (row["dx"], row["dy"]) == (-4, -4)
    assert row["center_h"] == pytest.approx(3, abs=1)
    assert row["center_s"] == pytest.approx(180, abs=1)
    assert row["center_v"] == row["blob_v"] == 154
    assert row["ring_v"] == 100
    assert row["ring_contrast"] == 54
    assert row["ring_h"] == pytest.approx(5, abs=1)
    assert row["ring_s"] == pytest.approx(160, abs=1)


def test_blob_features_empty_when_no_red():
    assert blob_features(np.zeros((210, 290, 3), dtype=np.uint8), _detector()) == []
