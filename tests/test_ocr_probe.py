from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import ocr_probe


@pytest.mark.parametrize(
    ("left", "right", "distance", "normalized"),
    [("", "", 0, 0), ("kitten", "sitting", 3, 3 / 7), ("abc", "", 3, 1),
     ("same", "same", 0, 0), ("abc", "ABC", 3, 1)],
)
def test_distance(left: str, right: str, distance: int, normalized: float) -> None:
    assert ocr_probe.levenshtein(left, right) == distance
    assert ocr_probe.normalized_distance(left, right) == pytest.approx(normalized)


def test_percentile() -> None:
    assert ocr_probe.percentile([10, 0, 20], 50) == 10
    assert ocr_probe.percentile([0, 10], 95) == pytest.approx(9.5)
    assert ocr_probe.percentile([9], 95) == 9
    with pytest.raises(ValueError):
        ocr_probe.percentile([], 50)
    with pytest.raises(ValueError):
        ocr_probe.percentile([1], 101)


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, dict]:
    frame = tmp_path / "frame.png"
    frame.write_bytes(b"placeholder")
    item = {"id": "sample", "kind": "label", "frame": "frame.png", "roi": [1, 2, 3, 4], "expected": "TEST"}
    return tmp_path, item


def test_load_corpus(corpus: tuple[Path, dict]) -> None:
    root, item = corpus
    path = root / "corpus.yaml"
    path.write_text(yaml.safe_dump([item]), encoding="utf-8")
    entries = ocr_probe.load_corpus(path, root)
    assert entries == [ocr_probe.CorpusEntry("sample", "label", root / "frame.png", (1, 2, 3, 4), "TEST")]


@pytest.mark.parametrize("key", ["id", "kind", "frame", "roi", "expected"])
def test_corpus_missing_key(corpus: tuple[Path, dict], key: str) -> None:
    root, item = corpus
    del item[key]
    path = root / "corpus.yaml"
    path.write_text(yaml.safe_dump([item]), encoding="utf-8")
    with pytest.raises(ValueError, match=f"missing required key '{key}'"):
        ocr_probe.load_corpus(path, root)


@pytest.mark.parametrize("roi", [[1, 2, 3], [1, 2, 3, 4.0], [1, True, 3, 4], [-1, 0, 3, 4], [0, 0, 0, 1]])
def test_corpus_invalid_roi(corpus: tuple[Path, dict], roi: list) -> None:
    root, item = corpus
    item["roi"] = roi
    path = root / "corpus.yaml"
    path.write_text(yaml.safe_dump([item]), encoding="utf-8")
    with pytest.raises(ValueError, match="ROI"):
        ocr_probe.load_corpus(path, root)


def test_corpus_missing_frame(corpus: tuple[Path, dict]) -> None:
    root, item = corpus
    item["frame"] = "missing.png"
    path = root / "corpus.yaml"
    path.write_text(yaml.safe_dump([item]), encoding="utf-8")
    with pytest.raises(ValueError, match="frame file not found"):
        ocr_probe.load_corpus(path, root)


def test_preprocess_variants() -> None:
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    image[1:3, 2:4, 2] = 255
    variants = ocr_probe.preprocess(image)
    assert {name: result.shape for name, result in variants.items()} == {
        "raw": (4, 5, 3), "gray": (4, 5), "gray_2x": (8, 10),
        "gray_3x_otsu": (12, 15), "red_3x_otsu": (12, 15),
    }
    assert all(result.dtype == np.uint8 for result in variants.values())
    assert set(np.unique(variants["gray_3x_otsu"])).issubset({0, 255})
    assert set(np.unique(variants["red_3x_otsu"])).issubset({0, 255})


def test_unavailable_adapter_reports_reason_without_throwing(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    def missing(name: str):
        raise ImportError("test missing module")

    monkeypatch.setattr(ocr_probe.importlib, "import_module", missing)
    adapter = ocr_probe.RapidOCRAdapter(False)
    assert not ocr_probe.engine_status(adapter)
    output = capsys.readouterr().out
    assert "unavailable: test missing module (install: python -m pip install rapidocr_onnxruntime)" in output
