from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from d4_bot.detectors import build_detectors, load_rois
from d4_bot.detectors.map_hover import MapHoverDetector, MapHoverResult
from d4_bot.detectors.map_icons import MapIconsDetector
from d4_bot.health import load_health_config
from d4_bot.state import GameStateUpdater
from framework.contrib.detection import ScreenModeResult
from framework.contrib.text import EasyOcrEngine, TextEngine
from framework.interfaces import StampedFrame


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
FRAMES = ROOT / "frames" / "wl_w1_map_pan_whisper" / "frames"
CITY_FRAMES = ROOT / "frames" / "wl_w1c_city_card" / "frames"
LOOP04_FRAMES = ROOT / "frames" / "loop_04" / "frames"
LOOP05_FRAMES = ROOT / "frames" / "loop_05" / "frames"


def recorded(number: int, folder: Path = FRAMES) -> np.ndarray:
    path = folder / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip(f"recorded frame not available: {path}")
    image = cv2.imread(str(path))
    assert image is not None
    return image


def settings() -> dict:
    return yaml.safe_load((CONFIG / "detectors" / "map_hover.yaml").read_text(encoding="utf-8"))


def detector(
    config: dict | None = None, *, text_engine: TextEngine | None = None, season: str | None = None,
) -> MapHoverDetector:
    return MapHoverDetector(
        config or settings(), load_rois(CONFIG / "rois.yaml"), ROOT, text_engine=text_engine, season=season,
    )


def measure(image: np.ndarray) -> MapHoverResult:
    result = detector().update(StampedFrame(0, 0.0, image))
    assert result is not None
    return result


@pytest.mark.parametrize(("number", "reticle", "kind"), [
    (1799, True, "whisper"), (3957, True, "whisper"), (5575, True, "whisper"),
    (3990, True, "whisper"),
    (5815, True, "whisper"), (6235, True, "whisper"), (6594, True, "whisper"),
    (7373, True, "waypoint"), (481, True, None), (1440, True, None), (5784, True, None),
    (100, False, None), (7493, False, None), (7524, False, None), (8000, False, None),
])
def test_recorded_frames(number: int, reticle: bool, kind: str | None) -> None:
    result = measure(recorded(number))
    print(number, result)
    assert result.reticle_present is reticle
    assert result.card_kind == kind
    assert (result.card_rect is not None) is (kind is not None)
    assert (result.header_x is not None) is (kind is not None)
    assert (result.title, result.objective, result.expiry) == (None, None, None)


@pytest.mark.parametrize("number", [387, 483, 580, 677, 774])
def test_recorded_tall_waypoint(number: int) -> None:
    result = measure(recorded(number, CITY_FRAMES))
    assert result.card_kind == "waypoint" and not result.ambiguous
    assert result.header_x in (1104, 1105)
    assert result.waypoint_score >= 0.98 and result.structure_score >= 0.75
    assert result.card_rect is not None
    x, y, w, h = result.card_rect
    assert 930 <= x <= 933 and y == 55 and 445 <= w <= 449 and h == 522


@pytest.mark.parametrize("number", [96, 193, 290, 870, 967, 1064])
def test_recorded_city_no_card(number: int) -> None:
    result = measure(recorded(number, CITY_FRAMES))
    assert result.card_kind is None and result.card_rect is None and not result.ambiguous


PAN03_FRAMES = ROOT / "frames" / "map_pan_03" / "frames"
W1D_FRAMES = ROOT / "frames" / "wl_w1d_fight_icon" / "frames"


@pytest.mark.parametrize("number", [485, 500, 513, 514, 530, 540, 553, 556])
def test_recorded_dungeon_card_is_other_with_rect(number: int) -> None:
    # "Dungeon - Refuge of the Lost" card at the reticle; no known header word or action glyph.
    result = measure(recorded(number, PAN03_FRAMES))
    assert result.reticle_present and result.card_kind == "other" and not result.ambiguous
    assert result.card_rect is not None
    x, y, w, h = result.card_rect
    assert 728 <= x <= 735 and 215 <= y <= 221 and 390 <= w <= 400 and 286 <= h <= 294
    assert (result.title, result.objective, result.expiry) == (None, None, None)


@pytest.mark.parametrize(("folder", "number"), [
    *((PAN03_FRAMES, n) for n in (222, 250, 280, 310, 340, 370, 400, 430, 462)),
    (W1D_FRAMES, 300), (W1D_FRAMES, 800), (FRAMES, 1000), (FRAMES, 3000), (FRAMES, 4500),
])
def test_reticle_only_frames_have_no_other_card(folder: Path, number: int) -> None:
    result = measure(recorded(number, folder))
    assert result.reticle_present
    assert result.card_kind is None and result.card_rect is None


PAN06_FRAMES = ROOT / "frames" / "map_pan_06" / "frames"


def _assert_fools_quarry(result: MapHoverResult) -> None:
    # "Waypoint / Fool's Quarry" with a SERVICES row; the header word sits about 68 px below the card top.
    assert result.reticle_present and result.card_kind == "waypoint" and not result.ambiguous
    assert result.card_rect is not None
    x, y, w, h = result.card_rect
    assert 696 <= x <= 704 and 138 <= y <= 141 and 437 <= w <= 445 and 364 <= h <= 368


@pytest.mark.parametrize("number", [715, 730, 750, 770, 785, 790, 799, 800, 822])
def test_recorded_services_waypoint_card(number: int) -> None:
    _assert_fools_quarry(measure(recorded(number, PAN06_FRAMES)))


@pytest.mark.slow
def test_recorded_services_waypoint_card_every_frame() -> None:
    config = settings()
    config["cadence"] = 1
    d = detector(config)
    for number in range(715, 823):
        result = d.update(StampedFrame(number, number / 60, recorded(number, PAN06_FRAMES)))
        assert result is not None
        _assert_fools_quarry(result)


def test_services_waypoint_uses_header_word_on_generic_rect() -> None:
    # f750: the layout-specific waypoint path rejects the card; the header word on the generic rect decides.
    d = detector()
    image = recorded(750, PAN06_FRAMES)
    assert d._panel(image, "waypoint", (869, 207))[1] is None
    rect, trimmed = d._find_other(image)
    word = d._header_word(image, rect if rect is not None else trimmed)
    assert word is not None and word[1] == (869, 207)
    assert measure(image).header_x == 869


def test_header_word_must_be_centred_on_the_panel() -> None:
    image = np.full((1080, 1920, 3), (120, 140, 150), dtype=np.uint8)
    cv2.rectangle(image, (740, 200), (1140, 500), (90, 95, 100), 8)
    image[204:497, 744:1137] = 28
    word = cv2.imread(str(ROOT / "configs" / "templates" / "map_hover" / "waypoint.png"))
    shifted = image.copy()
    image[150:176, 889:991] = word
    result = measure(image)
    assert result.card_kind == "waypoint" and result.header_x == 889
    assert result.card_rect is not None and result.card_rect[1] == 150 - 68
    shifted[150:176, 760:862] = word
    assert measure(shifted).card_kind == "other"


def test_known_kind_keeps_priority_over_other() -> None:
    result = measure(recorded(5815))
    assert result.card_kind == "whisper"
    result = measure(recorded(483, CITY_FRAMES))
    assert result.card_kind == "waypoint"


@pytest.fixture(scope="module")
def real_text_engine() -> TextEngine:
    engine = EasyOcrEngine(gpu=False)
    engine.warmup()
    return engine


@pytest.mark.parametrize(("number", "title"), [
    (1060, "Cull Cultists"),
    (2780, "Cull Lycander Wildlife"),
])
def test_flame_whisper_card_and_title(number: int, title: str, real_text_engine: TextEngine) -> None:
    config = settings()
    config["text"] = {"enabled": True, "cadence": 1}
    d = detector(config, text_engine=real_text_engine, season="s14")
    image = recorded(number, LOOP04_FRAMES)
    header, position = d._match(image, d.whisper, d.whisper.roi)
    assert header >= d.whisper.threshold
    result = d.update(StampedFrame(0, 0, image))
    assert result is not None and result.card_kind == "whisper"
    assert result.title == title
    assert result.card_rect is not None and result.header_x == position[0]


@pytest.mark.parametrize("number", [1050, 1650, 1995, 2250])
def test_loop05_cull_regions(number: int, real_text_engine: TextEngine) -> None:
    config = settings()
    config["text"] = {"enabled": True, "cadence": 1}
    d = detector(config, text_engine=real_text_engine, season="s14")
    assert d._text_reader is not None
    clock = iter(float(i) for i in range(100))
    d._text_reader._clock = lambda: next(clock)
    result = d.update(StampedFrame(0, 0, recorded(number, LOOP05_FRAMES)))
    assert result is not None and result.card_kind == "whisper"
    assert result.title and result.title.startswith("Cull ")
    assert result.objective and "Slay" in result.objective
    assert result.expiry and "Whisper" in result.expiry


def test_non_cull_whisper_keeps_visual_kind(real_text_engine: TextEngine) -> None:
    config = settings()
    config["text"] = {"enabled": True, "cadence": 1}
    d = detector(config, text_engine=real_text_engine, season="s14")
    image = recorded(898, ROOT / "frames" / "loop_01" / "frames")
    result = d.update(StampedFrame(0, 0, image))
    assert result is not None and result.card_kind == "whisper" and result.kind_source == "visual"
    assert result.title and "Scavenger" in result.title


@pytest.mark.slow
@pytest.mark.parametrize("number,before,after", [
    *[(n, "7 Minutes", "7 Minutes") for n in (1216, 1217, 1218, 1219, 1756, 1757, 2170, 2171, 2172)],
    *[(n, "56 Minutes", "56 Minutes") for n in (2788, 2789)],
    *[(n, "Hour 7 Minutes", "1 Hour 7 Minutes") for n in (14854, 14855)],
    *[(n, None, None) for n in (34174, 34175, 53413, 53414)],
])
def test_loop10_expiry_upscale_replay(number, before, after, real_text_engine):
    image = recorded(number, ROOT / "frames" / "loop_10" / "frames")
    results = []
    for native in (True, False):
        config = settings()
        config["cadence"] = 1
        config["text"] = {"enabled": True, "cadence": 1}
        d = detector(config, text_engine=real_text_engine, season="s14")
        reader = d._text_reader
        assert reader is not None
        if native:
            region = reader._regions["expiry"]
            reader._regions["expiry"] = replace(region, profile=tuple(
                step for step in region.profile if step[0] != "upscale"))
        clock = iter(float(i) for i in range(100))
        reader._clock = lambda: next(clock)
        result = d.update(StampedFrame(number, number / 60, image))
        assert result is not None and result.card_kind == "whisper"
        results.append(result)
    if before is not None:
        assert results[0].expiry == f"Whisper expires in {before}"
    if after is not None:
        assert results[1].expiry == f"Whisper expires in {after}"
    else:
        assert results[1].expiry and any(char.isdigit() for char in results[1].expiry)
    assert results[0].title == results[1].title
    assert results[0].objective == results[1].objective


def test_title_proof_promotes_other_and_reads_whisper_regions() -> None:
    class Engine:
        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            return {40: "  cUlL  X", 75: "Slay X: 0/10", 70: "Whisper expires in 10 Minutes"}[image.shape[0]], 1.0
    config = settings()
    config["text"] = {"enabled": True, "cadence": 1}
    d = detector(config, text_engine=Engine(), season="s14")
    assert d._text_reader is not None
    clock = iter(float(i) for i in range(100))
    d._text_reader._clock = lambda: next(clock)
    image = recorded(513, PAN03_FRAMES)
    rect, _ = d._find_other(image)
    assert rect is not None
    x, y, _, _ = rect
    image[y + 270:y + 280, x + 50:x + 100] = (0, 130, 230)
    result = d.update(StampedFrame(0, 0, image))
    assert result is not None and result.card_kind == "whisper" and result.kind_source == "title"
    assert result.title == "  cUlL  X" and result.objective == "Slay X: 0/10"
    assert result.expiry == "Whisper expires in 10 Minutes"


def test_title_proof_survives_title_cache_and_rate_limit() -> None:
    class Engine:
        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            return "Cull X", 1.0
    config = settings()
    config["text"] = {"enabled": True, "cadence": 3}
    d = detector(config, text_engine=Engine(), season="s14")
    assert d._text_reader is not None
    time = [0.0]
    d._text_reader._clock = lambda: time[0]
    image = recorded(513, PAN03_FRAMES)
    for frame_id in (0, 3, 6, 9):
        time[0] = frame_id / 10
        result = d.update(StampedFrame(frame_id, time[0], image))
        assert result is not None and result.kind_source == "title"


@pytest.mark.parametrize("value", [None, [], [""], [3], "Cull"])
def test_invalid_whisper_title_prefixes(value: object) -> None:
    config = settings()
    config["whisper_title_prefixes"] = value
    with pytest.raises(ValueError, match="whisper_title_prefixes"):
        detector(config)


def test_cinder_corner_is_recorded_crop() -> None:
    spec = settings()["corner_cinder"]
    x, y, w, h = spec["crop"]
    template = cv2.imread(str(ROOT / spec["template"]))
    assert np.array_equal(template, recorded(1060, LOOP04_FRAMES)[y:y + h, x:x + w])


def test_flame_header_action_and_corner_without_panel_are_absent() -> None:
    source = recorded(1060, LOOP04_FRAMES)
    image = np.zeros_like(source)
    for x, y, w, h in ((1110, 90, 90, 25), (971, 494, 27, 27), (978, 602, 25, 35)):
        image[y:y + h, x:x + w] = source[y:y + h, x:x + w]
    assert measure(image).card_kind is None


@pytest.mark.parametrize(("folder", "number"), [
    ("loop_02", 1501), ("loop_02", 2581),
    ("loop_04", 2821), ("loop_04", 2881),
])
def test_flame_corner_with_varying_background(folder: str, number: int) -> None:
    image = recorded(number, ROOT / "frames" / folder / "frames")
    assert measure(image).card_kind == "whisper"


@pytest.mark.parametrize(("folder", "number", "not_kind"), [
    (CITY_FRAMES, 483, "whisper"),
    (ROOT / "frames" / "loop_01" / "frames", 830, "whisper"),
])
def test_nonwhisper_cards_do_not_become_whispers(folder: Path, number: int, not_kind: str) -> None:
    assert measure(recorded(number, folder)).card_kind != not_kind


def test_synthetic_dark_panel_is_other_and_flat_map_is_not() -> None:
    image = np.full((1080, 1920, 3), (120, 140, 150), dtype=np.uint8)
    assert measure(image).card_kind is None
    cv2.rectangle(image, (740, 200), (1140, 500), (90, 95, 100), 8)
    image[204:497, 744:1137] = 28
    result = measure(image)
    assert result.card_kind == "other" and result.card_rect is not None
    x, y, w, h = result.card_rect
    assert abs(x - 740) <= 6 and abs(w - 400) <= 10 and h >= 280
    covering = image.copy()
    # A panel over the reticle is not a hover card.
    covering[:] = (120, 140, 150)
    cv2.rectangle(covering, (700, 300), (1100, 650), (90, 95, 100), 8)
    covering[304:647, 704:1097] = 28
    assert measure(covering).card_kind is None


@pytest.mark.parametrize("number", [820, 830])
def test_fading_tall_waypoint_keeps_tall_rectangle(number: int) -> None:
    result = measure(recorded(number, CITY_FRAMES))
    assert result.card_kind == "waypoint" and result.card_rect is not None
    assert result.card_rect[1] == 55 and result.card_rect[3] == 522


@pytest.mark.parametrize("background", [0, 45, 130])
def test_pasted_tall_waypoint_card(background: int) -> None:
    source = recorded(483, CITY_FRAMES)
    image = np.full_like(source, background)
    image[55:577, 931:1378] = source[55:577, 931:1378]
    assert measure(image).card_kind == "waypoint"


def test_tall_waypoint_header_without_panel_is_absent() -> None:
    source = recorded(483, CITY_FRAMES)
    image = np.zeros_like(source)
    image[90:116, 1104:1206] = source[90:116, 1104:1206]
    result = measure(image)
    assert result.waypoint_score > 0.99
    assert result.card_kind is None and result.card_rect is None


def test_tall_waypoint_template_is_recorded_crop() -> None:
    spec = settings()["waypoint_tall"]
    template = cv2.imread(str(ROOT / spec["template"]))
    x, y, w, h = spec["crop"]
    assert np.array_equal(template, recorded(483, CITY_FRAMES)[y:y + h, x:x + w])


def test_tall_waypoint_header_action_and_corner_without_panel_are_absent() -> None:
    source = recorded(483, CITY_FRAMES)
    image = np.zeros_like(source)
    for x, y, w, h in ((1104, 90, 102, 26), (971, 501, 27, 27), (955, 557, 20, 20)):
        image[y:y + h, x:x + w] = source[y:y + h, x:x + w]
    assert measure(image).card_kind is None


def test_tall_waypoint_with_whisper_header_is_ambiguous() -> None:
    source = recorded(483, CITY_FRAMES)
    whisper = recorded(5815)
    image = np.zeros_like(source)
    image[55:577, 931:1378] = source[55:577, 931:1378]
    image[90:115, 1390:1480] = whisper[90:115, 1160:1250]
    result = measure(image)
    assert result.ambiguous and result.card_kind is None and result.card_rect is None


def test_tall_word_ambiguity_uses_its_own_threshold() -> None:
    config = settings()
    config["waypoint_tall"]["threshold"] = 1.0
    whisper, city = recorded(5815), recorded(387, CITY_FRAMES)
    image = np.zeros_like(whisper)
    image[61:664, 1006:1406] = whisper[61:664, 1006:1406]
    image[180:206, 900:1002] = city[90:116, 1105:1207]
    d = detector(config)
    score, _ = d._match(image, d.waypoint_tall, d.waypoint_tall.roi)
    assert 0.8 < score < 1.0
    result = d.update(StampedFrame(0, 0, image))
    assert result is not None and result.card_kind == "whisper" and not result.ambiguous


def test_tall_card_marks_icons_under_panel_occluded() -> None:
    image = recorded(483, CITY_FRAMES)
    template = cv2.imread(str(ROOT / "configs" / "templates" / "map_icons" / "city_plain.png"),
                          cv2.IMREAD_UNCHANGED)
    assert template is not None
    h, w = template.shape[:2]
    area = image[340:340 + h, 1200:1200 + w]
    mask = template[:, :, 3] != 0
    area[mask] = template[:, :, :3][mask]
    hover = measure(image)
    assert hover.card_kind == "waypoint" and hover.card_rect is not None
    icon_config = yaml.safe_load((CONFIG / "detectors" / "map_icons.yaml").read_text(encoding="utf-8"))
    icons = MapIconsDetector(icon_config, load_rois(CONFIG / "rois.yaml"), ROOT)
    result = icons.update(StampedFrame(0, 0, image))
    assert result is not None
    marked = icons.with_card(result, hover.card_rect)
    assert any(c.kind == "city" and abs(c.cx - 1214) <= 1 and abs(c.cy - 355) <= 1 and c.occluded
               for c in marked.candidates)

    class Screen:
        last_inference_frame_id = 0
        mounted_evidence: tuple[str, ...] = ()

        def update(self, frame: StampedFrame) -> ScreenModeResult:
            return ScreenModeResult("MAP", "MAP", ())

    updater = GameStateUpdater({"screen_mode": Screen(), "map_hover": detector(), "map_icons": icons},
                               load_health_config(CONFIG, "s09"))
    state = updater.update(StampedFrame(0, 0, image))
    assert state.map_icons is not None
    assert any(c.kind == "city" and abs(c.cx - 1214) <= 1 and abs(c.cy - 355) <= 1 and c.occluded
               for c in state.map_icons.candidates)


@pytest.mark.parametrize("background", [0, 45, 130])
@pytest.mark.parametrize(("kind", "number", "roi"), [
    ("whisper", 5815, (1006, 61, 400, 603)),
    ("waypoint", 7373, (695, 139, 450, 365)),
])
def test_pasted_cards_on_backgrounds(kind: str, number: int, roi: tuple[int, int, int, int], background: int) -> None:
    source = recorded(number)
    image = np.full_like(source, background)
    x, y, w, h = roi
    image[y:y + h, x:x + w] = source[y:y + h, x:x + w]
    assert measure(image).card_kind == kind


def test_card_outside_whisper_band_is_absent() -> None:
    source = recorded(5815)
    image = np.zeros_like(source)
    image[61:664, 500:900] = source[61:664, 1006:1406]
    assert measure(image).card_kind is None


def test_header_word_without_panel_is_absent() -> None:
    source = recorded(5815)
    image = np.zeros_like(source)
    image[90:115, 1160:1250] = source[90:115, 1160:1250]
    result = measure(image)
    assert result.whisper_score > 0.99
    assert result.card_kind is None


def test_header_glyph_and_corner_without_panel_are_absent() -> None:
    source = recorded(5815)
    image = np.zeros_like(source)
    image[90:115, 1160:1250] = source[90:115, 1160:1250]
    image[521:548, 1021:1048] = source[521:548, 1021:1048]
    image[644:664, 1006:1026] = source[644:664, 1006:1026]
    assert measure(image).card_kind is None


def test_simultaneous_cards_are_ambiguous() -> None:
    whisper, waypoint = recorded(5815), recorded(7373)
    image = np.zeros_like(whisper)
    image[139:504, 695:1145] = waypoint[139:504, 695:1145]
    image[61:664, 1006:1406] = whisper[61:664, 1006:1406]
    result = measure(image)
    assert result.ambiguous
    assert result.card_kind is None and result.card_rect is None


def test_reticle_over_bright_icon() -> None:
    config = settings()
    template = cv2.imread(str(ROOT / config["reticle"]["template"]), cv2.IMREAD_UNCHANGED)
    image = np.full((1080, 1920, 3), 100, dtype=np.uint8)
    x, y, w, h = config["reticle"]["crop"]
    image[y + 22:y + 62, x + 22:x + 62] = 255
    area = image[y:y + h, x:x + w]
    mask = template[:, :, 3] != 0
    area[mask] = template[:, :, :3][mask]
    assert measure(image).reticle_present


def test_two_chevrons_are_not_a_reticle() -> None:
    config = settings()
    template = cv2.imread(str(ROOT / config["reticle"]["template"]), cv2.IMREAD_UNCHANGED)
    image = np.full((1080, 1920, 3), 100, dtype=np.uint8)
    x, y, w, h = config["reticle"]["crop"]
    area = image[y:y + h, x:x + w]
    mask = template[:, :, 3] != 0
    mask[24:57, :] = False
    area[mask] = template[:, :, :3][mask]
    assert not measure(image).reticle_present


@pytest.mark.parametrize("brightness", [150, 200, 255])
def test_uniform_bright_background_is_not_a_reticle(brightness: int) -> None:
    image = np.full((1080, 1920, 3), brightness, dtype=np.uint8)
    assert not measure(image).reticle_present


@pytest.mark.parametrize(("key", "field", "value"), [
    ("whisper", "roi", "missing"), ("whisper", "crop", [0, 0, 0, 1]),
    ("waypoint", "template", "missing.png"), ("reticle", "scales", [0]),
    ("waypoint_tall", "roi", "missing"), ("waypoint_tall", "template", "missing.png"),
    ("corner_cinder", "template", "missing.png"), ("corner_cinder", "threshold", float("nan")),
    ("action", "threshold", float("nan")), ("text", "enabled", "yes"),
    ("text", "cadence", 0),
    ("other", "search", [0, 0, 0, 10]), ("other", "width_min", 600), ("other", "edge_min", 0),
    ("other", "dark_fraction_min", 1.5), ("other", "min_edge_run", True),
    ("other", "header_above", -1), ("other", "header_below", True), ("other", "header_margin_x", 1.5),
    ("other", "header_center_tolerance", None),
])
def test_invalid_config(key: str, field: str, value: object) -> None:
    config = deepcopy(settings())
    config[key][field] = value
    with pytest.raises(ValueError):
        detector(config)


def test_enabled_text_requires_engine_and_season() -> None:
    config = settings()
    config["text"]["enabled"] = True
    with pytest.raises(ValueError, match="text_engine and season"):
        detector(config)


def test_enabled_text_reads_anchored_regions() -> None:
    class Engine:
        def __init__(self) -> None:
            self.shapes: list[tuple[int, ...]] = []

        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            self.shapes.append(image.shape)
            return f"line {image.shape[0]}", 1.0

    config = settings()
    config["text"] = {"enabled": True, "cadence": 3}
    engine = Engine()
    d = detector(config, text_engine=engine, season="s09")
    assert d._text_reader is not None
    times = iter(float(i) for i in range(100))
    d._text_reader._clock = lambda: next(times)
    first = d.update(StampedFrame(0, 0, recorded(5815)))
    assert first is not None and (first.title, first.objective, first.expiry) == (
        "line 40", "line 75", "line 70",
    )
    moved = d.update(StampedFrame(3, 0, recorded(1799)))
    assert moved is not None and moved.title == "line 40" and moved.objective == "line 75"
    assert (40, 360) in engine.shapes and (75, 360) in engine.shapes and (70, 720) in engine.shapes
    reads = len(engine.shapes)
    d.text_enabled = False
    no_text = d.update(StampedFrame(6, 0, recorded(5815)))
    assert no_text is not None and no_text.title is None and no_text.objective is None
    assert len(engine.shapes) == reads


def test_enabled_text_reads_tall_waypoint_title() -> None:
    class Engine:
        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            return "Kurast Bazaar", 1.0

    config = settings()
    config["text"] = {"enabled": True, "cadence": 3}
    d = detector(config, text_engine=Engine(), season="s09")
    result = d.update(StampedFrame(0, 0, recorded(483, CITY_FRAMES)))
    assert result is not None and result.card_kind == "waypoint"
    assert result.title == "Kurast Bazaar"
    assert result.objective is None and result.expiry is None


def test_enabled_text_reads_other_card_title_only() -> None:
    class Engine:
        def __init__(self) -> None:
            self.images: list[np.ndarray] = []

        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            self.images.append(image)
            return "Refuge of the Lost", 1.0

    config = settings()
    config["text"] = {"enabled": True, "cadence": 3}
    engine = Engine()
    d = detector(config, text_engine=engine, season="s09")
    image = recorded(513, PAN03_FRAMES)
    result = d.update(StampedFrame(0, 0, image))
    assert result is not None and result.card_kind == "other" and result.card_rect is not None
    assert result.title == "Refuge of the Lost" and result.objective is None and result.expiry is None
    assert len(engine.images) == 1 and engine.images[0].shape[:2] == (40, 360)
    x, y, w, _ = result.card_rect
    expected = image[y + 55:y + 95, x + (w - 360) // 2:x + (w - 360) // 2 + 360]
    assert np.array_equal(engine.images[0], cv2.cvtColor(expected, cv2.COLOR_BGR2GRAY))


def test_factory_text_uses_vocabulary_and_season_override() -> None:
    class Engine:
        def read(self, image: np.ndarray, allowlist: str | None) -> tuple[str, float]:
            return "wejinhani", 1.0

    detectors = build_detectors(
        CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"),
        {"detectors": {"map_hover": {"text": {"enabled": True}}}},
        include=["map_hover"], text_engine=Engine(), season="s09",
    )
    d = detectors["map_hover"]
    assert isinstance(d, MapHoverDetector)
    result = d.update(StampedFrame(0, 0, recorded(7373)))
    assert result is not None and result.title == "Wejinhani"


def test_detector_factory_and_state_mode_gate() -> None:
    d = build_detectors(CONFIG / "detectors", load_rois(CONFIG / "rois.yaml"), {}, include=["map_hover"])

    class Screen:
        last_inference_frame_id = 0
        mounted_evidence: tuple[str, ...] = ()
        mode = "MAP"

        def update(self, frame: StampedFrame) -> ScreenModeResult:
            self.last_inference_frame_id = frame.frame_id
            return ScreenModeResult(self.mode, self.mode, ())

    screen = Screen()
    updater = GameStateUpdater({"screen_mode": screen, **d}, load_health_config(CONFIG, "s09"))
    image = recorded(5815)
    state = updater.update(StampedFrame(0, 0, image))
    assert state.map_hover is not None and state.map_hover.card_kind == "whisper"
    assert state.map_hover_frame_id == 0
    cached = updater.update(StampedFrame(1, 0, image))
    assert cached.map_hover == state.map_hover and cached.map_hover_frame_id == 0
    screen.mode = "IN_WORLD"
    assert updater.update(StampedFrame(2, 0, image)).map_hover is None
