from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import yaml

from framework.contrib.config import load_layered_config
from framework.contrib.content_loops import DetectorRegistry
from framework.contrib.detection import (
    BorderedBarDetector,
    ColorMatchDetector,
    FillLevelDetector,
    ModeRule,
    RoiMotionDetector,
    ScreenModeClassifier,
    TemplateMatchDetector,
)
from framework.contrib.ml import YoloDetector

from .minimap_pin import MinimapPinDetector
from .minimap_crow import MinimapCrowDetector
from .minimap_enemy_dots import MinimapEnemyDotsDetector
from .bordered_bar import CadencedBorderedBarDetector
from .cadence import CadencedDetector
from .fill_level import CadencedFillLevelDetector
from .screen_mode import CadencedScreenModeDetector
from .segment_bar import SegmentBarDetector
from .bar_fill import BarFillDetector
from .reward_dialog import RewardDialogDetector
from .teleport_dialog import TeleportDialogDetector
from .interact_label import InteractLabelDetector
from .interact_prompt import InteractPromptDetector
from .map_hover import MapHoverDetector
from .map_icons import MapIconsDetector
from .map_pan import MapPanDetector
from .map_legend import MapLegendDetector
from .phase_gate import PhaseGate

if TYPE_CHECKING:
    from d4_bot.state import GameState
    from framework.contrib.text import TextEngine


SUPPORTED_DETECTOR_TYPES = (
    "yolo", "roi_motion", "color_match", "template_match", "fill_level", "screen_mode", "bordered_bar", "dot_count",
    "segment_bar", "bar_fill", "reward_dialog", "teleport_dialog", "interact_label", "interact_prompt", "map_hover", "map_icons", "map_pan", "map_legend", "minimap_crow", "helltide_panel",
)


def build_detectors(
    detector_dir: str | Path,
    rois: dict[str, tuple[int, int, int, int]],
    season_overrides: dict[str, Any],
    include: Collection[str] | None = None,
    *,
    text_engine: TextEngine | None = None,
    season: str | None = None,
    phase_gate: PhaseGate | None = None,
) -> dict[str, object]:
    """Build configured detectors.

    ``phase_gate`` (opt-in, map-pan only) pauses map_hover, map_icons, map_legend, teleport_dialog and screen_mode
    while inactive; map_pan odometry and its internal detectors are never gated.
    """
    detector_path = Path(detector_dir)
    if not detector_path.exists():
        raise FileNotFoundError(f"detector directory not found: {detector_path}")

    config_paths = sorted(detector_path.glob("*.yaml"))
    if include is None:
        # Map detectors are reserved for an explicitly selected map-pan consumer.
        config_paths = [path for path in config_paths if path.stem not in ("map_hover", "map_icons", "map_pan", "map_legend", "teleport_dialog", "interact_prompt", "minimap_crow", "helltide_panel")]
    else:
        available = {path.stem for path in config_paths}
        for name in include:
            if name not in available:
                raise ValueError(f"unknown detector include name '{name}': no matching YAML in {detector_path}")
        config_paths = [path for path in config_paths if path.stem in include]

    config_dir = detector_path.parent
    detectors: dict[str, object] = {}
    for cfg_path in config_paths:
        cfg = _load_yaml_mapping(cfg_path)
        detector_name = cfg_path.stem

        override_cfg = _resolve_detector_override(season_overrides, detector_name)
        if override_cfg:
            cfg = _merge_dicts(cfg, override_cfg)

        detector_type = str(_require_key(cfg, "type", cfg_path))
        if detector_type not in SUPPORTED_DETECTOR_TYPES:
            raise ValueError(
                f"detector config '{cfg_path}' has unsupported type '{detector_type}'. "
                f"Supported types: {', '.join(SUPPORTED_DETECTOR_TYPES)}"
            )

        if detector_type == "helltide_panel":
            from d4_bot.helltide_panel import HelltidePanelReader

            if text_engine is None or season is None:
                raise ValueError("helltide_panel requires a text engine and season")
            detectors[detector_name] = HelltidePanelReader(config_dir, season, text_engine, cfg, rois)
            continue

        if detector_type == "screen_mode":
            cadence_value = _require_key(cfg, "cadence", cfg_path)
            if not isinstance(cadence_value, int) or isinstance(cadence_value, bool):
                raise ValueError(f"config '{cfg_path}' cadence must be an integer")
            detectors[detector_name] = _build_screen_mode(
                cfg, rois, cfg_path, config_dir, cadence_value, gate=phase_gate,
            )
            continue

        if detector_type == "bordered_bar":
            detectors[detector_name] = _build_bordered_bar(cfg, rois, cfg_path)
            continue

        if detector_type == "dot_count":
            roi = _resolve_roi(cfg, rois, cfg_path)
            if roi is None:
                raise ValueError(f"detector config '{cfg_path}' missing required key 'roi'")
            detectors[detector_name] = MinimapEnemyDotsDetector(roi, cfg)
            continue

        if detector_type == "minimap_crow":
            roi = _resolve_roi(cfg, rois, cfg_path)
            if roi is None:
                raise ValueError("minimap_crow requires an ROI")
            detectors[detector_name] = MinimapCrowDetector(roi, cfg, config_dir.parent)
            continue

        if detector_type == "reward_dialog":
            detectors[detector_name] = RewardDialogDetector(cfg, rois, config_dir.parent)
            continue

        if detector_type == "teleport_dialog":
            detectors[detector_name] = TeleportDialogDetector(cfg, rois, config_dir.parent, gate=phase_gate)
            continue

        if detector_type == "interact_label":
            detectors[detector_name] = InteractLabelDetector(cfg, rois, config_dir.parent)
            continue

        if detector_type == "interact_prompt":
            detectors[detector_name] = InteractPromptDetector(cfg, rois, config_dir.parent)
            continue

        if detector_type == "map_hover":
            detectors[detector_name] = MapHoverDetector(
                cfg, rois, config_dir.parent, text_engine=text_engine, season=season, gate=phase_gate,
            )
            continue

        if detector_type == "map_legend":
            roi = _resolve_roi(cfg, rois, cfg_path)
            if roi is None or text_engine is None:
                raise ValueError("map_legend requires an ROI and text engine")
            detectors[detector_name] = MapLegendDetector(roi, text_engine, cfg["cadence"], phase_gate)
            continue

        if detector_type == "map_icons":
            detectors[detector_name] = MapIconsDetector(cfg, rois, config_dir.parent, gate=phase_gate)
            continue

        if detector_type == "map_pan":
            screen_path = detector_path / "screen_mode.yaml"
            screen_cfg = _merge_dicts(_load_yaml_mapping(screen_path), _resolve_detector_override(season_overrides, "screen_mode"))
            screen_cfg["enter_evaluations"] = 1
            screen = _build_screen_mode(screen_cfg, rois, screen_path, config_dir, 1)
            hover_path = detector_path / "map_hover.yaml"
            hover_cfg = _merge_dicts(_load_yaml_mapping(hover_path), _resolve_detector_override(season_overrides, "map_hover"))
            hover_cfg["cadence"] = 1
            hover_cfg["text"] = {"enabled": False, "cadence": 1}
            hover = MapHoverDetector(hover_cfg, rois, config_dir.parent)
            detectors[detector_name] = MapPanDetector(cfg, rois, screen, hover)
            continue

        if detector_type in ("segment_bar", "bar_fill"):
            roi = _resolve_roi(cfg, rois, cfg_path)
            if roi is None:
                raise ValueError(f"detector config '{cfg_path}' missing required key 'roi'")
            detectors[detector_name] = (
                SegmentBarDetector(roi, cfg) if detector_type == "segment_bar" else BarFillDetector(roi, cfg)
            )
            continue

        roi = _resolve_roi(cfg, rois, cfg_path)
        if detector_type == "template_match":
            template_path = Path(str(_require_key(cfg, "template", cfg_path)))
            template = _load_template(template_path)
            detector = TemplateMatchDetector(
                template=template,
                roi=_to_template_roi(roi),
                threshold=float(cfg.get("threshold", 0.95)),
            )
            if "cadence" in cfg:
                cadence_value = cfg["cadence"]
                if not isinstance(cadence_value, int) or isinstance(cadence_value, bool):
                    raise ValueError(f"config '{cfg_path}' cadence must be an integer")
                detectors[detector_name] = CadencedDetector(detector, cadence_value)
            else:
                detectors[detector_name] = detector
            continue

        cadence = int(cfg.get("cadence", 1))

        if detector_type == "yolo":
            weights = _require_key(cfg, "weights", cfg_path)
            classes = _require_key(cfg, "classes", cfg_path)
            threshold = float(_require_key(cfg, "confidence_threshold", cfg_path))
            class_map = _load_class_map(Path(weights), Path(classes))
            detectors[detector_name] = YoloDetector(
                weights_path=Path(weights),
                class_map=class_map,
                confidence_threshold=threshold,
                cadence=cadence,
                roi=roi,
                device=str(cfg.get("device", "cuda")),
            )
            continue

        if detector_type == "roi_motion":
            detectors[detector_name] = RoiMotionDetector(
                roi=roi,
                diff_threshold=int(_require_key(cfg, "diff_threshold", cfg_path)),
                changed_fraction=float(_require_key(cfg, "changed_fraction", cfg_path)),
                hysteresis_ticks=int(_require_key(cfg, "hysteresis_ticks", cfg_path)),
            )
            continue

        if detector_type == "fill_level":
            if roi is None:
                raise ValueError(f"detector config '{cfg_path}' missing required key 'roi'")
            hue_values = _require_key(cfg, "hue_range", cfg_path)
            if not isinstance(hue_values, list) or len(hue_values) != 2:
                raise ValueError(f"detector config '{cfg_path}' hue_range must contain two values")
            fill_detector = FillLevelDetector(
                roi=roi,
                hue_range=(int(hue_values[0]), int(hue_values[1])),
                saturation_min=int(_require_key(cfg, "saturation_min", cfg_path)),
                value_min=int(_require_key(cfg, "value_min", cfg_path)),
                row_fraction=float(_require_key(cfg, "row_fraction", cfg_path)),
                min_consecutive_rows=int(_require_key(cfg, "min_consecutive_rows", cfg_path)),
                full_row=int(_require_key(cfg, "full_row", cfg_path)),
                empty_row=int(_require_key(cfg, "empty_row", cfg_path)),
            )
            detectors[detector_name] = CadencedFillLevelDetector(fill_detector, cadence)
            continue

        if detector_type == "color_match":
            hue_range = tuple(int(v) for v in _require_key(cfg, "hue_range", cfg_path))
            detector = ColorMatchDetector(
                hue_range=hue_range,
                saturation_min=int(_require_key(cfg, "saturation_min", cfg_path)),
                value_min=int(_require_key(cfg, "value_min", cfg_path)),
                pixel_threshold=int(_require_key(cfg, "pixel_threshold", cfg_path)),
                roi=roi,
            )
            detectors[detector_name] = CadencedDetector(detector, cadence)
            continue

    minimap_pin_cfg = _load_navigation_config(config_dir, season_overrides) if include is None else None
    if minimap_pin_cfg is not None:
        detectors["minimap_pin"] = MinimapPinDetector(
            minimap_pin_cfg,
            _resolve_template_path(config_dir, minimap_pin_cfg),
        )

    return detectors


def build_detector_registry(
    detector_dir: str | Path,
    rois: dict[str, tuple[int, int, int, int]],
    season_overrides: dict[str, Any],
    *,
    state_provider: Callable[[], GameState | None] | None = None,
) -> DetectorRegistry:
    detectors = build_detectors(detector_dir, rois, season_overrides)
    registry = DetectorRegistry()

    for name, detector in detectors.items():
        if name == "health_low":
            raise ValueError("detector name 'health_low' is reserved for the GameState predicate")
        if name == "health_globe":
            continue
        if isinstance(detector, YoloDetector):
            registry.register(name, lambda frame, detector=detector: bool(detector.update(frame)))
        elif isinstance(detector, RoiMotionDetector):
            registry.register(name, detector.update)
        elif isinstance(detector, MinimapPinDetector):
            registry.register(name, lambda frame, detector=detector: detector.update(frame).pin_visible)
        elif isinstance(detector, MinimapEnemyDotsDetector):
            registry.register(name, lambda frame, detector=detector: detector.detect(frame).present)
        elif isinstance(detector, CadencedDetector) and isinstance(detector.detector, ColorMatchDetector):
            registry.register(name, lambda frame, detector=detector: detector.detector(frame))
        elif isinstance(detector, CadencedDetector) and isinstance(detector.detector, TemplateMatchDetector):
            registry.register(name, lambda frame, detector=detector: detector.detector(frame))
        elif isinstance(detector, SegmentBarDetector):
            def segment_present(frame: Any, detector: SegmentBarDetector = detector) -> bool:
                fractions = detector._cadenced.detector(frame)
                filled = tuple(value >= detector.segment_fill_threshold for value in fractions)
                count = sum(filled)
                return count > 0 and filled == (True,) * count + (False,) * (len(filled) - count)

            registry.register(name, segment_present)
        elif isinstance(detector, RewardDialogDetector):
            registry.register(name, lambda frame, detector=detector: detector._measure(frame)[0])
        elif isinstance(detector, InteractLabelDetector):
            registry.register(name, lambda frame, detector=detector: detector._measure(frame)[0])
        elif isinstance(detector, (MapHoverDetector, MapIconsDetector, MapPanDetector)):
            continue
        elif isinstance(detector, CadencedFillLevelDetector):
            registry.register(name, lambda frame, detector=detector: detector.detector(frame).liquid_found)
        elif isinstance(detector, CadencedBorderedBarDetector):
            registry.register(name, lambda frame, detector=detector: detector.detector(frame).present)
        elif isinstance(detector, CadencedScreenModeDetector):
            continue
        elif hasattr(detector, "update") and callable(getattr(detector, "update")):
            registry.register(name, getattr(detector, "update"))
        else:
            registry.register(name, detector)  # type: ignore[arg-type]

    def health_low(_frame: Any) -> bool:
        if state_provider is None:
            raise RuntimeError("health_low requires a GameState provider")
        state = state_provider()
        if state is None:
            raise RuntimeError("health_low requires a current GameState snapshot")
        return state.health_low

    registry.register("health_low", health_low)
    return registry


def load_bordered_bar_detector(
    config_path: str | Path,
    rois: dict[str, tuple[int, int, int, int]],
) -> CadencedBorderedBarDetector:
    cfg_path = Path(config_path)
    cfg = _load_yaml_mapping(cfg_path)
    if _require_key(cfg, "type", cfg_path) != "bordered_bar":
        raise ValueError(f"detector config '{cfg_path}' must have type 'bordered_bar'")
    return _build_bordered_bar(cfg, rois, cfg_path)


def _build_bordered_bar(
    cfg: dict[str, Any],
    rois: dict[str, tuple[int, int, int, int]],
    cfg_path: Path,
) -> CadencedBorderedBarDetector:
    roi = _resolve_roi(cfg, rois, cfg_path)
    if roi is None:
        raise ValueError(f"detector config '{cfg_path}' missing required key 'roi'")
    cadence = _require_key(cfg, "cadence", cfg_path)
    if not isinstance(cadence, int) or isinstance(cadence, bool):
        raise ValueError(f"config '{cfg_path}' cadence must be an integer")
    detector = BorderedBarDetector(
        roi=roi,
        edge_threshold=_require_key(cfg, "edge_threshold", cfg_path),
        min_run=_require_key(cfg, "min_run", cfg_path),
        min_row_gap=_require_key(cfg, "min_row_gap", cfg_path),
        max_row_gap=_require_key(cfg, "max_row_gap", cfg_path),
    )
    return CadencedBorderedBarDetector(detector, cadence)


def _build_screen_mode(
    cfg: dict[str, Any],
    rois: dict[str, tuple[int, int, int, int]],
    cfg_path: Path,
    config_dir: Path,
    cadence: int,
    *,
    gate: PhaseGate | None = None,
) -> CadencedScreenModeDetector:
    evidence_cfg = _require_key(cfg, "evidence", cfg_path)
    if not isinstance(evidence_cfg, dict) or not evidence_cfg:
        raise ValueError(f"config '{cfg_path}' evidence must be a non-empty mapping")
    evidence: dict[str, Callable[[Any], bool]] = {}
    for name, spec in evidence_cfg.items():
        if not isinstance(name, str) or not name or not isinstance(spec, dict):
            raise ValueError(f"config '{cfg_path}' evidence entries must be named mappings")
        roi = _resolve_roi(spec, rois, cfg_path)
        if roi is None:
            raise ValueError(f"config '{cfg_path}' evidence '{name}' missing required key 'roi'")
        evidence_type = _require_key(spec, "type", cfg_path)
        if evidence_type == "template_match":
            template_path = Path(str(_require_key(spec, "template", cfg_path)))
            if not template_path.is_absolute():
                template_path = config_dir.parent / template_path
            evidence[name] = TemplateMatchDetector(
                template=_load_template(template_path),
                roi=_to_template_roi(roi),
                threshold=float(_require_key(spec, "threshold", cfg_path)),
            )
        elif evidence_type == "color_match":
            hue_range = _require_key(spec, "hue_range", cfg_path)
            if not isinstance(hue_range, list) or len(hue_range) != 2:
                raise ValueError(f"config '{cfg_path}' evidence '{name}' hue_range must contain two values")
            evidence[name] = ColorMatchDetector(
                hue_range=(int(hue_range[0]), int(hue_range[1])),
                saturation_min=int(_require_key(spec, "saturation_min", cfg_path)),
                value_min=int(_require_key(spec, "value_min", cfg_path)),
                pixel_threshold=int(_require_key(spec, "pixel_threshold", cfg_path)),
                roi=roi,
            )
        else:
            raise ValueError(f"config '{cfg_path}' evidence '{name}' has unsupported type '{evidence_type}'")

    rules_cfg = _require_key(cfg, "rules", cfg_path)
    if not isinstance(rules_cfg, list) or not rules_cfg:
        raise ValueError(f"config '{cfg_path}' rules must be a non-empty list")
    rules: list[ModeRule] = []
    for rule in rules_cfg:
        if not isinstance(rule, dict):
            raise ValueError(f"config '{cfg_path}' rules must contain mappings")
        groups: list[tuple[tuple[str, Callable[[Any], bool]], ...]] = []
        for key in ("any_of", "all_of"):
            names = rule.get(key, [])
            if not isinstance(names, list) or any(not isinstance(name, str) or not name for name in names):
                raise ValueError(f"config '{cfg_path}' rule {key} must be a list of evidence names")
            for name in names:
                if name not in evidence:
                    raise ValueError(f"config '{cfg_path}' references unknown evidence '{name}'")
            groups.append(tuple((name, evidence[name]) for name in names))
        rules.append(ModeRule(name=_require_key(rule, "name", cfg_path), any_of=groups[0], all_of=groups[1]))

    mounted = _require_key(cfg, "mounted_evidence", cfg_path)
    if not isinstance(mounted, list) or any(not isinstance(name, str) or not name for name in mounted):
        raise ValueError(f"config '{cfg_path}' mounted_evidence must be a list of evidence names")
    used_evidence = {name for rule in rules for name, _ in rule.any_of + rule.all_of}
    for name in mounted:
        if name not in used_evidence:
            raise ValueError(f"config '{cfg_path}' references unused or unknown mounted evidence '{name}'")
    classifier = ScreenModeClassifier(
        rules=rules,
        enter_evaluations=_require_key(cfg, "enter_evaluations", cfg_path),
        unknown_mode=cfg.get("unknown_mode", "UNKNOWN"),
    )
    return CadencedScreenModeDetector(classifier, cadence, tuple(mounted), gate)


def load_rois(path: str | Path) -> dict[str, tuple[int, int, int, int]]:
    rois_cfg = _load_yaml_mapping(Path(path))
    rois: dict[str, tuple[int, int, int, int]] = {}
    for name, value in rois_cfg.items():
        if not isinstance(value, list) or len(value) != 4:
            raise ValueError(f"ROI '{name}' in '{path}' must be [x, y, w, h]")
        rois[name] = tuple(int(v) for v in value)
    return rois


def load_season_overrides(config_dir: str | Path, season: str) -> dict[str, Any]:
    overrides_path = Path(config_dir) / "seasons" / season / "overrides.yaml"
    if not overrides_path.exists():
        return {}
    return load_layered_config(overrides_path)


def _resolve_detector_override(season_overrides: dict[str, Any], detector_name: str) -> dict[str, Any]:
    detectors_map = season_overrides.get("detectors", {})
    if isinstance(detectors_map, dict):
        detector_override = detectors_map.get(detector_name)
        if isinstance(detector_override, dict):
            return detector_override

    root_override = season_overrides.get(detector_name)
    if isinstance(root_override, dict):
        return root_override

    return {}


def _resolve_roi(
    cfg: dict[str, Any],
    rois: dict[str, tuple[int, int, int, int]],
    cfg_path: Path,
) -> tuple[int, int, int, int] | None:
    roi_name = cfg.get("roi")
    if roi_name is None:
        return None
    if not isinstance(roi_name, str):
        raise ValueError(f"detector config '{cfg_path}' has non-string roi value")
    if roi_name not in rois:
        raise ValueError(f"detector config '{cfg_path}' references unknown roi '{roi_name}'")
    return rois[roi_name]


def _to_template_roi(roi: tuple[int, int, int, int] | None) -> tuple[int, int, int, int] | None:
    if roi is None:
        return None
    x, y, w, h = roi
    return (x, y, x + w, y + h)


def _load_class_map(weights_path: Path, classes_path: Path) -> dict[int, str]:
    classes_cfg = _load_yaml_mapping(classes_path)
    names = classes_cfg.get("names")
    if not isinstance(names, dict):
        raise ValueError(f"classes file '{classes_path}' must contain a 'names' mapping")

    class_map: dict[int, str] = {}
    for key, value in names.items():
        class_map[int(key)] = str(value)

    if not weights_path.exists():
        raise FileNotFoundError(f"YOLO weights file not found: {weights_path}")

    return class_map


def _load_template(path: Path) -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for template detectors") from exc

    template = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if template is None or template.size == 0:
        raise ValueError(f"failed to load template image '{path}'")
    return template


def _load_navigation_config(config_dir: Path, season_overrides: dict[str, Any]) -> dict[str, Any] | None:
    config_path = config_dir / "navigation.yaml"
    if not config_path.exists():
        return None

    navigation_cfg = _load_yaml_mapping(config_path)
    nav_override = season_overrides.get("navigation", {})
    if isinstance(nav_override, dict):
        navigation_cfg = _merge_dicts(navigation_cfg, nav_override)

    if isinstance(navigation_cfg.get("navigation"), dict):
        navigation_cfg = dict(navigation_cfg["navigation"])

    required_keys = (
        "minimap_pin_template_path",
        "minimap_pin_search_roi_x1",
        "minimap_pin_search_roi_y1",
        "minimap_pin_search_roi_x2",
        "minimap_pin_search_roi_y2",
        "minimap_pin_match_threshold",
        "minimap_pin_detector_cadence",
    )
    for key in required_keys:
        _require_key(navigation_cfg, key, config_path)

    return navigation_cfg


def _resolve_template_path(config_dir: Path, minimap_pin_cfg: dict[str, Any]) -> Path:
    template_path = Path(
        str(_require_key(minimap_pin_cfg, "minimap_pin_template_path", config_dir / "navigation.yaml"))
    )
    if not template_path.is_absolute():
        template_path = config_dir / template_path
    return template_path


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")

    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"config root must be a mapping: {path}")
    return loaded


def _require_key(cfg: dict[str, Any], key: str, cfg_path: Path) -> Any:
    if key not in cfg:
        raise ValueError(f"config '{cfg_path}' missing required key '{key}'")
    return cfg[key]


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged