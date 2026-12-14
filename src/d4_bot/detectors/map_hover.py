from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from framework.contrib.text import TextEngine
from framework.interfaces import StampedFrame

from .cadence import CadencedDetector
from .phase_gate import PhaseGate
from .reward_dialog import RewardDialogDetector, Roi


CardKind = Literal["whisper", "waypoint", "other"]


@dataclass(frozen=True, slots=True)
class MapHoverResult:
    reticle_present: bool
    reticle_score: float
    card_kind: CardKind | None
    card_rect: Roi | None
    whisper_score: float
    waypoint_score: float
    structure_score: float
    header_x: int | None
    ambiguous: bool
    title: str | None
    objective: str | None
    expiry: str | None
    frame_id: int
    kind_source: Literal["visual", "title"] = "visual"


@dataclass(frozen=True, slots=True)
class _Template:
    image: np.ndarray
    crop: Roi
    threshold: float
    roi: Roi | None


class MapHoverDetector:
    def __init__(
        self, config: dict[str, Any], rois: dict[str, Roi], root: Path, *,
        text_engine: TextEngine | None = None, season: str | None = None, gate: PhaseGate | None = None,
    ) -> None:
        self.reticle = self._template(config, "reticle", rois, root, alpha=True)
        self.reticle_edge_min = RewardDialogDetector._integer(config["reticle"], "edge_min", 1, 1443)
        self.whisper = self._template(config, "whisper", rois, root)
        self.waypoint = self._template(config, "waypoint", rois, root)
        self.waypoint_tall = self._template(config, "waypoint_tall", rois, root)
        self.action = self._template(config, "action", rois, root)
        self.corner = self._template(config, "corner", rois, root, require_roi=False)
        self.corner_cinder = self._template(config, "corner_cinder", rois, root, require_roi=False)
        self.waypoint_corner = self._template(config, "waypoint_corner", rois, root, require_roi=False)
        self.edge_strength_min = RewardDialogDetector._integer(config, "edge_strength_min", 1, 255)
        prefixes = config.get("whisper_title_prefixes")
        if (not isinstance(prefixes, list) or not prefixes
                or any(not isinstance(value, str) or not value.strip() for value in prefixes)):
            raise ValueError("whisper_title_prefixes must be a non-empty list of non-empty strings")
        self.whisper_title_prefixes = tuple(" ".join(value.casefold().split()) for value in prefixes)
        self.other = self._other_settings(config.get("other"))
        scales = config["reticle"].get("scales")
        if not isinstance(scales, list) or not scales or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v <= 1
            or min(self.reticle.crop[2:]) * v < 8 for v in scales
        ):
            raise ValueError("reticle scales must produce templates at least 8 pixels wide and high")
        self.reticles = tuple(
            cv2.resize(self.reticle.image, None, fx=float(scale), fy=float(scale), interpolation=cv2.INTER_NEAREST)
            for scale in scales
        )
        self.reticle_masks = tuple(self._chevron_masks(template) for template in self.reticles)
        text = config.get("text")
        if not isinstance(text, dict) or not isinstance(text.get("enabled"), bool):
            raise ValueError("text enabled must be a boolean")
        self.text_enabled = text["enabled"]
        self.text_cadence = RewardDialogDetector._integer(text, "cadence", 1)
        self._text_reader = None
        self._waypoint_vocabulary = None
        if self.text_enabled:
            if text_engine is None or not isinstance(season, str) or not season:
                raise ValueError("enabled text requires a text_engine and season")
            from d4_bot.text import VocabularyMatcher, load_text_config, load_vocabulary
            from framework.contrib.text import TextReader, TextRegion

            text_config = load_text_config(root / "configs", season)
            profile = text_config.profiles["plain"]
            regions = {
                "title": TextRegion("title", (0, 0, 360, 40), profile),
                "other_title": TextRegion("other_title", (0, 0, 360, 40), profile),
                "objective": TextRegion("objective", (0, 0, 360, 75), profile),
                "expiry": TextRegion("expiry", (0, 0, 360, 35), (("upscale", {"factor": 2}),) + profile),
            }
            self._text_reader = TextReader(text_engine, regions, text_config.policy)
            vocabulary = load_vocabulary(root / "configs" / "vocab" / "waypoints.yaml")
            self._waypoint_vocabulary = VocabularyMatcher(vocabulary, text_config.vocabulary_match_threshold)
        self._cadenced = CadencedDetector(self._measure, RewardDialogDetector._integer(config, "cadence", 1), gate)

    @staticmethod
    def _template(
        config: dict[str, Any], key: str, rois: dict[str, Roi], root: Path, *,
        require_roi: bool = True, alpha: bool = False,
    ) -> _Template:
        spec = config.get(key)
        if not isinstance(spec, dict):
            raise ValueError(f"{key} must be a mapping")
        path = spec.get("template")
        if not isinstance(path, str) or not path:
            raise ValueError(f"{key} template must be a path")
        crop = RewardDialogDetector._roi(spec.get("crop"), f"{key} crop")
        roi = None
        if require_roi:
            name = spec.get("roi")
            if not isinstance(name, str) or name not in rois:
                raise ValueError(f"{key} roi must reference a known ROI")
            roi = RewardDialogDetector._roi(rois[name], f"{key} roi")
            x, y, w, h = roi
            cx, cy, cw, ch = crop
            if cx < x or cy < y or cx + cw > x + w or cy + ch > y + h:
                raise ValueError(f"{key} crop must fit in its ROI")
        image = cv2.imread(str(root / path), cv2.IMREAD_UNCHANGED if alpha else cv2.IMREAD_COLOR)
        channels = 4 if alpha else 3
        if image is None or image.shape != (crop[3], crop[2], channels):
            raise ValueError(f"{key} template could not be loaded or has incorrect dimensions: {path}")
        if alpha and not np.any(image[:, :, 3]):
            raise ValueError(f"{key} template mask is empty")
        return _Template(image, crop, RewardDialogDetector._fraction(spec, "threshold"), roi)

    @staticmethod
    def _crop(image: np.ndarray, roi: Roi) -> np.ndarray:
        x, y, w, h = roi
        if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
            raise ValueError(f"map hover ROI {roi} must fit in frame")
        return image[y:y + h, x:x + w]

    @classmethod
    def _match(cls, image: np.ndarray, template: _Template, roi: Roi) -> tuple[float, tuple[int, int]]:
        region = cls._crop(image, roi)
        if region.shape[0] < template.image.shape[0] or region.shape[1] < template.image.shape[1]:
            raise ValueError("map hover search region must fit template")
        scores = cv2.matchTemplate(region, template.image, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        return float(score), (roi[0] + x, roi[1] + y)

    def _reticle_score(self, image: np.ndarray) -> float:
        assert self.reticle.roi is not None
        region = self._crop(image, self.reticle.roi)
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        gradient = cv2.magnitude(
            cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3),
        )
        values = []
        for template, masks in zip(self.reticles, self.reticle_masks):
            scores = []
            for mask in masks:
                score = 1.0 - cv2.matchTemplate(region, template[:, :, :3], cv2.TM_SQDIFF_NORMED, mask=mask)
                score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0)
                weights = (mask > 0).astype(np.float32)
                edge = cv2.matchTemplate(gradient, weights, cv2.TM_CCORR) / float(np.sum(weights))
                scores.append(np.where(edge >= self.reticle_edge_min, score, 0.0))
            values.append(float(np.max(np.sort(np.stack(scores), axis=0)[1])))
        return max(0.0, min(1.0, max(values)))

    @staticmethod
    def _chevron_masks(template: np.ndarray) -> tuple[np.ndarray, ...]:
        h, w = template.shape[:2]
        regions = (
            (0, int(h * 0.24), 0, w),
            (int(h * 0.28), int(h * 0.70), 0, int(w * 0.23)),
            (int(h * 0.28), int(h * 0.70), int(w * 0.77), w),
            (int(h * 0.76), h, 0, w),
        )
        masks = []
        for top, bottom, left, right in regions:
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[top:bottom, left:right] = template[top:bottom, left:right, 3]
            if not np.any(mask):
                raise ValueError("reticle scales must preserve all four chevron masks")
            masks.append(mask)
        return tuple(masks)

    def _panel(
        self, image: np.ndarray, kind: CardKind, word_position: tuple[int, int],
    ) -> tuple[float, Roi | None]:
        wx, wy = word_position
        if kind == "whisper":
            action_roi = (wx - 145, wy + 270, 40, 390)
            corner = self.corner
            edge_y0, edge_y1 = wy + 165, wy + 410
            top = wy - 29
            left_guess, right_guess = wx - 154, wx + 244
        else:
            action_roi = (wx - 139, wy + 180, 40, 330)
            corner = self.waypoint_corner
            edge_y0, edge_y1 = wy + 90, wy + 200
            left_guess, right_guess = wx - 149, wx + 249
        action_score, (ax, ay) = self._match(image, self.action, action_roi)
        if kind == "waypoint":
            # Either word template can match during transitions; layout follows the action spacing.
            top = wy - (35 if ay - wy >= 300 else 68)
        corner_roi = (ax - 21, ay + 30, 32, 180 if kind == "whisper" else 60)
        corner_score, (_, cy) = self._match(image, corner, corner_roi)
        corner_passes = corner_score >= corner.threshold
        if kind == "whisper" and not corner_passes:
            # The cinder border is anchored just inside and below the action glyph.
            cinder_roi = (ax + 4, ay + 102, 33, 48)
            cinder_score, (_, cinder_y) = self._match(image, self.corner_cinder, cinder_roi)
            if cinder_score >= self.corner_cinder.threshold:
                corner, corner_score, cy, corner_passes = self.corner_cinder, cinder_score, cinder_y, True
        structure = min(action_score, corner_score)
        if action_score < self.action.threshold or not corner_passes:
            return structure, None
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
        gradient = np.abs(np.diff(gray[edge_y0:edge_y1], axis=1)).mean(axis=0)
        left = left_guess - 10 + int(np.argmax(gradient[left_guess - 10:left_guess + 11]))
        right = right_guess - 10 + int(np.argmax(gradient[right_guess - 10:right_guess + 11])) + 1
        if gradient[left] < self.edge_strength_min or gradient[right - 1] < self.edge_strength_min:
            return structure, None
        bottom = cy + corner.crop[3]
        if right <= left or bottom <= top:
            return structure, None
        if kind == "waypoint":
            left -= 25
            right += 25
        return structure, (left, top, right - left, bottom - top)

    @staticmethod
    def _other_settings(spec: Any) -> dict[str, Any]:
        if not isinstance(spec, dict):
            raise ValueError("other must be a mapping")
        integer = RewardDialogDetector._integer
        settings: dict[str, Any] = {
            "search": RewardDialogDetector._roi(spec.get("search"), "other search"),
            "edge_min": integer(spec, "edge_min", 1, 255),
            "min_edge_run": integer(spec, "min_edge_run", 20, 1080),
            "width_min": integer(spec, "width_min", 1, 1920),
            "width_max": integer(spec, "width_max", 1, 1920),
            "dark_value_max": integer(spec, "dark_value_max", 1, 255),
            "dark_saturation_max": integer(spec, "dark_saturation_max", 1, 255),
            "dark_fraction_min": RewardDialogDetector._fraction(spec, "dark_fraction_min"),
            "top_max": integer(spec, "top_max", 0, 1080),
            "above_bottom_max": integer(spec, "above_bottom_max", 0, 1080),
            "right_left_min": integer(spec, "right_left_min", 0, 1920),
            "header_above": integer(spec, "header_above", 0, 1080),
            "header_below": integer(spec, "header_below", 0, 1080),
            "header_margin_x": integer(spec, "header_margin_x", 0, 1920),
            "header_center_tolerance": integer(spec, "header_center_tolerance", 0, 1920),
        }
        if settings["width_min"] > settings["width_max"]:
            raise ValueError("other width_min must not exceed width_max")
        return settings

    def _find_other(self, image: np.ndarray) -> tuple[Roi | None, Roi | None]:
        """Find an unrecognized hover card: a dark panel between two long straight vertical borders.

        Returns (rect, trimmed). ``trimmed`` is the best border pair that only failed the dark
        fraction because a light parchment header sits inside its top; its top is moved down to
        where the panel is dark. It is only usable when a header word confirms the card.
        """
        settings = self.other
        x0, y0, width, height = settings["search"]
        crop = self._crop(image, settings["search"])
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.int16)
        edges = np.zeros(gray.shape, dtype=np.uint8)
        edges[:, 1:] = np.abs(np.diff(gray, axis=1)) >= settings["edge_min"]
        edges = cv2.dilate(edges, np.ones((1, 3), dtype=np.uint8))
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((9, 1), dtype=np.uint8))
        run = settings["min_edge_run"]
        edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, np.ones((run, 1), dtype=np.uint8))
        count, _, stats, _ = cv2.connectedComponentsWithStats(edges)
        borders = [(int(s[0]) + int(s[2]) // 2, int(s[1]), int(s[1]) + int(s[3])) for s in stats[1:count]]
        dark = (hsv[:, :, 2] <= settings["dark_value_max"]) & (hsv[:, :, 1] <= settings["dark_saturation_max"])
        best: tuple[float, Roi] | None = None
        trimmed: tuple[float, Roi] | None = None
        for left, left_top, left_bottom in borders:
            for right, right_top, right_bottom in borders:
                span = right - left
                top, bottom = max(left_top, right_top), min(left_bottom, right_bottom)
                if not settings["width_min"] <= span <= settings["width_max"] or bottom - top < run:
                    continue
                rect = (x0 + left, y0 + top, span, bottom - top)
                if rect[1] > settings["top_max"] or not (
                    rect[1] + rect[3] <= settings["above_bottom_max"] or rect[0] >= settings["right_left_min"]
                ):
                    continue
                rows = dark[top:bottom, left + 8:right - 8].mean(axis=1)
                fraction = float(rows.mean())
                if fraction < settings["dark_fraction_min"]:
                    # Suffix means: the first start row whose remainder is dark enough.
                    suffix = np.cumsum(rows[::-1])[::-1] / np.arange(len(rows), 0, -1)
                    starts = np.flatnonzero(suffix[:len(rows) - run + 1] >= settings["dark_fraction_min"])
                    if len(starts) and y0 + top + int(starts[0]) <= settings["top_max"]:
                        cut = int(starts[0])
                        score = (bottom - top - cut) * float(suffix[cut])
                        if trimmed is None or score > trimmed[0]:
                            trimmed = (score, (rect[0], rect[1] + cut, span, rect[3] - cut))
                    continue
                score = (bottom - top) * fraction
                if best is None or score > best[0]:
                    best = (score, rect)
        return (None if best is None else best[1]), (None if trimmed is None else trimmed[1])

    def _header_word(self, image: np.ndarray, rect: Roi) -> tuple[float, tuple[int, int]] | None:
        """Waypoint header word ("Waypoint", also used by city cards) centred near a card rect's top."""
        settings = self.other
        x, y, width, _ = rect
        margin = settings["header_margin_x"]
        left, right = max(0, x - margin), min(image.shape[1], x + width + margin)
        top, bottom = max(0, y - settings["header_above"]), min(image.shape[0], y + settings["header_below"])
        best: tuple[float, tuple[int, int]] | None = None
        for template in (self.waypoint, self.waypoint_tall):
            tw, th = template.crop[2], template.crop[3]
            if right - left < tw or bottom - top < th:
                continue
            score, position = self._match(image, template, (left, top, right - left, bottom - top))
            centred = abs(position[0] + tw / 2 - (x + width / 2)) <= settings["header_center_tolerance"]
            if score >= template.threshold and centred and (best is None or score > best[0]):
                best = (score, position)
        return best

    def _measure(self, image: np.ndarray) -> tuple[Any, ...]:
        reticle_score = self._reticle_score(image)
        assert self.whisper.roi is not None and self.waypoint.roi is not None
        assert self.waypoint_tall.roi is not None and self.action.roi is not None
        action_region = self._crop(image, self.action.roi)
        action_scores = cv2.matchTemplate(action_region, self.action.image, cv2.TM_CCOEFF_NORMED)
        whisper_score, whisper_pos = self._match(image, self.whisper, self.whisper.roi)
        waypoint_score, waypoint_pos = self._match(image, self.waypoint, self.waypoint.roi)
        tall_score, tall_pos = self._match(image, self.waypoint_tall, self.waypoint_tall.roi)
        waypoint_word_present = (
            waypoint_score >= self.waypoint.threshold or tall_score >= self.waypoint_tall.threshold
        )
        if tall_score > waypoint_score:
            waypoint_score, waypoint_pos = tall_score, tall_pos
        peaks = (action_scores >= self.action.threshold) & (
            action_scores == cv2.dilate(action_scores, np.ones((3, 3), dtype=np.uint8))
        )
        candidates: dict[CardKind, tuple[float, Roi, tuple[int, int]]] = {}
        for ay, ax in np.argwhere(peaks):
            action_x = self.action.roi[0] + int(ax)
            kinds: tuple[tuple[CardKind, _Template, int], ...] = (
                ("whisper", self.whisper, 139), ("waypoint", self.waypoint, 133),
                ("waypoint", self.waypoint_tall, 133),
            )
            for kind, template, offset in kinds:
                assert template.roi is not None
                rx, ry, rw, rh = template.roi
                predicted = action_x + offset
                left = max(rx, predicted - 6)
                right = min(rx + rw, predicted + 6 + template.crop[2])
                if right - left < template.crop[2]:
                    continue
                score, position = self._match(image, template, (left, ry, right - left, rh))
                if score < template.threshold:
                    continue
                structure, rect = self._panel(image, kind, position)
                if rect is not None and (kind not in candidates or structure > candidates[kind][0]):
                    candidates[kind] = (structure, rect, position)
        whisper = "whisper" in candidates
        waypoint = "waypoint" in candidates
        ambiguous = (
            (whisper or waypoint)
            and whisper_score >= self.whisper.threshold
            and waypoint_word_present
        )
        kind: CardKind | None = None if ambiguous or not (whisper or waypoint) else (
            "whisper" if whisper else "waypoint"
        )
        if kind is not None:
            structure, rect, position = candidates[kind]
        else:
            whisper_structure, _ = self._panel(image, "whisper", whisper_pos)
            waypoint_structure, _ = self._panel(image, "waypoint", waypoint_pos)
            structure, rect, position = max(whisper_structure, waypoint_structure), None, None
            if not ambiguous:
                rect, trimmed = self._find_other(image)
                word = None if rect is None else self._header_word(image, rect)
                if word is None and trimmed is not None:
                    word = self._header_word(image, trimmed)
                    if word is not None:
                        rect = trimmed
                if word is not None and rect is not None:
                    # Waypoint/city card the layout-specific path missed (e.g. a SERVICES row):
                    # extend the panel rect to the header like the known waypoint path.
                    wx, wy = word[1]
                    top = min(rect[1], wy - 68)
                    kind, position = "waypoint", (wx, wy)
                    rect = (rect[0] - 25, top, rect[2] + 50, rect[1] + rect[3] - top)
                elif rect is not None:
                    kind, position = "other", (rect[0], rect[1])
        header_x = position[0] if position is not None else None
        header_y = position[1] if position is not None else None
        return (reticle_score >= self.reticle.threshold, reticle_score, kind, rect, whisper_score, waypoint_score,
                structure, header_x, ambiguous, header_y)

    @property
    def last_inference_frame_id(self) -> int | None:
        return self._cadenced.last_inference_frame_id

    def update(self, frame: StampedFrame) -> MapHoverResult | None:
        measurement = self._cadenced.update(frame)
        if measurement is None:
            return None
        frame_id = self.last_inference_frame_id
        assert frame_id is not None
        title = objective = expiry = None
        kind_source: Literal["visual", "title"] = "visual"
        result_measurement = list(measurement)
        if (self.text_enabled and self._text_reader is not None and frame.frame_id == frame_id
                and frame_id % self.text_cadence == 0):
            kind, rect, header_x, header_y = measurement[2], measurement[3], measurement[7], measurement[9]
            if kind is not None and rect is not None and header_x is not None and header_y is not None:
                from framework.contrib.text import ReadStatus

                x, y, width, height = rect
                if kind == "other":
                    other_title_roi = (x + (width - 360) // 2, header_y + 55, 360, 40)
                    reading = self._text_reader.read(
                        StampedFrame(frame.frame_id, frame.timestamp, self._crop(frame.frame, other_title_roi)),
                        "other_title",
                    )
                    if reading.status in (ReadStatus.READ, ReadStatus.CACHED) and reading.text:
                        title = reading.text
                        normalized = " ".join(title.casefold().split())
                        if any(normalized.startswith(prefix) for prefix in self.whisper_title_prefixes):
                            kind = "whisper"
                            kind_source = "title"
                            result_measurement[2] = kind
                            header_y = y + 29
                            header_x = x + width // 2 - self.whisper.crop[2] // 2
                            result_measurement[7] = header_x
                title_y = header_y + {"whisper": 30, "waypoint": 31, "other": 55}[kind]
                regions = {
                    "title": (x + (width - 360) // 2, title_y, 360, 40),
                    "objective": (x + (width - 360) // 2, header_y + 85, 360, 75),
                }
                if kind == "whisper":
                    hsv = cv2.cvtColor(self._crop(frame.frame, rect), cv2.COLOR_BGR2HSV)
                    orange = cv2.inRange(hsv, (5, 80, 80), (25, 255, 255))
                    rows = np.flatnonzero(np.count_nonzero(orange, axis=1) >= 10)
                    rows = rows[rows > 250]
                    if len(rows):
                        regions["expiry"] = (x + (width - 360) // 2, y + int(rows[0]) - 5, 360, 35)
                texts: dict[str, str] = {}
                names = tuple(regions)
                offset = (frame_id // self.text_cadence) % len(names)
                for name in names[offset:] + names[:offset]:
                    if (kind != "whisper" and name != "title") or kind == "other":
                        continue
                    roi = regions[name]
                    cropped = self._crop(frame.frame, roi)
                    reading = self._text_reader.read(StampedFrame(frame.frame_id, frame.timestamp, cropped), name)
                    if reading.status in (ReadStatus.READ, ReadStatus.CACHED) and reading.text:
                        texts[name] = reading.text
                title, objective, expiry = texts.get("title", title), texts.get("objective"), texts.get("expiry")
                if title and kind == "waypoint" and self._waypoint_vocabulary is not None:
                    title = self._waypoint_vocabulary.match(title) or title
        return MapHoverResult(*result_measurement[:9], title, objective, expiry, frame_id, kind_source)
