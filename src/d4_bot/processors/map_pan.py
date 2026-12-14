from __future__ import annotations

import json
import logging
import math
from enum import Enum
from typing import Any, Callable, Mapping, TextIO

import cv2
import numpy as np

from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.map_icons import Candidate, IconKind
from d4_bot.detectors.map_pan import ScaleMeasurement, measure_scale, measure_scale_stages
from d4_bot.detectors.phase_gate import PhaseGate
from d4_bot.map_pan import map_pan_burst
from d4_bot.map_pan_config import MapPanConfig, PanSpeed
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame


class MapPanState(str, Enum):
    ZOOM_FAR = "zoom_far"
    SELECT = "select"
    COARSE = "coarse"
    ZOOM_NEAR = "zoom_near"
    FINE = "fine"
    ZOOM_BACK = "zoom_back"
    CONFIRM = "confirm"
    RESCUE_ZOOM = "rescue_zoom"
    RESCUE_FINE = "rescue_fine"
    TERMINAL = "terminal"


Selector = Callable[[tuple[Candidate, ...]], Candidate | None]
Rect = tuple[int, int, int, int]
ScaleCrop = tuple[np.ndarray, np.ndarray, tuple[Rect, ...]]


def _clear(mask: np.ndarray, rect: Rect, roi: Rect) -> None:
    x, y, w, h = roi
    rx, ry, rw, rh = rect
    left, top, right, bottom = max(0, rx - x), max(0, ry - y), min(w, rx + rw - x), min(h, ry + rh - y)
    if right > left and bottom > top:
        mask[top:bottom, left:right] = 0


def _card_seen(hover: MapHoverResult) -> bool:
    return hover.card_kind is not None or hover.ambiguous or hover.title is not None


class CardBandDebounce:
    """Confirm a hover card over consecutive distinct hover reads before the band fallback may apply."""

    def __init__(self, reads: int) -> None:
        self.reads = reads
        self._last_id: int | None = None
        self._streak = 0

    def observe(self, hover: MapHoverResult | None) -> bool:
        if hover is None:
            return False
        if hover.frame_id != self._last_id:
            self._last_id = hover.frame_id
            self._streak = self._streak + 1 if _card_seen(hover) else 0
        return _card_seen(hover) and self._streak >= self.reads


def scale_crop(
    frame: StampedFrame, hover: MapHoverResult | None, config: MapPanConfig, *, band_confirmed: bool = False,
) -> ScaleCrop:
    """Return the grayscale scale crop, its static mask, and hover-card rects to mask in a pair.

    A reported card rect is always masked; the band fallback for a card without a rect
    applies only when the caller confirmed the card (see CardBandDebounce).
    """
    x, y, w, h = config.scale_roi
    image = frame.frame
    if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
            or x + w > image.shape[1] or y + h > image.shape[0]):
        raise ValueError("scale_roi must fit the BGR decision frame")
    gray = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    mask = np.ones(gray.shape, dtype=np.uint8)
    for rect in (config.reticle_mask, *config.scale_hud_masks):
        _clear(mask, tuple(rect), config.scale_roi)
    cards: tuple[Rect, ...] = ()
    if hover is not None and hover.card_rect is not None:
        rx, ry, rw, rh = hover.card_rect
        margin = config.card_mask_margin_px
        cards = ((rx - margin, ry - margin, rw + 2 * margin, rh + 2 * margin),)
    elif hover is not None and band_confirmed and _card_seen(hover):
        cards = (tuple(config.card_mask_band),)
    return gray, mask, cards


def ramp_speed_px_s(speed: PanSpeed, seconds: float) -> float:
    """Full-stick hold speed: hold_v0 rising linearly to hold_cap over hold_ramp_s."""
    return speed.hold_v0 + (speed.hold_cap - speed.hold_v0) * min(1.0, seconds / speed.hold_ramp_s)


def ramp_distance_px(speed: PanSpeed, seconds: float) -> float:
    ramp = min(seconds, speed.hold_ramp_s)
    rising = speed.hold_v0 * ramp + (speed.hold_cap - speed.hold_v0) * ramp * ramp / (2 * speed.hold_ramp_s)
    return rising + speed.hold_cap * max(0.0, seconds - speed.hold_ramp_s)


def ramp_duration_s(speed: PanSpeed, distance_px: float) -> float:
    """Inverse of ramp_distance_px for full-stick distance."""
    full = ramp_distance_px(speed, speed.hold_ramp_s)
    if distance_px >= full:
        return speed.hold_ramp_s + (distance_px - full) / speed.hold_cap
    a = (speed.hold_cap - speed.hold_v0) / (2 * speed.hold_ramp_s)
    if a == 0:
        return distance_px / speed.hold_v0
    return (-speed.hold_v0 + math.sqrt(speed.hold_v0 ** 2 + 4 * a * distance_px)) / (2 * a)


def masked_mad(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> float | None:
    """Masked grayscale mean absolute difference, or None for an empty or flat crop."""
    if not np.count_nonzero(mask):
        return None
    minimum, maximum, _, _ = cv2.minMaxLoc(before, mask=mask)
    if maximum <= minimum:
        return None
    return float(cv2.mean(cv2.absdiff(before, after), mask=mask)[0])


def pair_mask(before: ScaleCrop, after: ScaleCrop, config: MapPanConfig) -> np.ndarray:
    """Mask static regions plus a hover card seen in either endpoint, in both images."""
    mask = before[1] & after[1]
    for rect in (*before[2], *after[2]):
        _clear(mask, rect, config.scale_roi)
    return mask


def zoom_pair_stable(
    before: np.ndarray, after: np.ndarray, mask: np.ndarray, config: MapPanConfig,
) -> bool:
    difference = masked_mad(before, after, mask)
    if difference is not None:
        if difference < config.zoom_stability_mad:
            return True
        if difference > config.zoom_unstable_mad:
            return False
    ratio, _, valid = measure_scale(before, after, mask)
    return valid and abs(ratio - 1) <= config.zoom_stability_tolerance


class MapPanSkill:
    """Pan an open map without activating the target or closing the map.

    Pass the hardware latency and a capture service exposing its configured FPS.
    Zoom payloads come from the configured command registry; confirmation uses
    settled image scale, never icon size. Burst refreshes continue the same push;
    only a new push/zoom decision is subject to the post-input settle gate.

    Stop-and-look: ``phase`` is "moving" from the first frame of a push until
    release + settle, and while a zoom settles (only the cheap stability check
    runs); otherwise "evaluating". An optional PhaseGate mirrors it so the heavy
    detectors pause while moving. Decisions need reads from the evaluating phase.
    """

    def __init__(
        self, commands: CommandRegistry, config: MapPanConfig, survival: SurvivalReflex,
        latency_frames: int, target_kind: IconKind, selector: Selector | None = None, *,
        reject_positions: tuple[tuple[float, float], ...] = (), expected_title: str | None = None,
        log_stream: TextIO | None = None, phase_gate: PhaseGate | None = None,
        include_city: bool = False,
    ) -> None:
        config.validate_commands(commands)
        if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
            raise ValueError("latency_frames must be a non-negative integer")
        if target_kind not in ("whisper_fight", "waypoint", "city"):
            raise ValueError("unsupported map target kind")
        if expected_title is not None and (not isinstance(expected_title, str) or not expected_title.strip()):
            raise ValueError("expected_title must be non-empty when supplied")
        if not isinstance(include_city, bool) or (include_city and target_kind != "waypoint"):
            raise ValueError("include_city requires a waypoint target")
        self.config = config
        self.commands = commands
        self.survival = survival
        self.latency_frames = latency_frames
        self.target_kind = target_kind
        self.include_city = include_city
        self._selected_kind: IconKind | None = None
        self.selector = selector
        self.reject_positions = reject_positions
        self.expected_title = expected_title
        self.log_stream = log_stream
        self.phase_gate = phase_gate
        self.phase = "evaluating"
        # First frame id of the current evaluating phase; decisions need reads from it onwards.
        self._evaluate_from = -1
        # Zoom settles pause the gated detectors only after a real MAP read has been seen.
        self._map_seen = False
        self.logs: list[dict[str, Any]] = []
        self._state = MapPanState.ZOOM_FAR
        self._outcome: str | None = None
        self._start: float | None = None
        self._last_frame_id: int | None = None
        self._last_timestamp: float | None = None
        self.last_input_frame_id: int | None = None
        self._gate_until = -1
        self._zoom_direction = "out"
        self._zoom_pending: ScaleCrop | None = None
        self._zoom_retries = 0
        self._stable_previous: ScaleCrop | None = None
        self._stable_frame_id: int | None = None
        self._stable_comparisons = 0
        self._settle_deadline: int | None = None
        self._settle_retries = 0
        self._saturation_taps = 0
        self._saturated = False
        self._card_band = CardBandDebounce(config.card_band_confirm_reads)
        self.level = "FAR"
        # Zoom level index counted in rig levels from the saturated (most zoomed-out) end.
        self.level_taps = 0
        self.rescued = False
        # Target as first chosen at SELECT, before any pan, and the zoom level it was seen at.
        self.selected_position: tuple[float, float] | None = None
        self.selected_level_taps: int | None = None
        self._rescue_scale = 1.0
        self._position: np.ndarray | None = None
        self._last_icons_id: int | None = None
        self._last_pan_id: int | None = None
        self._last_hover_id: int | None = None
        self._last_confirm_id: int | None = None
        self._lost_reads = self._map_bad_reads = self._no_progress = self._confirm_count = 0
        self._wrong_pushes = self._pushes = 0
        self._hold_used = False
        self._gains = np.array([config.gain, config.gain], dtype=np.float64)
        self._previous_offset: np.ndarray | None = None
        self.speed_estimates = {"FAR": config.far.speed_prior_px_s, "NEAR": config.near.speed_prior_px_s,
                                "RESCUE": config.near.speed_prior_px_s}
        self._push: dict[str, Any] | None = None
        self._push_origin: np.ndarray | None = None
        self._push_motion = np.zeros(2)
        self._push_invalid = False
        self._push_snap = False
        self._push_missing = 0
        self._fps: float | None = None

    @property
    def state(self) -> MapPanState:
        return self._state

    @property
    def outcome(self) -> str | None:
        return self._outcome

    @property
    def selected_kind(self) -> IconKind | None:
        return self._selected_kind

    @property
    def target_position(self) -> tuple[float, float] | None:
        if self._position is None:
            return None
        return float(self._position[0]), float(self._position[1])

    def return_to_far(self) -> None:
        if self.outcome != "on_target" or self.level_taps == self.config.far_zoom_taps:
            raise ValueError("return_to_far requires an on-target result away from FAR")
        self._outcome = None
        self._state = MapPanState.ZOOM_BACK
        self._zoom_direction = "out"
        self._confirm_count = 0
        self._last_confirm_id = None

    def _log(self, frame: StampedFrame, event: str, payload: dict[str, Any] | None = None, **extra: Any) -> None:
        offset = None if self._position is None else (self._position - self.config.reticle_center).tolist()
        entry = {
            "frame_id": frame.frame_id, "phase": self.state.value, "event": event,
            "offset": offset, "push": payload, "speed_estimate": self.speed_estimates[self.level],
            "gate_until": self._gate_until, **extra,
        }
        self.logs.append(entry)
        line = json.dumps(entry, sort_keys=True, allow_nan=False)
        if self.log_stream is not None:
            self.log_stream.write(line + "\n")
            self.log_stream.flush()
        else:
            logging.getLogger(__name__).info(line)

    def _fresh_from(self) -> int:
        return max(self._gate_until, self._evaluate_from)

    def _reads_fresh(self, state: GameState) -> bool:
        """True once the gated reads (hover, screen mode) come from the evaluating phase."""
        if self.phase != "evaluating":
            return False
        fresh = self._fresh_from()
        hover = state.map_hover
        return ((hover is None or hover.frame_id >= fresh)
                and (state.screen_mode_frame_id is None or state.screen_mode_frame_id >= fresh))

    def _update_phase(self, frame: StampedFrame) -> None:
        """Choose the phase for the next frame; the gate applies before the detectors run on it."""
        zooming = self.state in (MapPanState.ZOOM_FAR, MapPanState.ZOOM_NEAR, MapPanState.ZOOM_BACK,
                                 MapPanState.RESCUE_ZOOM)
        moving = self.outcome is None and (
            (self._push is not None and not self._push["stopped"])
            or frame.frame_id + 1 < self._gate_until
            or (zooming and self._map_seen and self._stable_comparisons < self.config.zoom_settle_frames)
        )
        phase = "moving" if moving else "evaluating"
        if phase == "evaluating" and self.phase == "moving":
            self._evaluate_from = frame.frame_id + 1
        self.phase = phase
        if self.phase_gate is not None:
            self.phase_gate.active = phase == "evaluating"

    def _finish(self, frame: StampedFrame, outcome: str) -> Action | None:
        was_pushing = self._push is not None
        action = self._issue(frame, map_pan_burst(0, 0, 1), "release") if was_pushing else None
        self._push = None
        self._outcome = outcome
        self._state = MapPanState.TERMINAL
        self._log(frame, "decision", outcome=outcome)
        # The map remains open: retain the bounded expected-absence window.
        return action

    def _issue(self, frame: StampedFrame, payload: dict[str, Any], event: str, *, zoom: bool = False) -> Action:
        self.last_input_frame_id = frame.frame_id
        settle = self.config.zoom_settle_frames if zoom else self.config.pan_settle_frames
        self._gate_until = frame.frame_id + self.latency_frames + self.config.loop_margin_frames + settle
        self._stable_comparisons = 0
        self._stable_previous = None
        self._settle_deadline = None
        self._settle_retries = 0
        self._log(frame, event, payload)
        return Action(frame.frame_id, frame.timestamp, payload)

    def _crop(self, frame: StampedFrame, state: GameState) -> ScaleCrop:
        return scale_crop(frame, state.map_hover, self.config,
                          band_confirmed=self._card_band.observe(state.map_hover))

    def _observe_stability(self, frame: StampedFrame, state: GameState) -> None:
        current = self._crop(frame, state)
        stable = False
        if self._stable_previous is not None and self._stable_frame_id == frame.frame_id - 1:
            mask = pair_mask(self._stable_previous, current, self.config)
            stable = zoom_pair_stable(self._stable_previous[0], current[0], mask, self.config)
        self._stable_comparisons = self._stable_comparisons + 1 if stable else 0
        self._stable_previous = current
        self._stable_frame_id = frame.frame_id

    def _zoom_target(self) -> int:
        far = self.config.far_zoom_taps
        if self.state == MapPanState.RESCUE_ZOOM:
            return self.config.rescue_zoom_taps or len(self.config.zoom_in_expected_ratios)
        return far + self.config.near_zoom_taps if self.state == MapPanState.ZOOM_NEAR else far

    def _rescue_start(self, frame: StampedFrame, hover: MapHoverResult | None) -> Action | None:
        if self.rescued:
            return self._finish(frame, "wrong_card")
        self.rescued = True
        self._wrong_pushes = self._confirm_count = self._no_progress = 0
        self._last_confirm_id = None
        self._zoom_pending = None
        self._zoom_retries = 0
        self._state = MapPanState.RESCUE_ZOOM
        self._log(frame, "rescue_start", level_taps=self.level_taps,
                  card_title=hover.title if hover is not None else None)
        if self.level_taps >= self._zoom_target():
            self.level = "RESCUE"
            self._state = MapPanState.RESCUE_FINE
        return None

    def _infer_steps(self, ratio: float) -> int:
        """Return the rig level steps (1-3) whose expected product matches ratio, or 0."""
        expected_ratios = self.config.zoom_in_expected_ratios
        inward = self._zoom_direction == "in"
        directed = ratio if inward else 1 / ratio
        best: tuple[int, float] | None = None
        for steps in (1, 2, 3):
            start = self.level_taps if inward else self.level_taps - steps
            if start < 0 or start + steps > len(expected_ratios):
                break
            expected = math.prod(expected_ratios[start:start + steps])
            error = abs(directed - expected) / expected
            if error <= self.config.zoom_in_ratio_tolerance_fraction and (best is None or error < best[1]):
                best = (steps, error)
        return 0 if best is None else best[0]

    def _saturation_movement(
        self, measurement: ScaleMeasurement, valid: bool, mad: float | None,
    ) -> tuple[str, float | None]:
        """Classify a zoom-out tap as moved/noop/indeterminate; also return any reliable ratio estimate."""
        config = self.config
        ratio = measurement.ratio
        stage1 = measurement.stage1_ratio
        stage1_reliable = (measurement.stage1_inliers >= config.zoom_moved_stage1_inliers
                           and math.isfinite(stage1) and stage1 > 0)
        if (valid and abs(ratio - 1) < config.zoom_noop_tolerance) or (
                mad is not None and mad < config.zoom_stability_mad):
            return "noop", None
        delta = config.zoom_moved_ratio_delta
        if valid and abs(ratio - 1) > delta:
            estimate: float | None = ratio
        elif stage1_reliable and abs(stage1 - 1) > delta:
            estimate = stage1
        else:
            estimate = None
        if estimate is not None or (mad is not None and mad > config.zoom_unstable_mad):
            return "moved", estimate
        return "indeterminate", None

    def _zoom(self, frame: StampedFrame, state: GameState) -> Action | None:
        if self._stable_comparisons < self.config.zoom_settle_frames:
            if self._settle_deadline is None:
                self._settle_deadline = frame.frame_id + max(1, self.config.zoom_settle_frames)
            if frame.frame_id >= self._settle_deadline:
                self._settle_retries += 1
                self._log(frame, "decision", not_settled=True, settle_retry=self._settle_retries,
                          stable_comparisons=self._stable_comparisons)
                if self._settle_retries > self.config.max_zoom_retries:
                    return self._finish(frame, "zoom_failed")
                self._settle_deadline = frame.frame_id + max(1, self.config.zoom_settle_frames)
            return None
        self._settle_deadline = None
        self._settle_retries = 0
        if not self._reads_fresh(state):
            return None
        saturating = self.state == MapPanState.ZOOM_FAR and not self._saturated
        if self._zoom_pending is None:
            if not saturating:
                self._zoom_direction = "in" if self.level_taps < self._zoom_target() else "out"
            self._zoom_pending = self._crop(frame, state)
            name = self.config.zoom_in_command if self._zoom_direction == "in" else self.config.zoom_out_command
            return self._issue(frame, dict(self.commands.get(name)()), "zoom", zoom=True)
        before = self._zoom_pending
        after = self._crop(frame, state)
        mask = pair_mask(before, after, self.config)
        measurement = measure_scale_stages(before[0], after[0], mask)
        ratio, inliers = measurement.ratio, measurement.inliers
        valid = bool(measurement.valid) and math.isfinite(ratio) and ratio > 0
        noop = valid and abs(ratio - 1) < self.config.zoom_noop_tolerance
        extra: dict[str, Any] = {}
        estimate: float | None = None
        if saturating:
            mad = masked_mad(before[0], after[0], mask)
            movement, estimate = self._saturation_movement(measurement, valid, mad)
            extra = {"scale_mad": mad, "stage1_ratio": measurement.stage1_ratio,
                     "stage1_inliers": measurement.stage1_inliers, "saturation_tap": movement,
                     "refined_valid": valid}
            # Saturation only needs moved/no-op; the refined ratio need not be valid.
            noop = movement == "noop"
            valid = movement != "indeterminate"
            if estimate is not None:
                ratio = estimate
        steps = self._infer_steps(ratio) if valid and not noop and not saturating else 0
        self._log(frame, "decision", scale_ratio=ratio, scale_inliers=inliers, scale_valid=valid,
                  level_steps=steps, level_index=self.level_taps, **extra)
        if not valid:
            # Indeterminate: the tap may have zoomed. Re-measure the same before frame; never resend.
            self._zoom_retries += 1
            if self._zoom_retries > self.config.max_zoom_retries:
                return self._finish(frame, "zoom_failed")
            self._gate_until = frame.frame_id + self.config.loop_margin_frames + self.config.zoom_settle_frames
            self._stable_comparisons = 0
            self._stable_previous = None
            self._log(frame, "decision", remeasure=self._zoom_retries)
            return None
        self._zoom_pending = None
        if noop:
            if saturating:
                self._saturated = True
                self._zoom_direction = "in"
                self._zoom_retries = 0
                self.level_taps = 0
                return None
            if self.state == MapPanState.RESCUE_ZOOM and self._zoom_direction == "in":
                self._zoom_retries = 0
                self.level = "RESCUE"
                self._state = MapPanState.RESCUE_FINE
                return None
            # Only a valid no-op proves the tap was dropped and justifies resending it.
            self._zoom_retries += 1
            if self._zoom_retries > self.config.max_zoom_retries:
                return self._finish(frame, "zoom_failed")
            return None
        if saturating:
            # A direction estimate of 1 or more means the out-tap zoomed in.
            if estimate is not None and estimate >= 1:
                return self._finish(frame, "zoom_failed")
            self._zoom_retries = 0
            self._saturation_taps += 1
            if self._saturation_taps >= self.config.max_zoom_taps:
                return self._finish(frame, "zoom_failed")
            return None
        if not steps:
            return self._finish(frame, "zoom_failed")
        self._zoom_retries = 0
        self.level_taps += steps if self._zoom_direction == "in" else -steps
        # Scale the prediction about the fixed reticle, not about the ROI centre.
        if self._position is not None:
            center = np.array(self.config.reticle_center)
            self._position = center + (self._position - center) * ratio
        if self.state == MapPanState.RESCUE_ZOOM:
            self._rescue_scale *= ratio
        target = self._zoom_target()
        if self.state == MapPanState.RESCUE_ZOOM and self.level_taps >= target:
            self.level = "RESCUE"
            self._state = MapPanState.RESCUE_FINE
            return None
        if self.level_taps != target:
            if (self.level_taps > target) == (self._zoom_direction == "in"):
                self._log(frame, "decision", zoom_overshoot=abs(self.level_taps - target),
                          level_index=self.level_taps, target_level=target)
            return None
        if self.state == MapPanState.ZOOM_FAR:
            self.level = "FAR"
            self._state = MapPanState.SELECT
        elif self.state == MapPanState.ZOOM_NEAR:
            self.level = "NEAR"
            self._state = MapPanState.FINE
        else:
            self.level = "FAR"
            self._state = MapPanState.CONFIRM
        return None

    def _integrate(self, state: GameState) -> None:
        result = state.map_pan
        if result is None or (self._last_pan_id is not None and result.frame_id <= self._last_pan_id):
            return
        previous_id = self._last_pan_id
        self._last_pan_id = result.frame_id
        if self._push is None or result.frame_id <= self._push["start_id"]:
            return
        if previous_id is not None and result.frame_id - result.span_frames > previous_id:
            self._push_invalid = True
            self._push_missing += self._moving_frames(previous_id, result.frame_id - result.span_frames)
        if not result.valid:
            self._push_invalid = True
            self._push_missing += self._moving_frames(result.frame_id - result.span_frames, result.frame_id)
            return
        motion = np.array([result.dx, result.dy])
        assert self._fps is not None
        expected = self._push["expected_speed"] * result.span_frames / self._fps
        if np.linalg.norm(motion) > self.config.snap_jump_factor * max(expected, 1):
            self._push_snap = True
        self._push_motion += motion
        if self._position is not None:
            self._position += motion

    def _moving_frames(self, first: int, last: int) -> int:
        """Frames in (first, last] during which the current push can still move the map."""
        assert self._push is not None
        low = self._push["start_id"] + self.latency_frames
        high = self._push["end_id"] + self.latency_frames
        return max(0, min(last, high) - max(first, low))

    def _fresh_candidates(self, state: GameState) -> tuple[Candidate, ...] | None:
        read = state.map_icons
        if read is None or (self._last_icons_id is not None and read.frame_id <= self._last_icons_id):
            return None
        self._last_icons_id = read.frame_id
        if read.frame_id < self._fresh_from():
            return None
        return read.candidates

    def _associate(self, candidates: tuple[Candidate, ...], frame_id: int) -> Candidate | None:
        assert self._position is not None
        allowed = [c for c in candidates if c.kind == (self._selected_kind or self.target_kind) and not c.occluded]
        if not allowed:
            return None
        # Target identity: only icons near the odometry-tracked target position; never the nearest icon.
        prediction = self._position
        gate = min(self.config.association_radius_px, self.config.target_identity_radius_px)
        if self.state == MapPanState.RESCUE_FINE:
            # A hidden FAR icon's positional uncertainty grows with the zoom.
            gate *= self._rescue_scale
        if self._push is not None and self._push_invalid:
            # Dead-reckon only the frames without valid odometry, at the planned mean speed.
            missing = self._push_missing
            if self._last_pan_id is None or self._last_pan_id < frame_id - 3:
                missing += self._moving_frames(self._last_pan_id or self._push["start_id"], frame_id)
            assert self._fps is not None
            seconds = self._push["duration_ms"] / 1000
            estimate = self._push["distance_px"] / seconds * missing / self._fps
            norm = math.hypot(self._push["x"], self._push["y"]) or 1.0
            direction = np.array([self._push["x"], self._push["y"]], dtype=np.float64) / norm
            prediction = self._position - direction * estimate
            gate += self.config.dead_reckoning_error_fraction * estimate
        candidate = min(allowed, key=lambda c: math.hypot(c.cx - prediction[0], c.cy - prediction[1]))
        if math.hypot(candidate.cx - prediction[0], candidate.cy - prediction[1]) > gate:
            return None
        self._position = np.array([candidate.cx, candidate.cy], dtype=np.float64)
        self._rescue_scale = 1.0
        self._lost_reads = 0
        return candidate

    def _card_kind(self) -> str:
        return "whisper" if self.target_kind == "whisper_fight" else "waypoint"

    def _wrong_card_snapped(self, state: GameState) -> bool:
        """A fresh, unambiguous hover card that is not the tracked target.

        Another kind ("other", or the wrong known kind) is never the target; a card of the
        target kind is a decoy when the tracked target is farther than
        target_identity_radius_px from the reticle.
        """
        hover = state.map_hover
        if (hover is None or hover.frame_id < self._fresh_from() or hover.ambiguous
                or hover.card_rect is None or hover.card_kind is None):
            return False
        if hover.card_kind != self._card_kind():
            return True
        return self._position is not None and float(np.linalg.norm(
            self._position - self.config.reticle_center,
        )) > self.config.target_identity_radius_px

    def _card_matches(self, state: GameState, candidates: tuple[Candidate, ...]) -> bool:
        hover = state.map_hover
        if hover is None or hover.frame_id < self._fresh_from() or hover.ambiguous or hover.card_rect is None:
            return False
        if hover.card_kind != self._card_kind():
            return False
        if self.expected_title is not None and (hover.title is None or self.expected_title.casefold() not in hover.title.casefold()):
            return False
        selected = [c for c in candidates if c.state == "selected"]
        if selected:
            return any(c.kind == (self._selected_kind or self.target_kind) and not c.occluded
                       and self._position is not None
                       and math.hypot(c.cx - self._position[0], c.cy - self._position[1]) < 12
                       for c in selected)
        return self._position is not None and np.linalg.norm(
            self._position - self.config.reticle_center,
        ) <= self.config.neighbours_radius_px

    def _end_push(self, frame: StampedFrame, candidate: Candidate | None) -> None:
        assert self._push is not None and self._push_origin is not None and self._position is not None
        movement = self._position - self._push_origin if self._push_invalid else self._push_motion
        distance = float(np.linalg.norm(movement))
        duration = self._push["duration_ms"] / 1000
        if candidate is not None and candidate.state == "selected" and self._push_invalid:
            self._push_snap = True
        motion_known = not self._push_invalid or candidate is not None
        if motion_known:
            if distance < self.config.progress_min_px:
                self._no_progress += 1
            else:
                self._no_progress = 0
        if (motion_known and distance >= self.config.progress_min_px and not self._push_snap
                and not self._push["hold"] and not self._push["ramp"]):
            observed = distance / (duration * self._push["magnitude"] / 100)
            gain = self.config.speed_learning_gain
            self.speed_estimates[self.level] = (1 - gain) * self.speed_estimates[self.level] + gain * observed
        offset = self._position - self.config.reticle_center
        if self._previous_offset is not None:
            for axis in (0, 1):
                if offset[axis] * self._previous_offset[axis] < 0:
                    self._gains[axis] *= 0.5
        self._previous_offset = offset.copy()
        self._log(frame, "decision", measured_motion=movement.tolist(), snap=self._push_snap,
                  fallback=self._push_invalid, associated=candidate is not None, motion_known=motion_known)
        self._push = None

    def _start_push(self, frame: StampedFrame, *, wrong_card: bool = False) -> Action | None:
        assert self._position is not None and self._fps is not None
        if self._pushes >= self.config.max_pushes:
            return self._finish(frame, "pan_timeout")
        offset = self._position - self.config.reticle_center
        distance = float(np.linalg.norm(offset))
        prior = self.config.far if self.level == "FAR" else self.config.near
        upper = max(prior.hold_cap, self.speed_estimates[self.level])
        magnitude = min(self.config.stick_magnitude, math.floor(
            100 * self.config.max_compare_px / (upper * 3 / self._fps * 1.06),
        ))
        if magnitude < 1:
            raise ValueError("speed prior cannot satisfy max_compare_px at this cadence")
        direction = offset * self._gains
        length = float(np.linalg.norm(direction))
        if length == 0:
            direction = np.array([1.0, 0.0])
            length = 1.0
        direction /= length
        if self.state == MapPanState.COARSE:
            length *= self.config.push_undershoot
        speed = self.speed_estimates[self.level]
        # Preserve gain near the cursor instead of repeatedly overshooting with
        # a full-stick minimum-duration push.
        magnitude = min(magnitude, max(1, math.floor(
            100000 * length / (speed * self.config.min_push_ms),
        )))
        scale = magnitude / 100
        duration = round(1000 * length / (speed * scale))
        # Long pushes accelerate: plan them with the hold ramp, not the constant tap speed.
        ramp = duration / 1000 > self.config.ramp_min_s
        if ramp:
            duration = round(1000 * ramp_duration_s(prior, length / scale))
        hold = not wrong_card and not self._hold_used and distance >= self.config.hold_threshold_px
        maximum = self.config.max_hold_ms if hold else self.config.max_push_ms
        # Inside near_radius: single taps only, each followed by one evaluation.
        tap = distance <= self.config.near_radius_px
        if tap:
            ramp = hold = False
            maximum = min(maximum, self.config.burst_ms)
        if wrong_card:
            maximum = min(maximum, self.config.wrong_card_max_ms)
            self._wrong_pushes += 1
        duration = min(maximum, max(self.config.min_push_ms, duration))
        ramp = ramp and duration / 1000 > self.config.ramp_min_s
        seconds = duration / 1000
        planned = scale * (ramp_distance_px(prior, seconds) if ramp else speed * seconds)
        expected = upper if hold else ramp_speed_px_s(prior, seconds) if ramp else speed
        if hold:
            self._hold_used = True
        self._pushes += 1
        self._push_origin = self._position.copy()
        self._push_motion = np.zeros(2)
        self._push_invalid = self._push_snap = False
        self._push_missing = 0
        self._push = {
            "start_id": frame.frame_id, "end_id": frame.frame_id + math.ceil(duration * self._fps / 1000),
            "last_resend": frame.frame_id, "duration_ms": duration, "hold": hold, "ramp": ramp,
            "magnitude": magnitude, "upper_speed": upper * magnitude / 100, "distance_px": planned, "tap": tap,
            "expected_speed": expected * magnitude / 100,
            "x": round(float(direction[0]) * magnitude), "y": round(float(direction[1]) * magnitude),
            "stopped": False,
        }
        payload = map_pan_burst(self._push["x"], self._push["y"], min(duration, self.config.burst_ms))
        return self._issue(frame, payload, "push")

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self.outcome is not None:
            return None
        action = self._decide(frame, state, services)
        self._update_phase(frame)
        return action

    def _decide(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self._last_frame_id is not None and frame.frame_id <= self._last_frame_id:
            raise ValueError("skill frame IDs must increase")
        if not math.isfinite(frame.timestamp) or (self._last_timestamp is not None and frame.timestamp < self._last_timestamp):
            raise ValueError("skill timestamps must be finite and monotonic")
        self._last_frame_id, self._last_timestamp = frame.frame_id, frame.timestamp
        if self._fps is None:
            capture = services.get("capture")
            fps = getattr(capture, "fps", None)
            if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
                raise ValueError("map pan requires capture.fps from hardware configuration")
            self._fps = float(fps)
        if self._start is None:
            self._start = frame.timestamp
            self.survival.expect_absence_until(frame.timestamp + self.config.max_seconds)
        if frame.timestamp - self._start >= self.config.max_seconds:
            return self._finish(frame, "pan_timeout")
        hover = state.map_hover
        if hover is not None and hover.frame_id != self._last_hover_id:
            self._last_hover_id = hover.frame_id
            self._map_bad_reads = self._map_bad_reads + 1 if state.screen_mode != "MAP" or not hover.reticle_present else 0
            self._map_seen = self._map_seen or self._map_bad_reads == 0
        elif state.screen_mode != "MAP":
            self._map_bad_reads += 1
        if self._map_bad_reads >= self.config.map_lost_reads:
            return self._finish(frame, "map_lost")
        pushing = self._push is not None and not self._push["stopped"]
        # The release resets stability, so comparing frames during a push is wasted work.
        if state.screen_mode == "MAP" and not pushing:
            self._observe_stability(frame, state)
        self._integrate(state)
        if self._push is not None and not self._push["stopped"]:
            if frame.frame_id >= self._push["end_id"]:
                self._push["stopped"] = True
                return self._issue(frame, map_pan_burst(0, 0, 1), "release")
            # Bursts never extend past end_id; a tap is one burst covering its whole duration.
            if not self._push["tap"] and frame.frame_id - self._push["last_resend"] >= math.ceil(
                    self.config.resend_ms * self._fps / 1000):
                self._push["last_resend"] = frame.frame_id
                remaining = math.ceil((self._push["end_id"] - frame.frame_id) * 1000 / self._fps)
                payload = map_pan_burst(self._push["x"], self._push["y"], min(remaining, self.config.burst_ms))
                return self._issue(frame, payload, "resend")
            return None
        if frame.frame_id < self._gate_until or state.screen_mode != "MAP":
            return None
        if self.state in (MapPanState.ZOOM_FAR, MapPanState.ZOOM_NEAR, MapPanState.ZOOM_BACK,
                          MapPanState.RESCUE_ZOOM):
            return self._zoom(frame, state)
        if not self._reads_fresh(state):
            return None
        candidates = self._fresh_candidates(state)
        if candidates is None:
            return None
        if self._push is not None and (
            self._last_pan_id is None or self._last_pan_id < frame.frame_id - 3
        ):
            self._push_invalid = True
        if self.state == MapPanState.SELECT:
            center = self.config.reticle_center
            allowed = tuple(c for c in candidates if (c.kind == self.target_kind or
                            (self.include_city and c.kind == "city")) and not c.occluded and not any(
                math.hypot(c.cx - x, c.cy - y) <= self.config.neighbours_radius_px for x, y in self.reject_positions
            ))
            chosen = self.selector(allowed) if self.selector is not None else (
                min(allowed, key=lambda c: math.hypot(c.cx - center[0], c.cy - center[1])) if allowed else None
            )
            if chosen is None:
                center_rejected = any(
                    math.hypot(x - center[0], y - center[1]) <= self.config.neighbours_radius_px
                    for x, y in self.reject_positions
                )
                if self.selector is None and not center_rejected and not self.include_city:
                    self._position = np.array(center, dtype=np.float64)
                    if self._card_matches(state, candidates):
                        self._state = MapPanState.CONFIRM
                        self._log(frame, "decision", selected_kind=self.target_kind, card_proof=True)
                        return None
                    self._position = None
                self._lost_reads += 1
                if self._lost_reads >= self.config.target_lost_reads:
                    return self._finish(frame, "target_lost")
                return None
            if chosen not in allowed:
                raise ValueError("selector returned a candidate outside the eligible set")
            self._selected_kind = chosen.kind
            self._position = np.array([chosen.cx, chosen.cy], dtype=np.float64)
            if self.selected_position is None:
                self.selected_position = (float(chosen.cx), float(chosen.cy))
                self.selected_level_taps = self.level_taps
            self._state = MapPanState.COARSE
            self._log(frame, "decision", selected_kind=chosen.kind)
        candidate = self._associate(candidates, frame.frame_id)
        assert self._position is not None
        if self._push is not None:
            self._end_push(frame, candidate)
        blind = np.linalg.norm(self._position - self.config.reticle_center) <= self.config.neighbours_radius_px
        if (self._wrong_pushes >= self.config.wrong_card_max_pushes and
                (self._wrong_card_snapped(state) or
                 (self.state == MapPanState.RESCUE_FINE and hover is not None
                  and hover.frame_id >= self._fresh_from() and not hover.ambiguous
                  and hover.card_rect is not None and hover.card_kind is not None
                  and not self._card_matches(state, candidates)))):
            return self._rescue_start(frame, hover)
        distance = float(np.linalg.norm(self._position - self.config.reticle_center))
        fine_card = (self.state == MapPanState.FINE
                     and self.config.near_radius_px < distance <= self.config.fine_card_accept_radius_px
                     and self._card_matches(state, candidates))
        if fine_card and hover is not None:
            if hover.frame_id != self._last_confirm_id:
                self._last_confirm_id = hover.frame_id
                self._confirm_count += 1
                self._log(frame, "decision", confirm_frame_id=hover.frame_id, confirm_count=self._confirm_count)
            if self._confirm_count >= self.config.confirm_reads:
                self._log(frame, "decision", card_accept=True)
                return self._finish(frame, "on_target")
            return None
        if self.state == MapPanState.FINE:
            self._confirm_count = 0
            self._last_confirm_id = None
        if self._no_progress >= self.config.max_no_progress and self.state != MapPanState.CONFIRM:
            return self._finish(frame, "no_progress")
        if self.state != MapPanState.CONFIRM and self._wrong_card_snapped(state):
            assert hover is not None
            self._log(frame, "wrong_card", card_kind=hover.card_kind, card_rect=list(hover.card_rect or ()),
                      wrong_pushes=self._wrong_pushes,
                      target_distance=float(np.linalg.norm(self._position - self.config.reticle_center)))
            if self._wrong_pushes >= self.config.wrong_card_max_pushes:
                return self._rescue_start(frame, hover)
            return self._start_push(frame, wrong_card=True)
        if candidate is None and not blind:
            self._lost_reads += 1
            if self._lost_reads >= self.config.target_lost_reads:
                return self._finish(frame, "target_lost")
            return None
        matches = self._card_matches(state, candidates)
        if matches and self.level == "FAR":
            self._state = MapPanState.CONFIRM
        if self.state == MapPanState.CONFIRM:
            if matches and hover is not None:
                if hover.frame_id != self._last_confirm_id:
                    self._last_confirm_id = hover.frame_id
                    self._confirm_count += 1
                    self._log(frame, "decision", confirm_frame_id=hover.frame_id, confirm_count=self._confirm_count)
                if self._confirm_count >= self.config.confirm_reads:
                    return self._finish(frame, "on_target")
                return None
            self._confirm_count = 0
            self._last_confirm_id = None
            if (hover is not None and hover.frame_id >= self._fresh_from() and not hover.ambiguous
                    and hover.card_rect is not None and hover.card_kind is not None):
                return self._rescue_start(frame, hover)
            if self._wrong_pushes >= self.config.wrong_card_max_pushes:
                return self._rescue_start(frame, hover)
            return self._start_push(frame, wrong_card=True)
        distance = float(np.linalg.norm(self._position - self.config.reticle_center))
        if self.state == MapPanState.RESCUE_FINE:
            if distance <= self.config.near_radius_px and matches and hover is not None:
                if hover.frame_id != self._last_confirm_id:
                    self._last_confirm_id = hover.frame_id
                    self._confirm_count += 1
                    self._log(frame, "decision", confirm_frame_id=hover.frame_id, confirm_count=self._confirm_count)
                if self._confirm_count >= self.config.confirm_reads:
                    return self._finish(frame, "on_target")
                return None
            self._confirm_count = 0
            self._last_confirm_id = None
            if (hover is not None and hover.frame_id >= self._fresh_from() and not hover.ambiguous
                    and hover.card_rect is not None and hover.card_kind is not None and not matches):
                if self._wrong_pushes >= self.config.wrong_card_max_pushes:
                    return self._rescue_start(frame, hover)
                return self._start_push(frame, wrong_card=True)
        if self.state == MapPanState.COARSE and distance <= self.config.coarse_radius_px:
            self._state = MapPanState.ZOOM_NEAR
            self._zoom_direction = "in"
            if not self.config.near_zoom_taps:
                self.level = "NEAR"
                self._state = MapPanState.FINE
            self._log(frame, "decision")
            return None
        if self.state == MapPanState.FINE and (
            distance <= self.config.near_radius_px
        ):
            self._state = MapPanState.ZOOM_BACK
            self._zoom_direction = "out"
            if self.level_taps == self._zoom_target():
                self.level = "FAR"
                self._state = MapPanState.CONFIRM
            self._log(frame, "decision")
            return None
        return self._start_push(frame)
