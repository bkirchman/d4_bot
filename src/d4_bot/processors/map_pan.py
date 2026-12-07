from __future__ import annotations

import json
import logging
import math
from enum import Enum
from typing import Any, Callable, Mapping, TextIO

import cv2
import numpy as np

from d4_bot.detectors.map_icons import Candidate, IconKind
from d4_bot.detectors.map_pan import measure_scale
from d4_bot.map_pan import map_pan_burst
from d4_bot.map_pan_config import MapPanConfig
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
    TERMINAL = "terminal"


Selector = Callable[[tuple[Candidate, ...]], Candidate | None]


def zoom_pair_stable(
    before: np.ndarray, after: np.ndarray, mask: np.ndarray, config: MapPanConfig,
) -> bool:
    if np.count_nonzero(mask):
        minimum, maximum, _, _ = cv2.minMaxLoc(before, mask=mask)
        if maximum > minimum and cv2.mean(cv2.absdiff(before, after), mask=mask)[0] < config.zoom_stability_mad:
            return True
    ratio, _, valid = measure_scale(before, after, mask)
    return valid and abs(ratio - 1) <= config.zoom_stability_tolerance


class MapPanSkill:
    """Pan an open map without activating the target or closing the map.

    Pass the hardware latency and a capture service exposing its configured FPS.
    Zoom payloads come from the configured command registry; confirmation uses
    settled image scale, never icon size. Burst refreshes continue the same push;
    only a new push/zoom decision is subject to the post-input settle gate.
    """

    def __init__(
        self, commands: CommandRegistry, config: MapPanConfig, survival: SurvivalReflex,
        latency_frames: int, target_kind: IconKind, selector: Selector | None = None, *,
        reject_positions: tuple[tuple[int, int], ...] = (), expected_title: str | None = None,
        log_stream: TextIO | None = None,
    ) -> None:
        config.validate_commands(commands)
        if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
            raise ValueError("latency_frames must be a non-negative integer")
        if target_kind not in ("whisper_fight", "waypoint", "city"):
            raise ValueError("unsupported map target kind")
        if expected_title is not None and (not isinstance(expected_title, str) or not expected_title.strip()):
            raise ValueError("expected_title must be non-empty when supplied")
        self.config = config
        self.commands = commands
        self.survival = survival
        self.latency_frames = latency_frames
        self.target_kind = target_kind
        self.selector = selector
        self.reject_positions = reject_positions
        self.expected_title = expected_title
        self.log_stream = log_stream
        self.logs: list[dict[str, Any]] = []
        self._state = MapPanState.ZOOM_FAR
        self._outcome: str | None = None
        self._start: float | None = None
        self._last_frame_id: int | None = None
        self._last_timestamp: float | None = None
        self.last_input_frame_id: int | None = None
        self._gate_until = -1
        self._zoom_direction = "out"
        self._zoom_pending: tuple[np.ndarray, np.ndarray] | None = None
        self._zoom_retries = 0
        self._stable_previous: tuple[np.ndarray, np.ndarray] | None = None
        self._stable_frame_id: int | None = None
        self._stable_comparisons = 0
        self._settle_deadline: int | None = None
        self._settle_retries = 0
        self._saturation_taps = 0
        self._near_remaining = 0
        self.level = "FAR"
        self.level_taps = 0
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
        self.speed_estimates = {"FAR": config.far.tap_speed_px_s, "NEAR": config.near.tap_speed_px_s}
        self._push: dict[str, Any] | None = None
        self._push_origin: np.ndarray | None = None
        self._push_motion = np.zeros(2)
        self._push_invalid = False
        self._push_snap = False
        self._fps: float | None = None

    @property
    def state(self) -> MapPanState:
        return self._state

    @property
    def outcome(self) -> str | None:
        return self._outcome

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

    def _crop(self, frame: StampedFrame, state: GameState) -> tuple[np.ndarray, np.ndarray]:
        x, y, w, h = self.config.scale_roi
        image = frame.frame
        if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
                or x + w > image.shape[1] or y + h > image.shape[0]):
            raise ValueError("scale_roi must fit the BGR decision frame")
        gray = cv2.cvtColor(image[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
        mask = np.ones(gray.shape, dtype=np.uint8)
        rectangles = [self.config.reticle_mask, *self.config.scale_hud_masks]
        if state.map_hover is not None and state.map_hover.card_rect is not None:
            rectangles.append(state.map_hover.card_rect)
        for rx, ry, rw, rh in rectangles:
            left, top, right, bottom = max(0, rx - x), max(0, ry - y), min(w, rx + rw - x), min(h, ry + rh - y)
            if right > left and bottom > top:
                mask[top:bottom, left:right] = 0
        return gray, mask

    def _observe_stability(self, frame: StampedFrame, state: GameState) -> None:
        current = self._crop(frame, state)
        stable = False
        if self._stable_previous is not None and self._stable_frame_id == frame.frame_id - 1:
            before, before_mask = self._stable_previous
            after, after_mask = current
            mask = before_mask & after_mask
            stable = zoom_pair_stable(before, after, mask, self.config)
        self._stable_comparisons = self._stable_comparisons + 1 if stable else 0
        self._stable_previous = current
        self._stable_frame_id = frame.frame_id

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
        if self._zoom_pending is None:
            self._zoom_pending = self._crop(frame, state)
            name = self.config.zoom_in_command if self._zoom_direction == "in" else self.config.zoom_out_command
            return self._issue(frame, dict(self.commands.get(name)()), "zoom", zoom=True)
        before, before_mask = self._zoom_pending
        after, after_mask = self._crop(frame, state)
        ratio, inliers, valid = measure_scale(before, after, before_mask & after_mask)
        noop = valid and abs(ratio - 1) < self.config.zoom_noop_tolerance
        saturating = self.state == MapPanState.ZOOM_FAR and self._zoom_direction == "out"
        if saturating:
            changed = valid and 0 < ratio < 1 - self.config.zoom_noop_tolerance
        else:
            index = self.level_taps if self._zoom_direction == "in" else self.level_taps - 1
            if not 0 <= index < len(self.config.zoom_in_expected_ratios):
                raise ValueError("zoom level is outside configured expected ratios")
            expected = self.config.zoom_in_expected_ratios[index]
            directed_ratio = ratio if self._zoom_direction == "in" else (1 / ratio if ratio > 0 else 0)
            changed = (valid and not noop and math.isfinite(directed_ratio)
                       and abs(directed_ratio - expected) <= self.config.zoom_in_ratio_tolerance_fraction * expected)
        self._log(frame, "decision", scale_ratio=ratio, scale_inliers=inliers, scale_valid=bool(valid))
        self._zoom_pending = None
        if saturating and noop:
            self._zoom_direction = "in"
            self._zoom_retries = 0
            self.level_taps = 0
            return None
        if not changed:
            self._zoom_retries += 1
            if self._zoom_retries > self.config.max_zoom_retries:
                return self._finish(frame, "zoom_failed")
            return None
        self._zoom_retries = 0
        if saturating:
            self._saturation_taps += 1
            if self._saturation_taps >= self.config.max_zoom_taps:
                return self._finish(frame, "zoom_failed")
        elif self.state == MapPanState.ZOOM_FAR:
            self.level_taps = 1
            self.level = "FAR"
            self._state = MapPanState.SELECT
        else:
            self.level_taps += 1 if self._zoom_direction == "in" else -1
            self._near_remaining -= 1
            # Scale the prediction about the fixed reticle, not about the ROI centre.
            if self._position is not None:
                center = np.array(self.config.reticle_center)
                self._position = center + (self._position - center) * ratio
            if not self._near_remaining:
                if self.state == MapPanState.ZOOM_NEAR:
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
        if not result.valid:
            self._push_invalid = True
            return
        motion = np.array([result.dx, result.dy])
        assert self._fps is not None
        expected = self._push["expected_speed"] * result.span_frames / self._fps
        if np.linalg.norm(motion) > self.config.snap_jump_factor * max(expected, 1):
            self._push_snap = True
        self._push_motion += motion
        if self._position is not None:
            self._position += motion

    def _fresh_candidates(self, state: GameState) -> tuple[Candidate, ...] | None:
        read = state.map_icons
        if read is None or (self._last_icons_id is not None and read.frame_id <= self._last_icons_id):
            return None
        self._last_icons_id = read.frame_id
        if read.frame_id < self._gate_until:
            return None
        return read.candidates

    def _associate(self, candidates: tuple[Candidate, ...]) -> Candidate | None:
        assert self._position is not None
        allowed = [c for c in candidates if c.kind == self.target_kind and not c.occluded]
        if not allowed:
            return None
        prediction = self._position
        gate = self.config.association_radius_px
        if self._push is not None and self._push_invalid and self._push_origin is not None:
            direction = np.array([self._push["x"], self._push["y"]], dtype=np.float64) / 100
            prediction = self._push_origin - direction * self.speed_estimates[self.level] * self._push["duration_ms"] / 1000
            gate += self._push["upper_speed"] * self._push["duration_ms"] / 1000
        candidate = min(allowed, key=lambda c: math.hypot(c.cx - prediction[0], c.cy - prediction[1]))
        if math.hypot(candidate.cx - prediction[0], candidate.cy - prediction[1]) > gate:
            return None
        self._position = np.array([candidate.cx, candidate.cy], dtype=np.float64)
        self._lost_reads = 0
        return candidate

    def _card_matches(self, state: GameState, candidates: tuple[Candidate, ...]) -> bool:
        hover = state.map_hover
        if hover is None or hover.frame_id < self._gate_until or hover.ambiguous or hover.card_rect is None:
            return False
        card_kind = "whisper" if self.target_kind == "whisper_fight" else "waypoint"
        if hover.card_kind != card_kind:
            return False
        if self.expected_title is not None and (hover.title is None or hover.title.casefold() != self.expected_title.casefold()):
            return False
        selected = [c for c in candidates if c.state == "selected"]
        if selected:
            return any(c.kind == self.target_kind and not c.occluded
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
        if motion_known and distance >= self.config.progress_min_px and not self._push_snap and not self._push["hold"]:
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
        # Preserve gain near the cursor instead of repeatedly overshooting with
        # a full-stick minimum-duration push.
        magnitude = min(magnitude, max(1, math.floor(
            100000 * length / (self.speed_estimates[self.level] * self.config.min_push_ms),
        )))
        duration = round(1000 * length / (self.speed_estimates[self.level] * magnitude / 100))
        hold = not wrong_card and not self._hold_used and distance >= self.config.hold_threshold_px
        maximum = self.config.max_hold_ms if hold else self.config.max_push_ms
        if wrong_card:
            maximum = min(maximum, self.config.wrong_card_max_ms)
            self._wrong_pushes += 1
        duration = min(maximum, max(self.config.min_push_ms, duration))
        if hold:
            self._hold_used = True
        self._pushes += 1
        self._push_origin = self._position.copy()
        self._push_motion = np.zeros(2)
        self._push_invalid = self._push_snap = False
        self._push = {
            "start_id": frame.frame_id, "end_id": frame.frame_id + math.ceil(duration * self._fps / 1000),
            "last_resend": frame.frame_id, "duration_ms": duration, "hold": hold,
            "magnitude": magnitude, "upper_speed": upper * magnitude / 100,
            "expected_speed": (upper if hold else self.speed_estimates[self.level]) * magnitude / 100,
            "x": round(float(direction[0]) * magnitude), "y": round(float(direction[1]) * magnitude),
            "stopped": False,
        }
        payload = map_pan_burst(self._push["x"], self._push["y"], min(duration, self.config.burst_ms))
        return self._issue(frame, payload, "push")

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self.outcome is not None:
            return None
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
        elif state.screen_mode != "MAP":
            self._map_bad_reads += 1
        if self._map_bad_reads >= self.config.map_lost_reads:
            return self._finish(frame, "map_lost")
        if state.screen_mode == "MAP":
            self._observe_stability(frame, state)
        self._integrate(state)
        if self._push is not None and not self._push["stopped"]:
            if frame.frame_id >= self._push["end_id"]:
                self._push["stopped"] = True
                return self._issue(frame, map_pan_burst(0, 0, 1), "release")
            if frame.frame_id - self._push["last_resend"] >= math.ceil(self.config.resend_ms * self._fps / 1000):
                self._push["last_resend"] = frame.frame_id
                remaining = math.ceil((self._push["end_id"] - frame.frame_id) * 1000 / self._fps)
                payload = map_pan_burst(self._push["x"], self._push["y"], min(remaining, self.config.burst_ms))
                return self._issue(frame, payload, "resend")
            return None
        if frame.frame_id < self._gate_until or state.screen_mode != "MAP":
            return None
        if self.state in (MapPanState.ZOOM_FAR, MapPanState.ZOOM_NEAR, MapPanState.ZOOM_BACK):
            return self._zoom(frame, state)
        candidates = self._fresh_candidates(state)
        if candidates is None:
            return None
        if self._push is not None and (
            self._last_pan_id is None or self._last_pan_id < frame.frame_id - 3
        ):
            self._push_invalid = True
        if self.state == MapPanState.SELECT:
            center = self.config.reticle_center
            allowed = tuple(c for c in candidates if c.kind == self.target_kind and not c.occluded and not any(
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
                if self.selector is None and not center_rejected:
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
            self._position = np.array([chosen.cx, chosen.cy], dtype=np.float64)
            self._state = MapPanState.COARSE
            self._log(frame, "decision", selected_kind=chosen.kind)
        candidate = self._associate(candidates)
        assert self._position is not None
        if self._push is not None:
            self._end_push(frame, candidate)
        if self._no_progress >= self.config.max_no_progress and self.state != MapPanState.CONFIRM:
            return self._finish(frame, "no_progress")
        blind = np.linalg.norm(self._position - self.config.reticle_center) <= self.config.neighbours_radius_px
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
            if self._wrong_pushes >= self.config.wrong_card_max_pushes:
                return self._finish(frame, "wrong_card")
            return self._start_push(frame, wrong_card=True)
        distance = float(np.linalg.norm(self._position - self.config.reticle_center))
        if self.state == MapPanState.COARSE and distance <= self.config.coarse_radius_px:
            self._state = MapPanState.ZOOM_NEAR
            self._zoom_direction = "in"
            self._near_remaining = self.config.near_zoom_taps
            if not self._near_remaining:
                self.level = "NEAR"
                self._state = MapPanState.FINE
            self._log(frame, "decision")
            return None
        if self.state == MapPanState.FINE and (
            distance <= self.config.near_radius_px or (candidate is not None and candidate.state == "selected")
        ):
            self._state = MapPanState.ZOOM_BACK
            self._zoom_direction = "out"
            self._near_remaining = self.config.near_zoom_taps
            if not self._near_remaining:
                self.level = "FAR"
                self._state = MapPanState.CONFIRM
            self._log(frame, "decision")
            return None
        return self._start_push(frame)
