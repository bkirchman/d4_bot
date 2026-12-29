from __future__ import annotations

import json
import logging
import math
import re
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, TextIO

import cv2

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.map_icons import Candidate, MapIconsResult
from d4_bot.detectors.phase_gate import PhaseGate
from d4_bot.map_pan_config import MapPanConfig
from d4_bot.processors.map_pan import MapPanSkill, MapPanState
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from d4_bot.whisper_select_config import WhisperSelectConfig


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def decide(title: str | None, objective: str | None, expiry: str | None,
           config: WhisperSelectConfig) -> tuple[bool, str, float | None]:
    minutes = None
    if expiry:
        normalized = normalize(expiry)
        hour = re.search(r"\b(?:(\d+(?:\.\d+)?)\s*)?hours?\b", normalized)
        if hour:
            minute = re.search(r"(\d+(?:\.\d+)?)\s*minutes?\b", normalized)
            minutes = float(hour.group(1) or 1) * 60 + (float(minute.group(1)) if minute else 0)
        else:
            match = re.search(r"(\d+(?:\.\d+)?)\s*(seconds?|minutes?)\b", normalized)
            if match:
                number = float(match.group(1))
                minutes = number / 60 if match.group(2).startswith("second") else number
    if not title or not normalize(title).startswith(normalize(config.title_prefix)):
        return False, "title", minutes
    if not objective or re.search(config.objective_pattern, normalize(objective)) is None:
        return False, "objective", minutes
    if minutes is None:
        return (False, "expiry_unread", None) if config.require_expiry else (True, "accepted", None)
    if minutes < config.min_expiry_minutes:
        return False, "expiry_short", minutes
    return True, "accepted", minutes


class WhisperSelectState(str, Enum):
    VISIT = "visit"
    READ = "read"
    DECIDE = "decide"
    SELECT = "select"
    VERIFY = "verify"
    TERMINAL = "terminal"


class WhisperSelectSkill:
    def __init__(self, commands: CommandRegistry, config: WhisperSelectConfig, map_pan_config: MapPanConfig,
                 survival: SurvivalReflex, latency_frames: int, *, allow_select: bool,
                 phase_gate: PhaseGate | None = None, log_stream: TextIO | None = None,
                 survey_stop_after_accepts: int | None = None, evidence_dir: Path | None = None,
                 target: dict | None = None) -> None:
        if not isinstance(allow_select, bool):
            raise ValueError("allow_select must be a boolean")
        if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
            raise ValueError("latency_frames must be a non-negative integer")
        if survey_stop_after_accepts is not None and (
                type(survey_stop_after_accepts) is not int or survey_stop_after_accepts < 1):
            raise ValueError("survey_stop_after_accepts must be a positive integer")
        if target is not None and survey_stop_after_accepts is not None:
            raise ValueError("target and survey mode are mutually exclusive")
        payload = dict(commands.get(config.select_command)())
        if set(payload) != {"button_1", "button_1_duration"} or payload["button_1"] != 1 or (
                type(payload["button_1_duration"]) is not int or payload["button_1_duration"] <= 0):
            raise ValueError("select_command must be a bounded A button press")
        self.commands, self.config, self.map_pan_config = commands, config, map_pan_config
        self.survival, self.latency_frames = survival, latency_frames
        self.allow_select, self.phase_gate, self.log_stream = allow_select, phase_gate, log_stream
        self.survey_stop_after_accepts, self.evidence_dir, self.target = survey_stop_after_accepts, evidence_dir, target
        self.survey: list[dict[str, Any]] = []
        self.evidence_path: Path | None = None
        self._survey_initialized = False
        self._survey_index: int | None = None
        self._selection_frame: StampedFrame | None = None
        self.state = WhisperSelectState.VISIT
        self.outcome: str | None = None
        self.record: dict[str, Any] | None = None
        self.visits = 0
        self.reject_positions: list[tuple[float, float]] = []
        self.rejects: list[dict[str, Any]] = []
        self.candidates: list[dict[str, Any]] = []
        self.logs: list[dict[str, Any]] = []
        self.child: MapPanSkill | None = None
        self._selection_state: GameState | None = None
        self._chosen: tuple[int, int] | None = None
        self._cost: float | None = None
        self._fresh_from = -1
        self._select_fresh_from = -1
        self._last_hover_id = -1
        self._last_hover: MapHoverResult | None = None
        self._last_icons: MapIconsResult | None = None
        self._last_screen_id: int | None = None
        self._map_bad_reads = 0
        self._fields: dict[str, dict[str, tuple[int, str]]] = {}
        self._agreed: dict[str, str] = {}
        self._read_started = 0.0
        self._presses = 0
        self._guard_read_again = False
        self._absence_until: float | None = None
        self._accepted_title = ""
        self._zoom_level_taps: int | None = None
        self._rescued = False
        self._visit_title: str | None = None
        self._visit_start_frame_id = -1
        self._on_target_far: tuple[float, float] | None = None
        self.player_far: tuple[float, float] | None = None
        self._pin_started = 0.0
        self._pin_presses = 0
        self._pin_last_id = -1
        self._pin_last_state: str | None = None
        self._pin_reads = 0

    @property
    def phase(self) -> str:
        return self.child.phase if self.state == WhisperSelectState.VISIT and self.child is not None else "evaluating"

    def _log(self, frame: StampedFrame, event: str, **extra: Any) -> None:
        entry = {"frame_id": frame.frame_id, "phase": self.state.value, "event": event, **extra}
        self.logs.append(entry)
        line = json.dumps(entry, sort_keys=True, allow_nan=False)
        if self.log_stream is None:
            logging.getLogger(__name__).info(line)
        else:
            self.log_stream.write(line + "\n")
            self.log_stream.flush()

    def _finish(self, frame: StampedFrame, outcome: str) -> None:
        self.outcome = outcome
        self.state = WhisperSelectState.TERMINAL
        self.survival.clear_expected_absence()
        if self.phase_gate is not None:
            self.phase_gate.active = True
        self._log(frame, "outcome", outcome=outcome)

    def _rank(self, candidates: tuple[Candidate, ...]) -> Candidate | None:
        state = self._selection_state
        icons = state.map_icons if state is not None else None
        if icons is None or state.map_icons_frame_id != icons.frame_id:
            return None
        travel = [c for c in icons.candidates if c.kind in ("waypoint", "city") and not c.occluded]
        def cost(candidate: Candidate) -> float:
            return min((math.hypot(candidate.cx - c.cx, candidate.cy - c.cy) for c in travel),
                       default=math.inf)
        if self.survey_stop_after_accepts is not None and not self._survey_initialized:
            self._survey_initialized = True
            fights = sorted((c for c in icons.candidates if c.kind == "whisper_fight"), key=cost)
            self.survey = [{"index": i, "position_far": [c.cx, c.cy],
                            "cost": cost(c) if math.isfinite(cost(c)) else None, "visited": False}
                           for i, c in enumerate(fights)]
            if self.evidence_dir is not None:
                self._write_survey_evidence(icons.frame_id)
        chosen = (min(candidates, key=lambda c: math.dist((c.cx, c.cy), self.target["position_far"]), default=None)
                  if self.target is not None else min(candidates, key=cost, default=None))
        if chosen is not None:
            if self.visits == 1 and self.player_far is None:
                self.player_far = tuple(self.map_pan_config.reticle_center)
            self._chosen = (chosen.cx, chosen.cy)
            value = cost(chosen)
            self._cost = value if math.isfinite(value) else None
            if self.survey_stop_after_accepts is not None:
                remaining = [(i, item) for i, item in enumerate(self.survey) if not item["visited"]]
                self._survey_index = min(remaining, key=lambda pair: math.dist(
                    pair[1]["position_far"], self._chosen))[0] if remaining else None
        return chosen

    def _write_survey_evidence(self, icons_frame_id: int) -> None:
        """Save the numbered FAR map picture. Evidence is optional: a failure is logged, never raised."""
        try:
            if self._selection_frame is None or self._selection_frame.frame_id != icons_frame_id:
                raise RuntimeError("survey evidence frame is unavailable")
            image = self._selection_frame.frame
            height, width = image.shape[:2]
            image = cv2.resize(image, (960, 540))
            for candidate in self.survey:
                x, y = candidate["position_far"]
                point = (round(x * 960 / width), round(y * 540 / height))
                cv2.circle(image, point, 12, (0, 255, 255), 2)
                cv2.putText(image, str(candidate["index"]), (point[0] + 14, point[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            self.evidence_dir.mkdir(parents=True, exist_ok=True)
            path = self.evidence_dir / f"survey_{icons_frame_id}.jpg"
            if not cv2.imwrite(str(path), image):
                raise OSError(f"could not write survey evidence: {path}")
            self.evidence_path = path
        except Exception as exc:  # evidence must never end a run
            line = json.dumps({"event": "survey_evidence_skipped", "icons_frame_id": icons_frame_id,
                               "error": str(exc)})
            if self.log_stream is None:
                logging.getLogger(__name__).warning(line)
            else:
                self.log_stream.write(line + "\n")
                self.log_stream.flush()

    def _start_read(self, frame: StampedFrame) -> None:
        self.state = WhisperSelectState.READ
        self._read_started = frame.timestamp
        self._fields = {name: {} for name in ("title", "objective", "expiry")}
        self._agreed = {}
        self._last_hover_id = -1
        self._last_hover = None
        if self.phase_gate is not None:
            self.phase_gate.active = True

    def _position_at_far(self, pos: tuple[float, float], level_taps: int | None) -> tuple[float, float]:
        if level_taps is None:
            return pos
        far = self.map_pan_config.far_zoom_taps
        ratios = self.map_pan_config.zoom_in_expected_ratios
        if not 0 <= level_taps <= len(ratios):
            raise ValueError(f"unknown map zoom level: {level_taps}")
        if level_taps == far:
            return pos
        scale = math.prod(ratios[min(far, level_taps):max(far, level_taps)])
        if level_taps > far:
            scale = 1 / scale
        # The zoom pivot is assumed to be the reticle centre.
        cx, cy = self.map_pan_config.reticle_center
        return cx + (pos[0] - cx) * scale, cy + (pos[1] - cy) * scale

    def _move_rejects(self, pos_far: tuple[float, float]) -> None:
        if self._chosen is not None:
            dx, dy = pos_far[0] - self._chosen[0], pos_far[1] - self._chosen[1]
            self.reject_positions = [(x + dx, y + dy) for x, y in self.reject_positions]
            for candidate in self.survey:
                x, y = candidate["position_far"]
                candidate["position_far"] = [x + dx, y + dy]
            if self.player_far is not None:
                self.player_far = (self.player_far[0] + dx, self.player_far[1] + dy)

    def _next_visit(self, frame: StampedFrame) -> None:
        if self.target is not None:
            self._finish(frame, "select_not_confirmed")
        elif self.visits >= self.config.max_visits:
            self._finish(frame, "surveyed" if any(item.get("accepted") for item in self.survey)
                         else "no_whisper_found")
        else:
            self.child = None
            self.state = WhisperSelectState.VISIT

    def _reject(self, frame: StampedFrame, reason: str, minutes: float | None = None) -> None:
        item = {"position": self._chosen, "cost": self._cost, "title": self._agreed.get("title"),
                "objective": self._agreed.get("objective"), "expiry": self._agreed.get("expiry"),
                "expiry_minutes": minutes, "reason": reason}
        self.rejects.append(item)
        self.candidates.append(item)
        self._record_survey(item, False)
        if self._on_target_far is not None:
            self.reject_positions.append(self._on_target_far)
        else:
            self.reject_positions.append(tuple(self.map_pan_config.reticle_center))
        self._next_visit(frame)

    def _reject_visit(self, frame: StampedFrame, child_outcome: str) -> None:
        assert self.child is not None
        pos = self.child.target_position
        if pos is None:
            pos = self._chosen
            pos_far = pos
        else:
            pos_far = self._position_at_far(pos, self.child.level_taps)
        if pos_far is not None:
            self._move_rejects(pos_far)
            self.reject_positions.append(pos_far)
        item = {"position": pos, "cost": self._cost, "title": self._visit_title,
                "objective": None, "expiry": None, "expiry_minutes": None,
                "reason": f"pan_{child_outcome}"}
        self.rejects.append(item)
        self.candidates.append(item)
        self._record_survey(item, False)
        self._log(frame, "visit_failed", child_outcome=child_outcome, pos=pos,
                  reject_count=len(self.rejects), card_title=self._visit_title)
        self._next_visit(frame)

    def _record_survey(self, item: dict[str, Any], accepted: bool) -> None:
        if self._survey_index is not None:
            candidate = self.survey[self._survey_index]
            candidate.update({key: item.get(key) for key in ("title", "objective", "expiry",
                                                              "expiry_minutes", "reason")})
            candidate.update(visited=True, accepted=accepted)
            if accepted:
                candidate.update({key: self.record[key] for key in (
                    "travel_mode", "whisper_far", "player_far", "nearest_travel_kind",
                    "nearest_travel_distance", "d_player", "d_travel", "zoom_level_taps")})

    def _travel(self) -> tuple[str | None, float | None]:
        icons = self._last_icons
        if icons is None or icons.frame_id < self._fresh_from:
            return None, None
        center = self.map_pan_config.reticle_center
        travel = [c for c in icons.candidates if c.kind in ("waypoint", "city") and not c.occluded]
        nearest = min(travel, key=lambda c: math.hypot(c.cx - center[0], c.cy - center[1]), default=None)
        return (nearest.kind, math.hypot(nearest.cx - center[0], nearest.cy - center[1])) if nearest else (None, None)

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        if self.outcome is not None:
            return None
        if self._absence_until is None:
            self._absence_until = frame.timestamp + (
                self.config.max_visits * (self.map_pan_config.max_seconds + self.config.read_timeout_seconds * 2)
                + 1.0)
        self.survival.expect_absence_until(self._absence_until)
        if self.state == WhisperSelectState.VERIFY:
            if frame.timestamp - self._pin_started > self.config.pin_confirm_seconds:
                self._finish(frame, "pin_not_confirmed")
                return None
            if self.phase_gate is not None and frame.frame_id >= self._fresh_from:
                self.phase_gate.active = True
            legend = state.map_legend
            if (frame.frame_id >= self._fresh_from and state.screen_mode == "MAP"
                    and legend is not None and legend.frame_id >= self._fresh_from
                    and legend.frame_id > self._pin_last_id):
                self._pin_last_id = legend.frame_id
                pin_state = legend.pin_state
                self._pin_reads = self._pin_reads + 1 if pin_state is not None and pin_state == self._pin_last_state else 1
                self._pin_last_state = pin_state
                self._log(frame, "pin_check", state=pin_state, presses=self._pin_presses)
                if pin_state == "pinned" and self._pin_reads >= 2:
                    assert self.record is not None
                    self.record["pinned_by"] = "x" if self._pin_presses else "auto"
                    self._log(frame, "select_done", presses=self._presses,
                              zoom_level_taps=self._zoom_level_taps, rescued=self._rescued)
                    self._finish(frame, "selected")
                    return None
                if pin_state == "unpinned" and self._pin_reads >= 2 and self._pin_presses == 0:
                    self._pin_presses = 1
                    self._pin_started = frame.timestamp
                    self._pin_reads = 0
                    self._pin_last_state = None
                    self._fresh_from = frame.frame_id + self.latency_frames + self.map_pan_config.loop_margin_frames
                    self._log(frame, "pin_check", state=pin_state, presses=self._pin_presses)
                    return Action(frame.frame_id, frame.timestamp, dict(self.commands.get("map_pin_location")()))
            return None
        if self.state == WhisperSelectState.VISIT:
            if self.child is None:
                self.visits += 1
                self._chosen = None
                self._cost = None
                self._on_target_far = None
                self._visit_title = None
                self._survey_index = None
                self._visit_start_frame_id = frame.frame_id
                self.child = MapPanSkill(
                    self.commands, self.map_pan_config, self.survival, self.latency_frames, "whisper_fight",
                    selector=self._rank, expected_title=self.config.title_prefix,
                    reject_positions=tuple(self.reject_positions), phase_gate=self.phase_gate, log_stream=self.log_stream)
                self._log(frame, "visit_start", visit=self.visits, rejects=self.reject_positions)
            self._selection_state = state
            if (self.evidence_dir is not None and state.map_icons is not None
                    and state.map_icons.frame_id == frame.frame_id):
                self._selection_frame = frame
            if (state.map_hover is not None and state.map_hover.frame_id >= self._visit_start_frame_id
                    and state.map_hover.card_kind == "whisper" and state.map_hover.title):
                self._visit_title = state.map_hover.title
            action = self.child.step(frame, state, services)
            if self.visits == 1 and self.player_far is None and getattr(self.child, "state", None) == MapPanState.SELECT:
                self.player_far = tuple(self.map_pan_config.reticle_center)
            self.survival.expect_absence_until(self._absence_until)
            if self.child.outcome is not None:
                self._log(frame, "child_outcome", outcome=self.child.outcome)
                if self.child.outcome in ("wrong_card", "target_lost", "no_progress", "pan_timeout"):
                    self._reject_visit(frame, self.child.outcome)
                elif self.child.outcome == "map_lost":
                    self._finish(frame, "map_lost")
                elif self.child.outcome != "on_target" or self._chosen is None:
                    self._finish(frame, "pan_failed")
                else:
                    self._zoom_level_taps = self.child.level_taps
                    self._rescued = self.child.rescued
                    pos = self.child.target_position
                    if pos is None:
                        pos = tuple(self.map_pan_config.reticle_center)
                    self._on_target_far = self._position_at_far(pos, self.child.level_taps)
                    self._move_rejects(self._on_target_far)
                    self._fresh_from = self.child._fresh_from()
                    self._select_fresh_from = self._fresh_from
                    self._start_read(frame)
            return action

        screen_id = state.screen_mode_frame_id
        if screen_id is not None and screen_id >= self._fresh_from and screen_id != self._last_screen_id:
            self._last_screen_id = screen_id
            self._map_bad_reads = self._map_bad_reads + 1 if state.screen_mode != "MAP" else 0
        if self._map_bad_reads >= self.map_pan_config.map_lost_reads:
            self._finish(frame, "map_lost")
            return None
        if state.screen_mode != "MAP":
            return None

        if (state.map_icons is not None and state.map_icons.frame_id >= self._fresh_from
                and state.map_icons_frame_id == state.map_icons.frame_id
                and (self._last_icons is None or state.map_icons.frame_id > self._last_icons.frame_id)):
            self._last_icons = state.map_icons
        hover = state.map_hover
        fresh = hover is not None and hover.frame_id >= self._fresh_from and hover.frame_id > self._last_hover_id
        if fresh and hover is not None:
            self._last_hover_id = hover.frame_id
            self._last_hover = hover

        if self.state == WhisperSelectState.READ:
            if fresh and hover is not None:
                if hover.card_kind != "whisper":
                    self._log(frame, "decide", accepted=False, reason="card_changed")
                    if self._guard_read_again or self.target is not None:
                        self._finish(frame, "select_not_confirmed")
                    else:
                        self._reject(frame, "card_changed")
                    return None
                for name in self._fields:
                    value = getattr(hover, name)
                    if value:
                        key = normalize(value)
                        count, _ = self._fields[name].get(key, (0, value))
                        self._fields[name][key] = (count + 1, value)
                        usable = name != "expiry" or re.search(r"\d|\bhours?\b", key) is not None
                        if usable and count + 1 >= self.config.field_agree_reads:
                            self._agreed[name] = value
                        self._log(frame, "field_read", field=name, value=value, count=count + 1,
                                  hover_frame_id=hover.frame_id)
            required = ("title", "objective", "expiry") if self.config.require_expiry else ("title", "objective")
            if all(name in self._agreed for name in required) or frame.timestamp - self._read_started >= self.config.read_timeout_seconds:
                self.state = WhisperSelectState.DECIDE
            else:
                return None
        if self.state == WhisperSelectState.DECIDE:
            accepted, reason, minutes = decide(self._agreed.get("title"), self._agreed.get("objective"),
                                                self._agreed.get("expiry"), self.config)
            self._log(frame, "decide", accepted=accepted, reason=reason, expiry_minutes=minutes)
            if not accepted:
                if self._guard_read_again or self.target is not None:
                    self._finish(frame, "select_not_confirmed")
                else:
                    self._reject(frame, reason, minutes)
                return None
            title = self._agreed["title"]
            if ((self._guard_read_again and normalize(title) != normalize(self._accepted_title))
                    or (self.target is not None and normalize(title) != normalize(self.target["title"]))):
                self._finish(frame, "select_not_confirmed")
                return None
            kind, distance = self._travel()
            target_far = self._position_at_far(tuple(self.map_pan_config.reticle_center), self._zoom_level_taps)
            player_distance = math.dist(target_far, self.player_far) if self.player_far is not None else None
            center = self.map_pan_config.reticle_center
            travel_distance = (math.dist(center, self._position_at_far((center[0] + distance, center[1]),
                                                                       self._zoom_level_taps))
                               if distance is not None else None)
            travel_observed = self._last_icons is not None and self._last_icons.frame_id >= self._fresh_from
            walk = player_distance is not None and (
                player_distance <= self.config.walk_radius_px
                or (travel_distance is not None and player_distance <= travel_distance)
                or (travel_distance is None and travel_observed))
            item = {"position": self._chosen, "cost": self._cost, "title": title,
                    "objective": self._agreed.get("objective"), "expiry": self._agreed.get("expiry"),
                    "expiry_minutes": minutes, "reason": reason}
            if not self._guard_read_again:
                self.candidates.append(item)
            self.record = {**item, "visits": self.visits,
                           "rejects": list(self.rejects), "chosen_position": self._chosen,
                           "nearest_travel_kind": kind, "nearest_travel_distance": distance,
                           "travel_mode": "walk" if walk else "teleport",
                           "d_player": player_distance, "d_travel": travel_distance,
                           "whisper_far": target_far, "player_far": self.player_far,
                           "zoom_level_taps": self._zoom_level_taps, "rescued": self._rescued}
            self._accepted_title = title
            if self.survey_stop_after_accepts is not None:
                self._record_survey(item, True)
                if sum(bool(candidate.get("accepted")) for candidate in self.survey) >= self.survey_stop_after_accepts:
                    self._finish(frame, "surveyed")
                else:
                    if self._on_target_far is not None:
                        self.reject_positions.append(self._on_target_far)
                    self._next_visit(frame)
                return None
            if not self.allow_select:
                self._finish(frame, "accepted_dry")
                return None
            self.state = WhisperSelectState.SELECT
            return None
        if self.state == WhisperSelectState.SELECT:
            latest = self._last_hover
            if (latest is None or latest.frame_id < self._select_fresh_from or latest.card_kind != "whisper"
                    or latest.ambiguous or not latest.title
                    or normalize(latest.title) != normalize(self._accepted_title)):
                if self._guard_read_again:
                    self._finish(frame, "select_not_confirmed")
                else:
                    self._guard_read_again = True
                    self._start_read(frame)
                return None
            self._presses += 1
            self._pin_started = frame.timestamp
            self._fresh_from = frame.frame_id + self.latency_frames + self.map_pan_config.loop_margin_frames
            self.state = WhisperSelectState.VERIFY
            if self.phase_gate is not None:
                self.phase_gate.active = False
            self._log(frame, "a_press", count=self._presses,
                      zoom_level_taps=self._zoom_level_taps, rescued=self._rescued)
            return Action(frame.frame_id, frame.timestamp, dict(self.commands.get(self.config.select_command)()))
        return None
