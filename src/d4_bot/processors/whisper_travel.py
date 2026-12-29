from __future__ import annotations

import math
import json
import logging
from typing import Any, Callable, Mapping

from framework.interfaces import Action, StampedFrame

from d4_bot.planner import Planner
from d4_bot.processors.waypoint_teleport import WaypointTeleportSkill
from d4_bot.processors.whisper_select import WhisperSelectSkill, WhisperSelectState, normalize
from d4_bot.skill_result import SkillResult, to_skill_result
from d4_bot.state import GameState


class WhisperToWaypoint:
    """Run selection followed by a full waypoint teleport."""

    def __init__(self, select: WhisperSelectSkill, waypoint: WaypointTeleportSkill, *, hover: Any = None,
                 planner: Planner | None = None, survey_factory: Callable[[], WhisperSelectSkill] | None = None,
                 select_factory: Callable[..., WhisperSelectSkill] | None = None) -> None:
        if planner is not None and select_factory is None:
            raise ValueError("planner requires a select_factory")
        if planner is not None and survey_factory is not None:
            select = survey_factory()
        if not getattr(select, "allow_select", True) or getattr(waypoint, "stop_after_dialog", False):
            raise ValueError("whisper travel requires selection and a full waypoint teleport")
        self.select = select
        self.waypoint = waypoint
        self.hover = hover
        self.planner, self.select_factory = planner, select_factory
        self._survey_result: SkillResult | None = None
        self._survey_started: tuple[int, float] | None = None
        self.waypoint_active = False
        self.outcome: str | None = None
        self.last_press_kind: str | None = None
        self._walk = False
        self._walk_fresh_from: int | None = None
        self._walk_started = 0.0

    @property
    def record(self) -> dict[str, Any]:
        seed = self.seed_bearing
        return {"whisper": self.select.record, "waypoint": self.waypoint.record,
                "seed_bearing": seed, "seed_length": None if seed is None else math.hypot(*seed)}

    @property
    def seed_bearing(self) -> tuple[float, float] | None:
        """Whisper minus travel point (player in walk mode), FAR map px, north-up with y down."""
        whisper = self.select.record or {}
        target = whisper.get("whisper_far")
        origin = (whisper.get("player_far") if whisper.get("travel_mode") == "walk"
                  else self.waypoint.record.get("travel_far"))
        if target is None or origin is None:
            return None
        bearing = (float(target[0] - origin[0]), float(target[1] - origin[1]))
        return None if bearing == (0.0, 0.0) else bearing

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        self.last_press_kind = None
        if self.outcome is not None:
            return None
        if self.waypoint_active:
            if self._walk:
                if self._walk_fresh_from is None:
                    self._walk_fresh_from = frame.frame_id + self.select.latency_frames + self.select.map_pan_config.loop_margin_frames
                    self._walk_started = frame.timestamp
                    self.select.survival.expect_absence_until(frame.timestamp + self.waypoint.town.confirm_timeout_seconds)
                    self.last_press_kind = "direct_walk_close"
                    return Action(frame.frame_id, frame.timestamp, dict(self.select.commands.get("press_b")()))
                if (frame.frame_id >= self._walk_fresh_from and state.screen_mode == "IN_WORLD"
                        and state.screen_mode_frame_id is not None
                        and state.screen_mode_frame_id >= self._walk_fresh_from):
                    self.select.survival.clear_expected_absence()
                    self.outcome = "walk"
                elif frame.timestamp - self._walk_started >= self.waypoint.town.confirm_timeout_seconds:
                    self.select.survival.clear_expected_absence()
                    self.outcome = "map_close_timeout"
                return None
            action = self.waypoint.step(frame, state, services)
            self.last_press_kind = self.waypoint.last_press_kind
            self.outcome = self.waypoint.outcome
            return action
        if self._survey_started is None:
            self._survey_started = (frame.frame_id, frame.timestamp)
        if self._survey_result is not None:
            return self._choose(frame, state, services)
        action = self.select.step(frame, state, services)
        if self.planner is not None and self.select.outcome == "surveyed":
            start_frame, started = self._survey_started
            self._survey_result = to_skill_result("SELECT", self.select, "surveyed", start_frame,
                                                  frame.frame_id, frame.timestamp - started)
            return self._choose(frame, state, services)
        if self.select.outcome == "selected":
            self.waypoint_active = True
            self._walk = bool(self.select.record and self.select.record.get("travel_mode") == "walk")
            if self.hover is not None:
                self.hover.text_enabled = False
        elif self.select.outcome is not None:
            self.outcome = self.select.outcome
        return action

    def _choose(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        assert self.planner is not None and self._survey_result is not None and self.select_factory is not None
        survey = self.select
        survey.survival.expect_absence_until(frame.timestamp + survey.map_pan_config.max_seconds
                                             + survey.config.read_timeout_seconds)
        choice = self.planner.choose_whisper(self._survey_result)
        if choice is None:
            return None
        candidates = self._survey_result.facts["candidates"]
        event = {"event": "whisper_choice", "index": choice.index, "reason": choice.reason,
                 "candidates": len(candidates)}
        if survey.log_stream is not None:
            survey.log_stream.write(json.dumps(event, allow_nan=False) + "\n")
            survey.log_stream.flush()
        else:
            logging.getLogger(__name__).info(json.dumps(event, allow_nan=False))
        if choice.index is None:
            survey.survival.clear_expected_absence()
            self.outcome = "no_whisper_found"
            return None
        if (type(choice.index) is not int or not 0 <= choice.index < len(candidates)
                or not candidates[choice.index].get("accepted")):
            raise ValueError("planner selected an invalid or unaccepted whisper index")
        target = candidates[choice.index]
        child = self.select_factory(target=target)
        child.visits = survey.visits
        child.rejects = list(survey.rejects)
        child.player_far = survey.player_far
        child.reject_positions = [tuple(item["position_far"]) for i, item in enumerate(candidates)
                                  if i != choice.index]
        hover = state.map_hover
        if (choice.index == survey._survey_index and hover is not None
                and hover.frame_id >= survey._fresh_from and hover.card_kind == "whisper"
                and not hover.ambiguous and hover.title
                and normalize(hover.title) == normalize(target["title"])):
            child.record = dict(survey.record)
            child._accepted_title = target["title"]
            child._last_hover = hover
            child._last_hover_id = hover.frame_id
            child._fresh_from = survey._fresh_from
            child._select_fresh_from = survey._select_fresh_from
            child._zoom_level_taps = survey._zoom_level_taps
            child._rescued = survey._rescued
            child.state = WhisperSelectState.SELECT
        self.select = child
        self._survey_result = None
        return None
