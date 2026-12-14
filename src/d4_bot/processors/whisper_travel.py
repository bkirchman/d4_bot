from __future__ import annotations

import math
from typing import Any, Mapping

from framework.interfaces import Action, StampedFrame

from d4_bot.processors.waypoint_teleport import WaypointTeleportSkill
from d4_bot.processors.whisper_select import WhisperSelectSkill
from d4_bot.state import GameState


class WhisperToWaypoint:
    """Run selection followed by a full waypoint teleport."""

    def __init__(self, select: WhisperSelectSkill, waypoint: WaypointTeleportSkill, *, hover: Any = None) -> None:
        if not getattr(select, "allow_select", True) or getattr(waypoint, "stop_after_dialog", False):
            raise ValueError("whisper travel requires selection and a full waypoint teleport")
        self.select = select
        self.waypoint = waypoint
        self.hover = hover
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
        action = self.select.step(frame, state, services)
        if self.select.outcome == "selected":
            self.waypoint_active = True
            self._walk = bool(self.select.record and self.select.record.get("travel_mode") == "walk")
            if self.hover is not None:
                self.hover.text_enabled = False
        elif self.select.outcome is not None:
            self.outcome = self.select.outcome
        return action
