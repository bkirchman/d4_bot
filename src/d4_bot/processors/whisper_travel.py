from __future__ import annotations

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

    @property
    def record(self) -> dict[str, Any]:
        return {"whisper": self.select.record, "waypoint": self.waypoint.record}

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        self.last_press_kind = None
        if self.outcome is not None:
            return None
        if self.waypoint_active:
            action = self.waypoint.step(frame, state, services)
            self.last_press_kind = self.waypoint.last_press_kind
            self.outcome = self.waypoint.outcome
            return action
        action = self.select.step(frame, state, services)
        if self.select.outcome == "selected":
            self.waypoint_active = True
            if self.hover is not None:
                self.hover.text_enabled = False
        elif self.select.outcome is not None:
            self.outcome = self.select.outcome
        return action
