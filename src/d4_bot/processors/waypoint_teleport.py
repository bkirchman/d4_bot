from __future__ import annotations

import json
import logging
from typing import Any, Mapping, TextIO

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, StampedFrame

from d4_bot.detectors.minimap_pin import MinimapPinDetector
from d4_bot.detectors.phase_gate import PhaseGate
from d4_bot.map_pan_config import MapPanConfig
from d4_bot.processors.map_pan import MapPanSkill
from d4_bot.processors.teleport_transition import TeleportTransition
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from d4_bot.text import VocabularyMatcher
from d4_bot.town_config import TownConfig
from d4_bot.waypoint_teleport_config import WaypointTeleportConfig


class WaypointTeleportSkill:
    def __init__(
        self, commands: CommandRegistry, config: WaypointTeleportConfig, pan: MapPanConfig,
        town: TownConfig, survival: SurvivalReflex, latency_frames: int, matcher: VocabularyMatcher,
        pin: MinimapPinDetector, *, stop_after_dialog: bool = False,
        phase_gate: PhaseGate | None = None, log_stream: TextIO | None = None,
    ) -> None:
        self.commands, self.config, self.pan, self.town = commands, config, pan, town
        self.survival, self.latency_frames, self.matcher, self.pin = survival, latency_frames, matcher, pin
        self.stop_after_dialog, self.phase_gate, self.log_stream = stop_after_dialog, phase_gate, log_stream
        self.child = MapPanSkill(commands, pan, survival, latency_frames, "waypoint",
                                 include_city=True, phase_gate=phase_gate, log_stream=log_stream)
        self.state = "pan"
        self.outcome: str | None = None
        self.record: dict[str, Any] = {"travel_title": None, "walked": False, "teleport_outcome": None}
        self.last_press_kind: str | None = None
        self._fresh_from = -1
        self._last_read = -1
        self._count = 0
        self._title: str | None = None
        self._started = 0.0
        self._transition: TeleportTransition | None = None

    def _log(self, frame: StampedFrame, event: str, **values: Any) -> None:
        entry = {"frame_id": frame.frame_id, "phase": self.state, "event": event, **values}
        line = json.dumps(entry, sort_keys=True, allow_nan=False)
        if self.log_stream is None:
            logging.getLogger(__name__).info(line)
        else:
            self.log_stream.write(line + "\n")
            self.log_stream.flush()

    def _finish(self, frame: StampedFrame, outcome: str) -> None:
        self.outcome = outcome
        self.record["teleport_outcome"] = outcome
        self.survival.clear_expected_absence()
        if self.phase_gate is not None:
            self.phase_gate.active = True
        self._log(frame, "outcome", outcome=outcome)
        self.state = "terminal"

    def _press(self, frame: StampedFrame, kind: str, command: str) -> Action:
        self.last_press_kind = kind
        self._fresh_from = frame.frame_id + self.latency_frames + self.pan.loop_margin_frames
        self._last_read = -1
        self._count = 0
        self._started = frame.timestamp
        self._log(frame, "press", kind=kind)
        return Action(frame.frame_id, frame.timestamp, dict(self.commands.get(command)()))

    def step(self, frame: StampedFrame, state: GameState, services: Mapping[str, Any]) -> Action | None:
        self.last_press_kind = None
        if self.outcome is not None:
            return None
        if self.state == "pan":
            action = self.child.step(frame, state, services)
            if self.child.outcome is not None:
                self._log(frame, "pan_outcome", outcome=self.child.outcome)
                if self.child.outcome != "on_target":
                    self._finish(frame, "pan_failed")
                else:
                    self._fresh_from = self.child._fresh_from()
                    self._started = frame.timestamp
                    self.state = "card"
            return action

        if self.state == "card":
            hover = state.map_hover
            if (frame.timestamp - self._started <= self.config.card_timeout_seconds and hover is not None
                    and hover.frame_id >= self._fresh_from and hover.frame_id > self._last_read):
                self._last_read = hover.frame_id
                title = (self.matcher.match(hover.title) if hover.title and hover.card_kind == "waypoint"
                         and not hover.ambiguous and hover.card_rect is not None else None)
                if hover.card_kind != "waypoint" or hover.ambiguous or hover.card_rect is None:
                    self._count, self._title = 0, None
                elif hover.title:
                    self._count = self._count + 1 if title is not None and title == self._title else (1 if title else 0)
                    self._title = title
                self._log(frame, "card_title", title=title, read_frame=hover.frame_id, count=self._count)
                if self._count >= 2 and title is not None:
                    self.record["travel_title"] = title
                    if title.casefold() == self.config.current_town.casefold():
                        self.record["walked"] = True
                        action = self._press(frame, "walk_close", "press_b")
                        self._finish(frame, "walk")
                        return action
                    self.survival.expect_absence_until(frame.timestamp + self.config.dialog_timeout_seconds +
                                                       2 * self.town.leave_timeout_seconds +
                                                       self.town.arrive_timeout_seconds + self.town.confirm_timeout_seconds)
                    self.state = "dialog"
                    return self._press(frame, "travel", "press_a")
            if frame.timestamp - self._started >= self.config.card_timeout_seconds:
                self._finish(frame, "card_not_read")
            return None

        if self.state in ("dialog", "cancel"):
            result = state.teleport_dialog
            expected = self.state == "dialog"
            if (frame.timestamp - self._started <= self.config.dialog_timeout_seconds and result is not None
                    and result.frame_id >= self._fresh_from and result.frame_id > self._last_read):
                self._last_read = result.frame_id
                self._count = self._count + 1 if result.present == expected else 0
                self._log(frame, "dialog_read", present=result.present, read_frame=result.frame_id, count=self._count)
                if self._count >= 2:
                    if self.state == "cancel":
                        action = self._press(frame, "close", "press_b")
                        self._finish(frame, "dialog_cancelled")
                        return action
                    if self.stop_after_dialog:
                        self.state = "cancel"
                        return self._press(frame, "cancel", "press_b")
                    self.state = "transition"
                    action = self._press(frame, "accept", "press_a")
                    self._transition = TeleportTransition(
                        input_frame_id=frame.frame_id, input_timestamp=frame.timestamp,
                        latency_frames=self.latency_frames, loop_margin_frames=self.pan.loop_margin_frames,
                        cast_timeout_seconds=self.town.leave_timeout_seconds,
                        arrive_timeout_seconds=self.town.arrive_timeout_seconds,
                        confirm_timeout_seconds=self.town.confirm_timeout_seconds, confirm_reads=3,
                        arrival_predicate=lambda s: s.screen_mode == "IN_WORLD" and not s.in_town
                        and s.skill_bar_colored is not None,
                        read_frame=lambda s: s.in_town_frame_id, wait_world=True,
                    )
                    return action
            if frame.timestamp - self._started >= self.config.dialog_timeout_seconds:
                self._finish(frame, "dialog_not_seen" if expected else "dialog_not_cancelled")
            return None

        if self.state == "transition":
            assert self._transition is not None
            previous = self._transition.state
            self._transition.step(frame, state)
            if previous != self._transition.state:
                self._log(frame, "transition", previous=previous.value, phase=self._transition.state.value)
            if self._transition.outcome is not None:
                self.survival.clear_expected_absence()
                if self._transition.outcome != "arrived":
                    self._finish(frame, self._transition.outcome)
                else:
                    self.state = "pin"
                    self._started = frame.timestamp
                    self._fresh_from = frame.frame_id
            return None

        if self.state == "pin":
            result = self.pin.update(frame)
            read = self.pin.last_inference_frame_id
            if (frame.timestamp - self._started <= self.config.pin_timeout_seconds and read is not None
                    and read >= self._fresh_from and result.pin_visible):
                self._finish(frame, "ready_to_travel")
            elif frame.timestamp - self._started >= self.config.pin_timeout_seconds:
                self._finish(frame, "pin_missing")
            return None
        raise RuntimeError(f"unknown waypoint teleport state: {self.state}")
