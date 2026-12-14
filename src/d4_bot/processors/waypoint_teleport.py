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
from d4_bot.town_config import TownConfig
from d4_bot.waypoint_teleport_config import WaypointTeleportConfig


class WaypointTeleportSkill:
    def __init__(
        self, commands: CommandRegistry, config: WaypointTeleportConfig, pan: MapPanConfig,
        town: TownConfig, survival: SurvivalReflex, latency_frames: int,
        pin: MinimapPinDetector, *, stop_after_dialog: bool = False,
        phase_gate: PhaseGate | None = None, log_stream: TextIO | None = None,
    ) -> None:
        self.commands, self.config, self.pan, self.town = commands, config, pan, town
        self.survival, self.latency_frames, self.pin = survival, latency_frames, pin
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
        self._travel_kind: str | None = None
        self._dialog_seen = False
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
                self._travel_kind = self.child.selected_kind
                position = self.child.target_position
                self.record.update(pan_outcome=self.child.outcome, selected_kind=self._travel_kind,
                                   offsets=(None if position is None else
                                            (position[0] - self.pan.reticle_center[0],
                                             position[1] - self.pan.reticle_center[1])),
                                   travel_far=(self.child.selected_position
                                               if self.child.selected_level_taps == self.pan.far_zoom_taps else None))
                self._log(frame, "pan_outcome", outcome=self.child.outcome, selected_kind=self._travel_kind)
                if self.child.outcome != "on_target" or self._travel_kind not in ("waypoint", "city"):
                    self._finish(frame, "pan_failed")
                elif self.child.level_taps != self.pan.far_zoom_taps:
                    self.child.return_to_far()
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
                matches = (state.screen_mode == "MAP"
                           and (state.screen_mode_frame_id is None or state.screen_mode_frame_id >= self._fresh_from)
                           and hover.card_kind == "waypoint" and not hover.ambiguous and hover.card_rect is not None)
                self._count = self._count + 1 if matches else 0
                if matches and hover.title:
                    self.record["travel_title"] = hover.title
                elif not matches:
                    self.record["travel_title"] = None
                self._log(frame, "card_read", card_kind=hover.card_kind, title=hover.title,
                          read_frame=hover.frame_id, count=self._count)
                if self._count >= 2:
                    self.survival.expect_absence_until(frame.timestamp + self.config.dialog_timeout_seconds +
                                                       2 * self.town.leave_timeout_seconds +
                                                       self.town.arrive_timeout_seconds + self.town.confirm_timeout_seconds)
                    self.state = "dialog"
                    return self._press(frame, "travel", "press_a")
            if frame.timestamp - self._started >= self.config.card_timeout_seconds:
                self._finish(frame, "card_timeout")
            return None

        if self.state in ("dialog", "cancel"):
            result = state.teleport_dialog
            expected = self.state == "dialog"
            if (frame.timestamp - self._started <= self.config.dialog_timeout_seconds and result is not None
                    and result.frame_id >= self._fresh_from and result.frame_id > self._last_read):
                self._last_read = result.frame_id
                if expected and result.present:
                    self._dialog_seen = True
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
                        arrival_predicate=lambda s: s.screen_mode == "IN_WORLD",
                        read_frame=lambda s: s.screen_mode_frame_id,
                        reset_confirmation=lambda s: s.screen_mode != "IN_WORLD", wait_world=True,
                    )
                    return action
            if frame.timestamp - self._started >= self.config.dialog_timeout_seconds and frame.frame_id >= self._fresh_from:
                if expected and self._dialog_seen:
                    self._finish(frame, "dialog_not_confirmed")
                elif expected and self._travel_kind == "city":
                    self.record["walked"] = True
                    action = self._press(frame, "walk_close", "press_b")
                    self._finish(frame, "walk")
                    return action
                else:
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
                # Only reached after the transition arrived: the whisper is too close for a pin or route.
                self._finish(frame, "arrived_no_pin")
            return None
        raise RuntimeError(f"unknown waypoint teleport state: {self.state}")
