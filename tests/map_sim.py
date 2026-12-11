from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import yaml

from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors.cadence import CadencedDetector
from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.map_icons import Candidate, IconKind, MapIconsResult
from d4_bot.detectors.map_pan import MapPanResult
from d4_bot.detectors.phase_gate import PhaseGate
from d4_bot.map_pan_config import load_map_pan_config
from d4_bot.processors.map_pan import MapPanSkill
from d4_bot.state import GameState
from d4_bot.survival import SurvivalReflex
from framework.interfaces import Action, StampedFrame


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SimIcon:
    name: str
    kind: IconKind
    x: float
    y: float


class MapSimulator:
    """Test-only map dynamics; geometric outputs use no private skill state.

    Grab radius, map extent, zoom limits and texture are adjustable test geometry,
    not claims of live calibration. The default release stops immediately, within
    W1's 0.25-second upper bound; release_tail_s can exercise slower settling.
    """

    def __init__(
        self, target: tuple[float, float] = (600, 0), *, kind: IconKind = "whisper_fight",
        seed: int = 1, delay: int = 3, prior_factor: float = 1,
        neighbour: SimIcon | None = None, hidden: bool = False, map_edge: float = 10000,
        zoom_broken: bool = False, expected_title: bool = False, release_tail_s: float = 0,
        near_speed: float = 600, reject_positions: tuple[tuple[int, int], ...] = (),
        phase_gate: bool | None = None,
    ) -> None:
        cv2.setNumThreads(2)
        self.config = load_map_pan_config(ROOT / "configs", "s14")
        self.config = replace(
            self.config, loop_margin_frames=delay,
            # Priors relative to the simulated true speeds (FAR 430, NEAR near_speed).
            far=replace(self.config.far, tap_speed_px_s=430 * prior_factor, learned_prior_px_s=430 * prior_factor),
            near=replace(self.config.near, tap_speed_px_s=near_speed * prior_factor,
                         learned_prior_px_s=near_speed * prior_factor),
        )
        hardware = yaml.safe_load((ROOT / "configs" / "hardware.yaml").read_text(encoding="utf-8-sig"))
        self.fps = float(hardware["capture"]["fps"])
        self.lag = int(hardware["capture"]["latency_frames"])
        self.delay = delay
        self.level_scales = [1.0]
        for ratio in (1 / 0.6165, 1 / 0.5334, 1 / 0.4169, 1 / 0.3008):
            self.level_scales.append(self.level_scales[-1] * ratio)
        self.zoom_broken = zoom_broken
        self.broken_zoom_direction: int | None = None
        # 1-based zoom taps received by the game: dropped taps do nothing, double taps move two levels.
        self.zoom_taps = 0
        self.dropped_zoom_taps: set[int] = set()
        self.double_zoom_taps: set[int] = set()
        # Paint a static hover card into the scale crop; optionally report it without a rect.
        self.card_artifact = False
        self.card_rect_unknown = False
        self.zoom_level = 4
        self.max_level = 4
        self.grab_radius = 20.0
        self.far_decoy_priority = False
        self.map_edge = map_edge
        self.near_speed = near_speed
        self.release_tail_s = release_tail_s
        self.hidden = hidden
        self.open = True
        self.now = 0
        self.map_offset = np.zeros(2)
        self.icons = [SimIcon("target", kind, *target)]
        if neighbour is not None:
            self.icons.append(neighbour)
        # Decoy icons grab the cursor and show an "other" card but are not map_icons candidates.
        self.decoys: set[str] = set()
        self.lock: str | None = None
        self.card_text: dict[str, tuple[str, str, str]] = {}
        self.lock_history: list[tuple[int, str | None]] = []
        self.icon_sizes: dict[str, float] = {}
        self.reticle_missing = False
        self.unstable_until = -1
        self.omit_blind_selected = False
        self.lock_drop_frame = -1
        self.animation_until = -1
        self.pending: list[tuple[int, dict[str, Any]]] = []
        self.active_vector = np.zeros(2)
        self.active_until = -1
        self.hold_started = -1
        self.tail_vector = np.zeros(2)
        self.tail_until = -1
        self.tail_started = -1
        self.last_sample_offset = np.zeros(2)
        self.last_sample_level = self.zoom_level
        self.last_sample_card: str | None = None
        self.last_sample_id: int | None = None
        self.latest_hover: MapHoverResult | None = None
        self.latest_icons: MapIconsResult | None = None
        self.outputs: dict[int, tuple[StampedFrame, GameState]] = {}
        self.actions: list[tuple[int, Action]] = []
        self.pan_outputs: list[MapPanResult] = []
        self.gap_frames: set[int] = set()
        self.bad_pan_frames: set[int] = set()
        self.hide_at: int | None = None
        self.close_at: int | None = None
        rng = np.random.default_rng(seed)
        base = rng.integers(0, 256, (500, 960), dtype=np.uint8)
        self.texture = cv2.GaussianBlur(base, (3, 3), 0)
        card = cv2.GaussianBlur(rng.integers(0, 256, (420, 300), dtype=np.uint8), (3, 3), 0)
        self.card_patch = cv2.cvtColor(card, cv2.COLOR_GRAY2BGR)
        self.frames: dict[int, np.ndarray] = {}
        for level in range(self.max_level + 1):
            scale = self.level_scales[level] / self.level_scales[1]
            matrix = cv2.getRotationMatrix2D((398, 360), 0, scale)
            gray = cv2.warpAffine(self.texture, matrix, (960, 500))
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            frame[180:680, 520:1480] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            self.frames[level] = frame
        self.commands = build_command_registry(load_buttons_config(ROOT / "configs" / "buttons.yaml"))
        self.survival = SurvivalReflex(self.commands, None, 0, 1)
        # The heavy detectors run at processing time through real gated CadencedDetectors;
        # map_pan odometry is never gated. None follows the config key.
        enabled = self.config.phase_gate if phase_gate is None else phase_gate
        self.phase_gate = PhaseGate() if enabled else None
        self.heavy_calls: list[tuple[int, str, str]] = []
        self.phases: dict[int, str] = {}
        self._processing: tuple[StampedFrame, GameState] | None = None
        self._gated = {
            name: CadencedDetector(lambda _image, name=name: self._heavy(name), cadence, self.phase_gate)
            for name, cadence in (("map_hover", 3), ("map_icons", 3), ("screen_mode", 2))
        }
        self.skill = MapPanSkill(
            self.commands, self.config, self.survival, self.lag, kind,
            expected_title="target" if expected_title else None, reject_positions=reject_positions,
            phase_gate=self.phase_gate,
        )

    def positions(self) -> dict[str, np.ndarray]:
        scale = self.level_scales[self.zoom_level] / self.level_scales[1]
        center = np.array(self.config.reticle_center)
        return {icon.name: center + np.array([icon.x, icon.y]) * scale + self.map_offset for icon in self.icons}

    def _speed(self) -> float:
        base = 430 if self.zoom_level == 1 else self.near_speed
        held = (self.now - self.hold_started) / self.fps
        if held <= 0.2:
            return base
        return base / 430 * min(1250, 450 + (1250 - 450) * (held - 0.2) / 1.5)

    def _apply(self, payload: dict[str, Any]) -> None:
        if "aim_duration" in payload:
            incoming = self.commands.get(self.config.zoom_in_command)()
            direction = 1 if payload == incoming else -1
            old = self.zoom_level
            self.zoom_taps += 1
            if self.zoom_taps in self.dropped_zoom_taps:
                return
            steps = 2 if self.zoom_taps in self.double_zoom_taps else 1
            if not self.zoom_broken and direction != self.broken_zoom_direction:
                self.zoom_level = min(self.max_level, max(0, self.zoom_level + direction * steps))
            if self.zoom_level != old:
                ratio = self.level_scales[self.zoom_level] / self.level_scales[old]
                self.map_offset *= ratio
                self.animation_until = self.now + 12
                if direction > 0:
                    self.lock = None
                    self.lock_drop_frame = self.animation_until + 1
                else:
                    self.lock_drop_frame = -1
            return
        vector = np.array([payload["move_x"], payload["move_y"]], dtype=np.float64) / 100
        if np.linalg.norm(vector) == 0:
            if np.linalg.norm(self.active_vector):
                self.tail_vector = self.active_vector * self._speed()
                self.tail_started = self.now
                self.tail_until = self.now + math.ceil(self.release_tail_s * self.fps)
            self.active_vector = vector
            self.active_until = self.now
        else:
            if np.linalg.norm(self.active_vector) == 0 or not np.allclose(vector, self.active_vector):
                self.hold_started = self.now
            self.active_vector = vector
            self.active_until = self.now + math.ceil(payload["move_duration"] * self.fps / 1000)
            self.tail_until = -1
            self.lock = None

    def _motion(self) -> None:
        moving = self.now < self.active_until and np.linalg.norm(self.active_vector) > 0
        if moving:
            # Left-stick input pans map oppositely, with measured 6% cross-axis leak.
            vector = self.active_vector * self._speed()
            motion = -np.array([vector[0] + 0.06 * vector[1], vector[1] + 0.06 * vector[0]]) / self.fps
            self.map_offset = np.clip(self.map_offset + motion, -self.map_edge, self.map_edge)
            self.lock_drop_frame = -1
        elif self.now < self.tail_until:
            fraction = (self.tail_until - self.now) / max(1, self.tail_until - self.tail_started)
            vector = self.tail_vector * fraction
            self.map_offset = np.clip(self.map_offset - vector / self.fps, -self.map_edge, self.map_edge)
        else:
            self.active_vector = np.zeros(2)
        if self.now <= self.animation_until or self.now <= self.lock_drop_frame:
            return
        positions = self.positions()
        if self.far_decoy_priority and self.zoom_level == 1:
            decoy = next((icon for icon in self.icons if icon.name in self.decoys
                          and np.linalg.norm(positions[icon.name] - self.config.reticle_center) <= self.grab_radius),
                         None)
            if decoy is not None and self.lock != decoy.name:
                self.lock = decoy.name
                self.map_offset += np.array(self.config.reticle_center) - positions[decoy.name]
                positions = self.positions()
        if self.lock is not None and np.linalg.norm(positions[self.lock] - self.config.reticle_center) > self.grab_radius:
            self.lock = None
        if self.lock is None:
            nearest = min(self.icons, key=lambda icon: np.linalg.norm(positions[icon.name] - self.config.reticle_center))
            if np.linalg.norm(positions[nearest.name] - self.config.reticle_center) <= self.grab_radius:
                self.lock = nearest.name
                self.map_offset += np.array(self.config.reticle_center) - positions[nearest.name]

    def _outputs(self) -> tuple[StampedFrame, GameState]:
        pan = None
        if self.now % 3 == 0:
            card = self.lock if self.now > self.animation_until else None
            positions = self.positions()
            candidates = []
            for icon in self.icons:
                position = positions[icon.name]
                self.icon_sizes[icon.name] = 28 * (1.35 if icon.name == self.lock else 1)
                if icon.name in self.decoys:
                    continue
                blind = icon.kind == "whisper_fight" and np.linalg.norm(
                    position - self.config.reticle_center,
                ) < self.config.neighbours_radius_px and (icon.name != self.lock or self.omit_blind_selected)
                if blind:
                    continue
                # Extended model view lets the 1500 px cases exercise the control law.
                occluded = self.hidden or (self.hide_at is not None and self.now >= self.hide_at)
                candidates.append(Candidate(
                    icon.kind, "selected" if icon.name == self.lock else "plain",
                    round(float(position[0])), round(float(position[1])), 1.0, occluded,
                ))
            self.latest_icons = MapIconsResult(tuple(candidates), self.now)
            locked_icon = next((icon for icon in self.icons if icon.name == card), None)
            card_kind = None if locked_icon is None else (
                "other" if locked_icon.name in self.decoys
                else "whisper" if locked_icon.kind == "whisper_fight" else "waypoint"
            )
            title, objective, expiry = self.card_text.get(card, (card, None, None)) if card is not None else (None, None, None)
            self.latest_hover = MapHoverResult(
                self.open and not self.reticle_missing, 1.0 if self.open else 0.0, card_kind,
                (1100, 100, 400, 500) if card is not None and not self.card_rect_unknown else None,
                1.0 if card_kind == "whisper" else 0.0, 1.0 if card_kind == "waypoint" else 0.0,
                1.0, 1200 if card is not None else None, False, title, objective, expiry, self.now,
            )
            delta = self.map_offset - self.last_sample_offset
            span = 0 if self.last_sample_id is None else self.now - self.last_sample_id
            valid = (span == 3 and self.open and self.zoom_level == self.last_sample_level
                     and self.now > self.animation_until and self.last_sample_card == card
                     and np.linalg.norm(delta) <= 145 and self.now not in self.bad_pan_frames)
            pan = MapPanResult(float(delta[0]), float(delta[1]), 1.0 if valid else 0.0, self.now, bool(valid), span)
            self.last_sample_offset = self.map_offset.copy()
            self.last_sample_level = self.zoom_level
            self.last_sample_card = card
            self.last_sample_id = self.now
            self.pan_outputs.append(pan)
            if self.now in self.gap_frames:
                pan = None
        state = GameState(
            self.now, self.now / self.fps, False, self.now, screen_mode="MAP" if self.open else "IN_WORLD",
            map_pan=pan, map_pan_frame_id=pan.frame_id if pan is not None else None,
            map_hover=self.latest_hover, map_hover_frame_id=self.latest_hover.frame_id if self.latest_hover else None,
            map_icons=self.latest_icons, map_icons_frame_id=self.latest_icons.frame_id if self.latest_icons else None,
        )
        image = self.frames[self.zoom_level]
        if self.card_artifact and self.latest_hover is not None and self.latest_hover.title is not None:
            image = image.copy()
            # Shadow/frame overhangs the reported card rect by 20 px left and below.
            image[200:620, 1080:1380] = self.card_patch
        if self.now <= self.unstable_until and self.now % 2:
            image = image.copy()
            crop = image[180:680, 520:1480]
            image[180:680, 520:1480] = cv2.warpAffine(
                crop, cv2.getRotationMatrix2D((398, 360), 0, 1.1), (960, 500),
            )
        return StampedFrame(self.now, self.now / self.fps, image), state

    def _heavy(self, name: str) -> Any:
        assert self._processing is not None
        frame, state = self._processing
        self.heavy_calls.append((frame.frame_id, name, self.skill.phase))
        return {"map_hover": state.map_hover, "map_icons": state.map_icons, "screen_mode": state.screen_mode}[name]

    def _gate(self, frame: StampedFrame, state: GameState) -> GameState:
        self._processing = (frame, state)
        hover = self._gated["map_hover"].update(frame)
        icons = self._gated["map_icons"].update(frame)
        screen = self._gated["screen_mode"].update(frame)
        self._processing = None
        return replace(
            state, map_hover=hover, map_hover_frame_id=hover.frame_id if hover is not None else None,
            map_icons=icons, map_icons_frame_id=icons.frame_id if icons is not None else None,
            # The runner's pre-start map check precedes the skill, so screen_mode has a read already.
            screen_mode=screen if screen is not None else state.screen_mode,
            screen_mode_frame_id=self._gated["screen_mode"].last_inference_frame_id,
        )

    def tick(self) -> None:
        self.now += 1
        previous_lock = self.lock
        if self.close_at is not None and self.now >= self.close_at:
            self.open = False
        for due, payload in list(self.pending):
            if due <= self.now:
                self._apply(payload)
                self.pending.remove((due, payload))
        self._motion()
        if self.lock != previous_lock:
            self.lock_history.append((self.now, self.lock))
        self.outputs[self.now] = self._outputs()
        source = self.now - self.delay
        if source < 1:
            return
        frame, state = self.outputs.pop(source)
        if self.phase_gate is not None:
            state = self._gate(frame, state)
        self.phases[frame.frame_id] = self.skill.phase
        action = self.skill.step(frame, state, {"capture": SimpleNamespace(fps=self.fps)})
        if action is not None:
            self.actions.append((self.now, action))
            self.pending.append((self.now + self.lag, dict(action.payload)))

    def run(self, max_frames: int = 6000) -> str | None:
        for _ in range(max_frames):
            self.tick()
            if self.skill.outcome is not None:
                return self.skill.outcome
        return self.skill.outcome
