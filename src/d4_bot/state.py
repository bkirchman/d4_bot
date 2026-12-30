from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from d4_bot.detectors.minimap_pin import MinimapPinResult
from d4_bot.detectors.minimap_crow import MinimapCrowResult
from d4_bot.detectors.minimap_enemy_dots import DotBlob, MinimapEnemyDotsResult
from d4_bot.detectors.segment_bar import SegmentBarResult
from d4_bot.detectors.bar_fill import BarFillResult
from d4_bot.detectors.reward_dialog import RewardDialogResult
from d4_bot.detectors.teleport_dialog import TeleportDialogResult
from d4_bot.detectors.interact_label import InteractLabelResult
from d4_bot.detectors.interact_prompt import InteractPromptResult
from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.map_icons import MapIconsDetector, MapIconsResult
from d4_bot.detectors.map_pan import MapPanResult
from d4_bot.detectors.map_legend import MapLegendResult
from d4_bot.enemy import EnemyConfig
from d4_bot.health import HealthConfig
from d4_bot.objective_tracker import ObjectiveTrackerResult
from d4_bot.helltide_panel import HelltidePanelResult
from framework.contrib.detection import BorderedBarResult, DebouncedFlag, FillLevelResult, ScreenModeResult
from framework.contrib.ml import Detection
from framework.interfaces import StampedFrame


@dataclass(frozen=True, slots=True)
class GameState:
    """enemy_present lags the real bar by detector cadence x enter/exit evaluations plus capture round trip.

    Consumers must treat it as stale by staleness(enemy_present_frame_id).
    """

    frame_id: int
    timestamp: float
    character_moving: bool
    character_moving_frame_id: int
    character_moving_raw: bool = False
    nav_arrows: list[Detection] = field(default_factory=list)
    nav_arrows_frame_id: int | None = None
    pin_visible: bool = False
    pin_position: tuple[int, int] | None = None
    enemy_present: bool = False
    screen_mode: str = "UNKNOWN"
    health_fill_fraction: float | None = None
    health_liquid_found: bool = False
    health_fill_frame_id: int | None = None
    screen_mode_frame_id: int | None = None
    mounted: bool = False
    health_status: str = "UNKNOWN"
    health_low: bool = False
    target_bar_present: bool | None = None
    target_bar_frame_id: int | None = None
    enemy_present_frame_id: int | None = None
    enemy_nearby: bool = False
    enemy_nearby_frame_id: int | None = None
    minimap_enemy_dots: MinimapEnemyDotsResult | None = None
    grim_favors: int | None = None
    grim_favors_frame_id: int | None = None
    skill_bar_colored: bool | None = None
    in_town: bool = False
    in_town_frame_id: int | None = None
    whisper_silenced: bool | None = None
    whisper_silenced_frame_id: int | None = None
    target_bar_fill_px: int | None = None
    target_bar_fill_frame_id: int | None = None
    reward_dialog: RewardDialogResult | None = None
    reward_dialog_frame_id: int | None = None
    teleport_dialog: TeleportDialogResult | None = None
    teleport_dialog_frame_id: int | None = None
    map_hover: MapHoverResult | None = None
    map_hover_frame_id: int | None = None
    map_icons: MapIconsResult | None = None
    map_icons_frame_id: int | None = None
    map_pan: MapPanResult | None = None
    map_pan_frame_id: int | None = None
    map_legend: MapLegendResult | None = None
    interact_label: InteractLabelResult | None = None
    interact_label_frame_id: int | None = None
    interact_prompt: InteractPromptResult | None = None
    minimap_crow: MinimapCrowResult | None = None
    objective_tracker: ObjectiveTrackerResult | None = None
    objective_tracker_frame_id: int | None = None
    helltide_panel: HelltidePanelResult | None = None
    helltide_panel_frame_id: int | None = None

    @property
    def enemy_engaged(self) -> bool:
        return self.enemy_present or self.enemy_nearby

    @property
    def enemy_engaged_frame_id(self) -> int | None:
        ids = (self.enemy_present_frame_id, self.enemy_nearby_frame_id)
        return max((frame_id for frame_id in ids if frame_id is not None), default=None)

    def staleness(self, field_frame_id: int) -> int:
        return self.frame_id - field_frame_id


@dataclass(frozen=True, slots=True)
class StateDiff:
    movement_started: bool = False
    movement_stopped: bool = False
    nav_guide_appeared: bool = False
    nav_guide_lost: bool = False
    enemy_appeared: bool = False
    screen_mode_changed: bool = False
    death_entered: bool = False


def diff(prev: GameState | None, curr: GameState) -> StateDiff:
    if prev is None:
        return StateDiff()

    prev_has_nav = bool(prev.nav_arrows)
    curr_has_nav = bool(curr.nav_arrows)

    return StateDiff(
        movement_started=(not prev.character_moving and curr.character_moving),
        movement_stopped=(prev.character_moving and not curr.character_moving),
        nav_guide_appeared=(not prev_has_nav and curr_has_nav),
        nav_guide_lost=(prev_has_nav and not curr_has_nav),
        enemy_appeared=(not prev.enemy_present and curr.enemy_present),
        screen_mode_changed=(prev.screen_mode != curr.screen_mode),
        death_entered=(curr.screen_mode == "DEATH" and prev.screen_mode != "DEATH"),
    )


class GameStateUpdater:
    def __init__(
        self, detectors: dict[str, object], health_config: HealthConfig, enemy_config: EnemyConfig | None = None,
    ) -> None:
        self._detectors = dict(detectors)
        self._health_config = health_config
        self._health_status = "UNKNOWN"
        self._last_in_world_frame_id: int | None = None
        self._enemy_flag = (
            DebouncedFlag(enemy_config.enter_evaluations, enemy_config.exit_evaluations)
            if enemy_config is not None else None
        )
        self._enemy_present_frame_id: int | None = None
        self._nearby_flag: DebouncedFlag | None = None
        if enemy_config is not None and "minimap_enemy_dots" in self._detectors:
            if enemy_config.nearby_enter_evaluations is None or enemy_config.nearby_exit_evaluations is None:
                raise ValueError("minimap_enemy_dots requires nearby enemy debounce configuration")
            self._nearby_flag = DebouncedFlag(
                enemy_config.nearby_enter_evaluations, enemy_config.nearby_exit_evaluations,
            )
        self._enemy_nearby_frame_id: int | None = None
        self._minimap_enemy_dots: MinimapEnemyDotsResult | None = None
        # Optional: per frame, which dots to leave out (see FakeEnemies.dot_filter).
        self.dot_filter: Callable[[StampedFrame], Callable[[DotBlob], bool] | None] | None = None

    def update(self, frame: StampedFrame) -> GameState:
        detector_results: dict[str, Any] = {}

        for name, detector in self._detectors.items():
            update_method = getattr(detector, "update", None)
            if callable(update_method):
                detector_results[name] = update_method(frame)
                continue

            if callable(detector):
                detector_results[name] = detector(frame)
                continue

            raise TypeError(f"Detector '{name}' is not callable and has no update(frame) method")

        character_moving = bool(detector_results.get("minimap_motion", False))
        minimap_motion_detector = self._detectors.get("minimap_motion")
        raw_motion_value = getattr(minimap_motion_detector, "raw_motion", False)
        character_moving_raw = bool(raw_motion_value)

        nav_arrows_raw = detector_results.get("nav_arrow", [])
        if nav_arrows_raw is None:
            nav_arrows: list[Detection] = []
        else:
            nav_arrows = list(nav_arrows_raw)

        nav_arrows_frame_id: int | None = None
        nav_detector = self._detectors.get("nav_arrow")
        if nav_detector is not None:
            nav_arrows_frame_id = getattr(nav_detector, "last_inference_frame_id", None)
        if nav_arrows_frame_id is None and nav_arrows:
            nav_arrows_frame_id = nav_arrows[0].frame_id

        pin_result = detector_results.get("minimap_pin")
        if isinstance(pin_result, MinimapPinResult):
            pin_visible = pin_result.pin_visible
            pin_position = pin_result.pin_position
        else:
            pin_visible = False
            pin_position = None

        health_result = detector_results.get("health_globe")
        health_fill_fraction: float | None = None
        health_liquid_found = False
        health_fill_frame_id: int | None = None
        if isinstance(health_result, FillLevelResult):
            health_fill_fraction = health_result.fill_fraction
            health_liquid_found = health_result.liquid_found
            health_detector = self._detectors["health_globe"]
            health_fill_frame_id = getattr(health_detector, "last_inference_frame_id", frame.frame_id)

        target_bar_result = detector_results.get("target_bar_presence")
        target_bar_present: bool | None = None
        target_bar_frame_id: int | None = None
        if isinstance(target_bar_result, BorderedBarResult):
            target_bar_present = target_bar_result.present
            target_bar_detector = self._detectors["target_bar_presence"]
            target_bar_frame_id = getattr(target_bar_detector, "last_inference_frame_id", frame.frame_id)

        fill_result = detector_results.get("target_bar_fill")
        target_bar_fill_px: int | None = None
        target_bar_fill_frame_id: int | None = None
        if isinstance(fill_result, BarFillResult):
            target_bar_fill_px = fill_result.fill_px if fill_result.present else None
            target_bar_fill_frame_id = getattr(self._detectors["target_bar_fill"], "last_inference_frame_id", None)

        enemy_present = False
        enemy_present_frame_id = None
        if self._enemy_flag is not None:
            enemy_present = self._enemy_flag.update(target_bar_present, target_bar_frame_id)
            if target_bar_present is not None and target_bar_frame_id is not None:
                self._enemy_present_frame_id = target_bar_frame_id
            enemy_present_frame_id = self._enemy_present_frame_id

        nearby_result = detector_results.get("minimap_enemy_dots")
        if nearby_result is not None and not isinstance(nearby_result, MinimapEnemyDotsResult):
            raise TypeError("Detector 'minimap_enemy_dots' must return MinimapEnemyDotsResult or None")
        if nearby_result is not None and self.dot_filter is not None:
            drop = self.dot_filter(frame)
            if drop is not None:
                nearby_result = self._detectors["minimap_enemy_dots"].without(nearby_result, drop)
        if nearby_result is not None:
            self._minimap_enemy_dots = nearby_result
        enemy_nearby = False
        if self._nearby_flag is not None:
            nearby_frame_id = getattr(self._detectors["minimap_enemy_dots"], "last_inference_frame_id", None)
            enemy_nearby = self._nearby_flag.update(
                nearby_result.present if nearby_result is not None else None, nearby_frame_id,
            )
            if nearby_result is not None and nearby_frame_id is not None:
                self._enemy_nearby_frame_id = nearby_frame_id

        screen_result = detector_results.get("screen_mode")
        screen_mode = "UNKNOWN"
        screen_mode_frame_id: int | None = None
        mounted = False
        if screen_result is not None and not isinstance(screen_result, ScreenModeResult):
            raise TypeError("Detector 'screen_mode' must return ScreenModeResult or None")
        if isinstance(screen_result, ScreenModeResult):
            screen_detector = self._detectors["screen_mode"]
            screen_mode = screen_result.mode
            screen_mode_frame_id = getattr(screen_detector, "last_inference_frame_id")
            if screen_mode == "IN_WORLD":
                self._last_in_world_frame_id = screen_mode_frame_id
            mounted = screen_mode == "IN_WORLD" and any(
                name in screen_result.matched for name in getattr(screen_detector, "mounted_evidence")
            )

        favors_result = detector_results.get("grim_favors")
        if favors_result is not None and not isinstance(favors_result, SegmentBarResult):
            raise TypeError("Detector 'grim_favors' must return SegmentBarResult or None")
        grim_favors = None
        grim_favors_frame_id = None
        if screen_mode == "MAP" and favors_result is not None and favors_result.contiguous:
            grim_favors = favors_result.filled
            grim_favors_frame_id = favors_result.frame_id

        skill_bar_colored = detector_results.get("skill_bar_color")
        if skill_bar_colored is not None and not isinstance(skill_bar_colored, bool):
            raise TypeError("Detector 'skill_bar_color' must return bool or None")
        in_town = screen_mode == "IN_WORLD" and not mounted and skill_bar_colored is False
        in_town_frame_id = (
            getattr(self._detectors["skill_bar_color"], "last_inference_frame_id", frame.frame_id)
            if skill_bar_colored is not None else None
        )

        whisper_silenced = detector_results.get("whisper_silenced")
        if whisper_silenced is not None and not isinstance(whisper_silenced, bool):
            raise TypeError("Detector 'whisper_silenced' must return bool or None")
        whisper_silenced_frame_id = (
            getattr(self._detectors["whisper_silenced"], "last_inference_frame_id", None)
            if whisper_silenced is not None else None
        )

        objective_tracker = detector_results.get("objective_tracker")
        if objective_tracker is not None and not isinstance(objective_tracker, ObjectiveTrackerResult):
            raise TypeError("Reader 'objective_tracker' must return ObjectiveTrackerResult or None")
        objective_tracker_frame_id = getattr(self._detectors.get("objective_tracker"), "last_inference_frame_id", None)
        if screen_mode != "IN_WORLD":
            objective_tracker = None

        helltide_panel = detector_results.get("helltide_panel")
        if helltide_panel is not None and not isinstance(helltide_panel, HelltidePanelResult):
            raise TypeError("Reader 'helltide_panel' must return HelltidePanelResult or None")
        helltide_panel_frame_id = getattr(self._detectors.get("helltide_panel"), "last_inference_frame_id", None)
        if screen_mode != "IN_WORLD":
            helltide_panel = None

        reward_dialog = detector_results.get("reward_dialog")
        if reward_dialog is not None and not isinstance(reward_dialog, RewardDialogResult):
            raise TypeError("Detector 'reward_dialog' must return RewardDialogResult or None")
        reward_dialog_frame_id = reward_dialog.frame_id if reward_dialog is not None else None

        teleport_dialog = detector_results.get("teleport_dialog")
        if teleport_dialog is not None and not isinstance(teleport_dialog, TeleportDialogResult):
            raise TypeError("Detector 'teleport_dialog' must return TeleportDialogResult or None")
        teleport_dialog_frame_id = teleport_dialog.frame_id if teleport_dialog is not None else None

        map_hover = detector_results.get("map_hover")
        if map_hover is not None and not isinstance(map_hover, MapHoverResult):
            raise TypeError("Detector 'map_hover' must return MapHoverResult or None")
        if screen_mode != "MAP":
            map_hover = None
        map_hover_frame_id = map_hover.frame_id if map_hover is not None else None

        map_icons = detector_results.get("map_icons")
        if map_icons is not None and not isinstance(map_icons, MapIconsResult):
            raise TypeError("Detector 'map_icons' must return MapIconsResult or None")
        if screen_mode != "MAP":
            map_icons = None
        if map_icons is not None and "map_hover" in self._detectors:
            if map_hover is None or map_icons.frame_id != map_hover.frame_id:
                map_icons = None
            else:
                detector = self._detectors["map_icons"]
                if not isinstance(detector, MapIconsDetector):
                    raise TypeError("Detector 'map_icons' must be a MapIconsDetector for card occlusion")
                map_icons = detector.with_card(map_icons, map_hover.card_rect)
        map_icons_frame_id = map_icons.frame_id if map_icons is not None else None

        map_pan = detector_results.get("map_pan")
        if map_pan is not None and not isinstance(map_pan, MapPanResult):
            raise TypeError("Detector 'map_pan' must return MapPanResult or None")
        map_pan_frame_id = map_pan.frame_id if map_pan is not None else None

        map_legend = detector_results.get("map_legend")
        if map_legend is not None and not isinstance(map_legend, MapLegendResult):
            raise TypeError("Detector 'map_legend' must return MapLegendResult or None")
        if screen_mode != "MAP":
            map_legend = None

        interact_label = detector_results.get("interact_label")
        minimap_crow = detector_results.get("minimap_crow")
        if minimap_crow is not None and not isinstance(minimap_crow, MinimapCrowResult):
            raise TypeError("Detector 'minimap_crow' must return MinimapCrowResult or None")
        if screen_mode != "IN_WORLD":
            minimap_crow = None
        if interact_label is not None and not isinstance(interact_label, InteractLabelResult):
            raise TypeError("Detector 'interact_label' must return InteractLabelResult or None")
        interact_label_frame_id = interact_label.frame_id if interact_label is not None else None
        interact_prompt = detector_results.get("interact_prompt")
        if interact_prompt is not None and not isinstance(interact_prompt, InteractPromptResult):
            raise TypeError("Detector 'interact_prompt' must return InteractPromptResult or None")
        if screen_mode != "IN_WORLD":
            interact_prompt = None

        if (
            health_fill_frame_id is None
            or screen_mode_frame_id is None
            or frame.frame_id - health_fill_frame_id > self._health_config.max_age_frames
            or frame.frame_id - screen_mode_frame_id > self._health_config.max_age_frames
        ):
            health_status = "UNKNOWN"
        elif screen_mode != "IN_WORLD" and not (
            screen_mode == "UNKNOWN"
            and self._last_in_world_frame_id is not None
            and frame.frame_id - self._last_in_world_frame_id <= self._health_config.screen_unknown_hold_frames
        ):
            health_status = "OCCLUDED"
        elif not health_liquid_found:
            health_status = "LOW" if self._health_status == "LOW" else "OCCLUDED"
        else:
            if health_fill_fraction is None:
                raise ValueError("health detector reported liquid without a fill fraction")
            if health_fill_fraction < self._health_config.low_threshold:
                health_status = "LOW"
            elif health_fill_fraction >= self._health_config.release_threshold:
                health_status = "OK"
            else:
                health_status = self._health_status if self._health_status in ("LOW", "OK") else "OK"
        self._health_status = health_status

        return GameState(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            character_moving=character_moving,
            character_moving_frame_id=frame.frame_id,
            character_moving_raw=character_moving_raw,
            nav_arrows=nav_arrows,
            nav_arrows_frame_id=nav_arrows_frame_id,
            pin_visible=pin_visible,
            pin_position=pin_position,
            health_fill_fraction=health_fill_fraction,
            health_liquid_found=health_liquid_found,
            health_fill_frame_id=health_fill_frame_id,
            screen_mode=screen_mode,
            screen_mode_frame_id=screen_mode_frame_id,
            mounted=mounted,
            health_status=health_status,
            health_low=health_status == "LOW",
            target_bar_present=target_bar_present,
            target_bar_frame_id=target_bar_frame_id,
            target_bar_fill_px=target_bar_fill_px,
            target_bar_fill_frame_id=target_bar_fill_frame_id,
            enemy_present=enemy_present,
            enemy_present_frame_id=enemy_present_frame_id,
            enemy_nearby=enemy_nearby,
            enemy_nearby_frame_id=self._enemy_nearby_frame_id,
            minimap_enemy_dots=self._minimap_enemy_dots,
            grim_favors=grim_favors,
            grim_favors_frame_id=grim_favors_frame_id,
            skill_bar_colored=skill_bar_colored,
            in_town=in_town,
            in_town_frame_id=in_town_frame_id,
            whisper_silenced=whisper_silenced,
            whisper_silenced_frame_id=whisper_silenced_frame_id,
            objective_tracker=objective_tracker,
            objective_tracker_frame_id=objective_tracker_frame_id,
            helltide_panel=helltide_panel,
            helltide_panel_frame_id=helltide_panel_frame_id,
            reward_dialog=reward_dialog,
            reward_dialog_frame_id=reward_dialog_frame_id,
            teleport_dialog=teleport_dialog,
            teleport_dialog_frame_id=teleport_dialog_frame_id,
            map_hover=map_hover,
            map_hover_frame_id=map_hover_frame_id,
            map_icons=map_icons,
            map_icons_frame_id=map_icons_frame_id,
            map_pan=map_pan,
            map_pan_frame_id=map_pan_frame_id,
            map_legend=map_legend,
            interact_label=interact_label,
            interact_label_frame_id=interact_label_frame_id,
            interact_prompt=interact_prompt,
            minimap_crow=minimap_crow,
        )
