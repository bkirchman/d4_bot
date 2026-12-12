from __future__ import annotations

from dataclasses import replace
import json
import math
import sys
from types import SimpleNamespace

from pathlib import Path

import cv2
import numpy as np
import pytest

from framework.interfaces import StampedFrame
from map_sim import MapSimulator, SimIcon
from d4_bot.detectors.map_hover import MapHoverResult
from d4_bot.detectors.map_icons import Candidate, IconKind, MapIconsResult
from d4_bot.detectors.map_pan import MapPanResult, ScaleMeasurement
from d4_bot.state import GameState
import d4_bot.processors.map_pan as pan_module
from d4_bot.processors.map_pan import MapPanState


def test_target_position_returns_copy_or_none():
    sim = MapSimulator()
    assert sim.skill.target_position is None
    sim.skill._position = np.array([700.25, 500.5])
    position = sim.skill.target_position
    sim.skill._position[0] = 900
    assert position == (700.25, 500.5)
    with pytest.raises(AttributeError):
        sim.skill.target_position = (1, 2)


def fine_rig():
    sim = MapSimulator()
    skill = sim.skill
    skill._state = MapPanState.FINE
    skill.level = "NEAR"
    skill.level_taps = sim.config.far_zoom_taps + sim.config.near_zoom_taps
    skill._position = np.array(sim.config.reticle_center, dtype=float) + [15, 0]
    skill._selected_kind = "whisper_fight"
    skill.expected_title = "Cull"
    skill._no_progress = sim.config.max_no_progress
    skill._observe_stability = lambda frame, state: None
    return sim, skill


def fine_step(sim, skill, frame_id, *, kind="whisper", title="Cull Fallen", hover_id=None):
    cx, cy = sim.config.reticle_center
    read = frame_id if hover_id is None else hover_id
    hover = None if kind is None else MapHoverResult(True, 1, kind, (0, 0, 1, 1), 1, 0, 1, 1,
                                                     False, title, None, None, read)
    candidate = Candidate("whisper_fight", "plain", cx + 15, cy, 1.0, False)
    state = GameState(frame_id, frame_id / 60, False, frame_id, screen_mode="MAP",
                      screen_mode_frame_id=frame_id, map_hover=hover,
                      map_icons=MapIconsResult((candidate,), frame_id))
    return skill.step(StampedFrame(frame_id, frame_id / 60, None), state,
                      {"capture": SimpleNamespace(fps=60)})


def test_fine_card_accepts_at_near_level_and_requires_distinct_reads():
    sim, skill = fine_rig()
    fine_step(sim, skill, 1)
    assert skill.outcome is None and skill._confirm_count == 1
    fine_step(sim, skill, 2, hover_id=1)
    assert skill.outcome is None and skill._confirm_count == 1
    fine_step(sim, skill, 3)
    assert skill.outcome == "on_target"
    assert skill.level_taps == sim.config.far_zoom_taps + sim.config.near_zoom_taps
    assert any(e.get("card_accept") is True for e in skill.logs)


def test_fine_mismatching_card_uses_wrong_card_logic():
    sim, skill = fine_rig()
    skill._no_progress = 0
    action = fine_step(sim, skill, 1, kind="other")
    assert action is not None and skill.outcome is None
    assert any(e["event"] == "wrong_card" for e in skill.logs)


def test_fine_without_card_keeps_no_progress():
    sim, skill = fine_rig()
    fine_step(sim, skill, 1, kind=None)
    assert skill.outcome == "no_progress"


def test_fine_card_stops_matching_then_no_progress():
    sim, skill = fine_rig()
    fine_step(sim, skill, 1)
    fine_step(sim, skill, 2, kind=None)
    assert skill.outcome == "no_progress"


def test_return_to_far_rearms_completed_child():
    sim, skill = fine_rig()
    fine_step(sim, skill, 1)
    fine_step(sim, skill, 2)
    skill.return_to_far()
    assert skill.outcome is None and skill.state == MapPanState.ZOOM_BACK
    assert skill.level_taps == 2 and skill._confirm_count == 0


def test_real_near_accept_can_return_to_far():
    sim = MapSimulator((math.sqrt(20000), -math.sqrt(20000)))
    assert sim.run() == "on_target"
    assert sim.skill.level_taps == 2 and not sim.skill.rescued
    sim.skill.return_to_far()
    assert sim.run() == "on_target"
    assert sim.skill.level_taps == sim.config.far_zoom_taps == sim.zoom_level


@pytest.mark.parametrize("distance", [200, 600, 1500])
@pytest.mark.parametrize("direction", [
    (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1),
])
def test_targets_in_all_directions(distance: float, direction: tuple[int, int]) -> None:
    norm = math.hypot(*direction)
    sim = MapSimulator((distance * direction[0] / norm, distance * direction[1] / norm))
    assert sim.run() == "on_target"
    assert sim.zoom_level == sim.skill.level_taps and sim.zoom_level in (1, 2)
    assert sim.lock == "target" and sim.open
    assert sim.now / sim.fps < sim.config.max_seconds
    pushes = [entry for entry in sim.skill.logs if entry["event"] == "push"]
    assert len(pushes) < sim.config.max_pushes
    for axis in ("move_x", "move_y"):
        signs = [np.sign(entry["push"][axis]) for entry in pushes if entry["push"][axis]]
        assert sum(a != b for a, b in zip(signs, signs[1:])) <= 6
    assert all(set(action.payload) <= {"move_x", "move_y", "move_duration", "aim_x", "aim_y", "aim_duration"}
               for _, action in sim.actions)


@pytest.mark.parametrize("prior", [0.5, 2])
def test_speed_learning_wrong_prior(prior: float) -> None:
    sim = MapSimulator((1500, 0), prior_factor=prior)
    # Taps only: ramp-planned pushes do not use (or teach) the tap speed.
    sim.skill.config = replace(sim.config, hold_threshold_px=2000, ramp_min_s=10.0)
    assert sim.run() == "on_target"
    decisions = [e for e in sim.skill.logs if "measured_motion" in e and e["phase"] == "coarse" and not e["snap"]]
    assert len(decisions) >= 4
    assert decisions[3]["speed_estimate"] == pytest.approx(430, rel=0.25)


@pytest.mark.parametrize("delay", [3, 6])
def test_push_decisions_respect_gate(delay: int) -> None:
    sim = MapSimulator((600, 0), delay=delay)
    assert sim.run() == "on_target"
    last_input = None
    for entry in sim.skill.logs:
        if entry["event"] == "push" or entry["event"] == "zoom":
            if last_input is not None:
                assert entry["frame_id"] >= last_input["gate_until"]
        if entry["event"] in ("push", "resend", "release", "zoom"):
            last_input = entry
    assert sim.survival.expected_absence_until is not None


def test_neighbour_grabs_then_nudges_to_target() -> None:
    sim = MapSimulator((350, 0), kind="city", neighbour=SimIcon("neighbour", "waypoint", 340, 0))
    assert sim.run() == "on_target"
    assert sim.lock == "target"
    assert next(lock for _, lock in sim.lock_history if lock is not None) == "neighbour"
    assert any(e["event"] == "rescue_start" for e in sim.skill.logs)


def test_same_kind_neighbour_with_title() -> None:
    sim = MapSimulator((200, 0), kind="city", neighbour=SimIcon("neighbour", "city", 175, 0), expected_title=True)
    # The target identity is fixed at selection; pick the far icon so the near one is the impostor.
    sim.skill.selector = lambda allowed: max(allowed, key=lambda c: c.cx)
    assert sim.run() == "on_target"
    assert sim.lock == "target"


@pytest.mark.parametrize("kind", ["whisper_fight", "waypoint"])
@pytest.mark.parametrize("decoy_kind", ["other", "wrong_known"])
def test_snapped_decoy_card_is_wrong_card_and_skill_continues(kind: IconKind, decoy_kind: str) -> None:
    # The decoy sits where the cursor rests after the first COARSE push, so it grabs the cursor.
    other_kind: IconKind = "waypoint" if kind == "whisper_fight" else "whisper_fight"
    sim = MapSimulator((600, 0), kind=kind)
    sim.icons.append(SimIcon("decoy", kind if decoy_kind == "other" else other_kind, 243, 15))
    if decoy_kind == "other":
        sim.decoys.add("decoy")
    assert sim.run() == "on_target" and sim.lock == "target"
    assert ("decoy" in (lock for _, lock in sim.lock_history))
    wrong = [e for e in sim.skill.logs if e["event"] == "wrong_card"]
    assert wrong and wrong[0]["phase"] == "coarse"
    assert wrong[0]["card_kind"] == ("other" if decoy_kind == "other" else
                                     "waypoint" if kind == "whisper_fight" else "whisper")
    pushes = [e for e in sim.skill.logs if e["event"] == "push" and e["frame_id"] == wrong[0]["frame_id"]]
    assert pushes and sim.skill._wrong_pushes >= 1


def test_nearer_same_kind_decoy_is_left_for_the_tracked_target() -> None:
    # A waypoint decoy nearer the reticle grabs the cursor on the way; its card matches the kind,
    # but it is far from the tracked target position, so the skill leaves it.
    sim = MapSimulator((600, 0), kind="waypoint")
    sim.icons.append(SimIcon("decoy", "waypoint", 243, 15))
    sim.skill.selector = lambda allowed: max(allowed, key=lambda c: c.cx)
    assert sim.run() == "on_target" and sim.lock == "target"
    assert "decoy" in (lock for _, lock in sim.lock_history)
    wrong = [e for e in sim.skill.logs if e["event"] == "wrong_card"]
    assert wrong and all(e["card_kind"] == "waypoint" for e in wrong)
    assert all(e["target_distance"] > sim.config.target_identity_radius_px for e in wrong)
    selected = [e for e in sim.skill.logs if e.get("selected_kind")]
    assert len(selected) == 1


def test_association_never_jumps_beyond_identity_gate() -> None:
    sim = MapSimulator((600, 0), kind="waypoint")
    sim.icons.append(SimIcon("decoy", "waypoint", 243, 15))
    sim.skill.selector = lambda allowed: max(allowed, key=lambda c: c.cx)
    jumps = []
    original = sim.skill._associate

    def associate(candidates, frame_id):
        before = None if sim.skill._position is None else sim.skill._position.copy()
        chosen = original(candidates, frame_id)
        if chosen is not None and before is not None and not sim.skill._push_invalid:
            jumps.append(math.hypot(chosen.cx - before[0], chosen.cy - before[1]))
        return chosen

    sim.skill._associate = associate
    assert sim.run() == "on_target"
    assert jumps and max(jumps) <= sim.config.target_identity_radius_px


def test_ramp_model_inverts_and_plans_long_pushes() -> None:
    sim = MapSimulator((600, 0))
    far = sim.config.far
    for distance in (50.0, 300.0, 1000.0, 3000.0):
        assert pan_module.ramp_distance_px(far, pan_module.ramp_duration_s(far, distance)) == pytest.approx(distance)
    assert pan_module.ramp_speed_px_s(far, 0) == far.hold_v0
    assert pan_module.ramp_speed_px_s(far, far.hold_ramp_s * 2) == far.hold_cap
    config = replace(sim.config, push_undershoot=0.7, hold_threshold_px=5000, max_push_ms=2500)
    skill = sim.skill
    skill.config = config
    skill._fps = 30.0
    skill._position = np.array(config.reticle_center, dtype=np.float64) + [1000.0, 0.0]
    skill._state = MapPanState.COARSE
    skill._gains = np.array([1.0, 1.0])
    frame = StampedFrame(1, 1 / 30, np.zeros((1080, 1920, 3), np.uint8))
    skill._start_push(frame)
    push = skill._push
    assert push["ramp"] and not push["hold"]
    scale = push["magnitude"] / 100
    assert push["duration_ms"] / 1000 == pytest.approx(pan_module.ramp_duration_s(far, 700.0 / scale), abs=0.001)
    assert push["distance_px"] == pytest.approx(700.0, abs=2)
    # Short pushes stay on the learned tap speed.
    skill._position = np.array(config.reticle_center, dtype=np.float64) + [100.0, 0.0]
    skill._start_push(frame)
    push = skill._push
    assert not push["ramp"]
    speed = skill.speed_estimates["FAR"] * push["magnitude"] / 100
    assert push["duration_ms"] == pytest.approx(1000 * 70 / speed, abs=1)


def test_sticky_decoy_ends_wrong_card_never_on_target() -> None:
    # The decoy covers the target and wins every grab, so the cursor can never leave it.
    sim = MapSimulator((600, 0), kind="waypoint")
    sim.icons.insert(0, SimIcon("decoy", "waypoint", 600, 0))
    sim.decoys.add("decoy")
    sim.skill.config = replace(sim.config, wrong_card_max_pushes=1)
    assert sim.run() == "wrong_card"
    assert sim.lock == "decoy" or "decoy" in (lock for _, lock in sim.lock_history)
    assert sim.skill._wrong_pushes == 1


def stacked_decoy(offset: float = -16) -> MapSimulator:
    sim = MapSimulator((350, 0), expected_title=True, phase_gate=True)
    sim.icons.append(SimIcon("decoy", "waypoint", 350 + offset, 0))
    sim.decoys.add("decoy")
    sim.far_decoy_priority = True
    return sim


def test_stacked_decoy_rescued_at_full_zoom() -> None:
    sim = stacked_decoy()
    _, decisions = _watch(sim)
    assert sim.run() == "on_target"
    assert sim.lock == "target" and sim.skill.level == "RESCUE" and sim.skill.level_taps == 4
    starts = [e for e in sim.skill.logs if e["event"] == "rescue_start"]
    assert len(starts) == 1 and starts[0]["level_taps"] == 1 and starts[0]["card_title"] == "decoy"
    zooms = [e for e in sim.skill.logs if e["event"] == "zoom" and e["frame_id"] > starts[0]["frame_id"]]
    assert zooms and all(e["push"] == sim.commands.get(sim.config.zoom_in_command)() for e in zooms)
    assert all(hover_id is not None and hover_id >= fresh for _, hover_id, fresh in decisions)
    assert sim.latest_hover.title == "target"


def test_tighter_near_radius_without_decoy() -> None:
    counts = []
    for radius in (40, 12):
        sim = MapSimulator((600, 0))
        sim.grab_radius = 5
        sim.skill.config = replace(sim.config, near_radius_px=radius,
                                   fine_card_accept_radius_px=max(radius, sim.config.fine_card_accept_radius_px))
        assert sim.run() == "on_target" and not sim.skill.rescued
        assert not any(e["event"] == "rescue_start" for e in sim.skill.logs)
        exit_fine = next(e for e in sim.skill.logs if e["phase"] == "zoom_back" and e["event"] == "decision")
        assert math.hypot(*exit_fine["offset"]) <= radius
        counts.append(sum(e["event"] == "push" and e["phase"] == "fine" for e in sim.skill.logs))
    assert counts == [2, 3]


def test_rescue_attempted_once_when_decoy_remains_stacked() -> None:
    sim = stacked_decoy(0)
    sim.icons.insert(0, sim.icons.pop())
    sim.skill.config = replace(sim.config, wrong_card_max_pushes=2, max_no_progress=10)
    assert sim.run() == "wrong_card"
    assert sum(e["event"] == "rescue_start" for e in sim.skill.logs) == 1
    assert sim.skill.level_taps == 4


def test_rescue_accepts_inner_end_noop() -> None:
    sim = stacked_decoy()
    while sim.skill.state != MapPanState.RESCUE_ZOOM:
        sim.tick()
        assert sim.skill.outcome is None
    sim.max_level = 3
    while sim.skill.level_taps < 3:
        sim.tick()
        assert sim.skill.outcome is None
    dropped_tap = sim.zoom_taps + 1
    sim.dropped_zoom_taps.add(dropped_tap)
    while sim.skill.state != MapPanState.RESCUE_FINE:
        sim.tick()
        assert sim.skill.outcome is None
    assert sim.zoom_taps == dropped_tap
    assert sim.skill.level == "RESCUE" and sim.skill.level_taps == 3
    assert any(e.get("scale_valid") and abs(e.get("scale_ratio", 0) - 1) < sim.config.zoom_noop_tolerance
               for e in sim.skill.logs if e["phase"] == "rescue_zoom")


def test_rescue_zoom_level_cap() -> None:
    sim = stacked_decoy()
    sim.skill.config = replace(sim.config, rescue_zoom_taps=3)
    while sim.skill.state != MapPanState.RESCUE_FINE:
        sim.tick()
        assert sim.skill.outcome is None
    assert sim.skill.level == "RESCUE" and sim.skill.level_taps == 3


def test_blind_zone_card_is_proof() -> None:
    sim = MapSimulator((10, 0))
    assert sim.run() == "on_target" and sim.lock == "target"


def test_occluded_target_lost() -> None:
    sim = MapSimulator((600, 0), hidden=True)
    assert sim.run() == "target_lost"
    assert not any(e["event"] == "push" for e in sim.skill.logs)


def test_target_becomes_occluded() -> None:
    sim = MapSimulator((600, 0))
    sim.hide_at = 180
    assert sim.run() == "target_lost"


def test_edge_no_progress() -> None:
    sim = MapSimulator((600, 0), map_edge=0)
    assert sim.run() == "no_progress"


def test_map_closed_mid_run() -> None:
    sim = MapSimulator((600, 0))
    sim.close_at = 190
    assert sim.run() == "map_lost"


def test_zoom_noop_fails_after_configured_retries() -> None:
    sim = MapSimulator(zoom_broken=True)
    assert sim.run() == "zoom_failed"
    zooms = [e for e in sim.skill.logs if e["event"] == "zoom"]
    assert len(zooms) == 1 + 1 + sim.config.max_zoom_retries
    assert not any(e["event"] == "push" for e in sim.skill.logs)


def test_nonuniform_saturation_and_far_measurements() -> None:
    sim = MapSimulator((600, 0))
    assert sim.run() == "on_target"
    ratios = [e["scale_ratio"] for e in sim.skill.logs if "scale_ratio" in e]
    assert ratios[:6] == pytest.approx([0.3008, 0.4169, 0.5334, 0.6165, 1, 1.622], rel=0.03)
    assert len([e for e in sim.skill.logs if e["event"] == "zoom" and e["phase"] == "zoom_far"]) == 6


def _scale_result(ratio: float, inliers: int, valid: bool) -> ScaleMeasurement:
    return ScaleMeasurement(ratio, inliers, valid, ratio if valid else 1.0, inliers if valid else 0)


def _patch_zoom_scale(monkeypatch, measure) -> None:
    monkeypatch.setattr(pan_module, "measure_scale_stages", lambda *args: _scale_result(*measure(*args)))


def _crop_at_level(sim: MapSimulator, frame, state, level: int):
    return sim.skill._crop(replace(frame, frame=sim.frames[level]), state)


@pytest.mark.parametrize("ratio", [0.3008, 0.4169, 0.5334, 0.6165])
def test_saturation_accepts_each_outward_ratio(monkeypatch, ratio) -> None:
    sim = MapSimulator()
    skill = sim.skill
    frame, state = sim._outputs()
    skill._stable_comparisons = skill.config.zoom_settle_frames
    skill._zoom_pending = _crop_at_level(sim, frame, state, sim.zoom_level - 1)
    _patch_zoom_scale(monkeypatch, lambda *args: (ratio, 50, True))
    skill._zoom(frame, state)
    assert skill._saturation_taps == 1
    assert skill._zoom_retries == 0 and skill.outcome is None and skill._zoom_direction == "out"


def test_saturation_moving_tap_bound(monkeypatch) -> None:
    sim = MapSimulator()
    skill = sim.skill
    skill.config = replace(skill.config, max_zoom_taps=2)
    frame, state = sim._outputs()
    _patch_zoom_scale(monkeypatch, lambda *args: (0.3, 50, True))
    for _ in range(2):
        skill._stable_comparisons = skill.config.zoom_settle_frames
        skill._zoom_pending = _crop_at_level(sim, frame, state, sim.zoom_level - 1)
        skill._zoom(frame, state)
    assert skill.outcome == "zoom_failed" and skill._saturation_taps == 2


@pytest.mark.parametrize(("state", "level", "direction", "ratio", "accepted"), [
    (MapPanState.ZOOM_FAR, 0, "in", 1.622, True),
    (MapPanState.ZOOM_FAR, 0, "in", 1.3, False),
    (MapPanState.ZOOM_NEAR, 1, "in", 1.875, True),
    (MapPanState.ZOOM_NEAR, 1, "in", 1.58, False),
    (MapPanState.ZOOM_BACK, 2, "out", 1 / 1.875, True),
    (MapPanState.ZOOM_BACK, 2, "out", 1 / 1.58, False),
])
def test_level_specific_zoom_confirmation(monkeypatch, state, level, direction, ratio, accepted) -> None:
    sim = MapSimulator()
    skill = sim.skill
    frame, game_state = sim._outputs()
    skill._state, skill.level_taps, skill._zoom_direction = state, level, direction
    skill._saturated = True
    skill._stable_comparisons = skill.config.zoom_settle_frames
    skill._zoom_pending = skill._crop(frame, game_state)
    _patch_zoom_scale(monkeypatch, lambda *args: (ratio, 50, True))
    skill._zoom(frame, game_state)
    assert (skill.outcome is None) is accepted
    assert skill.level_taps == level + ((1 if direction == "in" else -1) if accepted else 0)


def test_two_near_taps_use_successive_levels_and_reverse_them() -> None:
    sim = MapSimulator((200, 0))
    sim.skill.config = replace(sim.config, near_zoom_taps=2)
    assert sim.run() == "on_target"
    near = [e["scale_ratio"] for e in sim.skill.logs if e["phase"] == "zoom_near" and "scale_ratio" in e]
    back = [e["scale_ratio"] for e in sim.skill.logs if e["phase"] == "zoom_back" and "scale_ratio" in e]
    assert near == pytest.approx([1.875, 2.398], rel=0.03)
    assert back == pytest.approx([1 / 2.398, 1 / 1.875], rel=0.03)


def test_stability_mad_uses_mask_and_falls_back_to_scale(monkeypatch) -> None:
    sim = MapSimulator()
    frame, state = sim._outputs()
    skill = sim.skill
    calls = []

    def measure(*args):
        calls.append(True)
        return 1.01, 30, True

    monkeypatch.setattr(pan_module, "measure_scale", measure)
    skill._observe_stability(frame, state)
    small_change = frame.frame.copy()
    small_change[180, 520] = 255 - small_change[180, 520]
    skill._observe_stability(replace(frame, frame_id=1, frame=small_change), state)
    assert skill._stable_comparisons == 1 and not calls
    # Mean absolute difference 2 is between zoom_stability_mad and zoom_unstable_mad: SIFT decides.
    changed = small_change.copy()
    changed[180:680, 520:1480] = np.clip(changed[180:680, 520:1480].astype(np.int16) + 2, 0, 255).astype(np.uint8)
    skill._observe_stability(replace(frame, frame_id=2, frame=changed), state)
    assert skill._stable_comparisons == 2 and len(calls) == 1
    monkeypatch.setattr(pan_module, "measure_scale", lambda *args: (1.1, 30, True))
    skill._observe_stability(replace(frame, frame_id=3, frame=small_change), state)
    assert skill._stable_comparisons == 0


def test_stability_above_unstable_mad_skips_sift(monkeypatch) -> None:
    sim = MapSimulator()
    before = np.arange(400, dtype=np.uint16).reshape(20, 20).astype(np.uint8)
    mask = np.ones_like(before)
    calls = []
    monkeypatch.setattr(pan_module, "measure_scale", lambda *args: (calls.append(True) or (1.0, 50, True)))
    assert not pan_module.zoom_pair_stable(before, 255 - before, mask, sim.config)
    assert not calls
    shifted = (before.astype(np.int16) + 2).clip(0, 255).astype(np.uint8)
    assert pan_module.zoom_pair_stable(before, shifted, mask, sim.config)
    assert len(calls) == 1


def test_stability_rejects_textureless_and_empty_mask(monkeypatch) -> None:
    sim = MapSimulator()
    gray = np.zeros((20, 20), dtype=np.uint8)
    mask = np.ones_like(gray)
    calls = []
    monkeypatch.setattr(pan_module, "measure_scale", lambda *args: (calls.append(True) or (1.0, 0, False)))
    assert not pan_module.zoom_pair_stable(gray, gray, mask, sim.config)
    assert not pan_module.zoom_pair_stable(gray, gray, np.zeros_like(mask), sim.config)
    assert len(calls) == 2


def test_stability_ignores_masked_changes(monkeypatch) -> None:
    sim = MapSimulator()
    before = np.arange(400, dtype=np.uint16).reshape(20, 20).astype(np.uint8)
    after = before.copy()
    after[:, :10] = 255 - after[:, :10]
    mask = np.ones_like(before)
    mask[:, :10] = 0

    def forbidden(*args):
        pytest.fail("masked or identical frames should not require SIFT")

    monkeypatch.setattr(pan_module, "measure_scale", forbidden)
    assert pan_module.zoom_pair_stable(before, before, mask, sim.config)
    assert pan_module.zoom_pair_stable(before, after, mask, sim.config)


def test_near_zoom_expected_lock_drop() -> None:
    sim = MapSimulator((200, 0))
    assert sim.run() == "on_target"
    assert any(e["phase"] == "zoom_near" and e["event"] == "zoom" for e in sim.skill.logs)


def test_pan_integrates_once_and_skip_is_not_zero() -> None:
    sim = MapSimulator((600, 0))
    while sim.skill._push is None:
        sim.tick()
    skill = sim.skill
    start = skill._push["start_id"]
    frame, state = sim.outputs[sim.now]
    result = MapPanResult(-20, 1, 1, start + 3, True, 3)
    state = replace(state, map_pan=result)
    skill._integrate(state)
    motion = skill._push_motion.copy()
    skill._integrate(state)
    assert np.array_equal(motion, skill._push_motion)
    skill._integrate(replace(state, map_pan=None))
    assert np.array_equal(motion, skill._push_motion)
    skill._integrate(replace(state, map_pan=MapPanResult(-30, 1, 1, start + 9, True, 3)))
    assert skill._push_motion == pytest.approx([-50, 2])
    assert skill._push_invalid


def test_missing_pan_outputs_and_invalid_fallback() -> None:
    sim = MapSimulator((600, 0))
    sim.gap_frames = set(range(180, 240, 3))
    sim.bad_pan_frames = set(range(240, 270, 3))
    assert sim.run() == "on_target"
    assert any(e.get("fallback") for e in sim.skill.logs)


def test_simulator_rejects_comparison_above_145() -> None:
    sim = MapSimulator()
    sim.now = 3
    sim._outputs()
    sim.now = 6
    sim.map_offset += [146, 0]
    _, state = sim._outputs()
    assert state.map_pan is not None and not state.map_pan.valid and state.map_pan.span_frames == 3
    sim.now = 9
    sim.map_offset += [100, 0]
    _, state = sim._outputs()
    assert state.map_pan is not None and state.map_pan.valid


def test_deterministic_logs() -> None:
    first, second = MapSimulator((600, 0), seed=42), MapSimulator((600, 0), seed=42)
    assert first.run() == second.run() == "on_target"
    assert json.dumps(first.skill.logs, sort_keys=True) == json.dumps(second.skill.logs, sort_keys=True)


def test_timeout_and_wrong_card_caps() -> None:
    sim = MapSimulator()
    sim.skill.config = replace(sim.config, max_seconds=0.1)
    assert sim.run() == "pan_timeout"
    wrong = MapSimulator((10, 0), expected_title=True)
    wrong.skill.expected_title = "other title"
    wrong.skill.config = replace(wrong.config, wrong_card_max_pushes=1, max_no_progress=10)
    assert wrong.run() == "wrong_card"


def test_rejected_selector_candidates() -> None:
    sim = MapSimulator((600, 0))
    sim.skill.selector = lambda candidates: None
    assert sim.run() == "target_lost"


@pytest.mark.parametrize("kind", ["city", "waypoint", "whisper_fight"])
def test_all_target_kinds(kind: IconKind) -> None:
    sim = MapSimulator((600, 0), kind=kind)
    assert sim.run() == "on_target" and sim.lock == "target"


def test_reticle_missing_counts_fresh_reads() -> None:
    sim = MapSimulator()
    sim.reticle_missing = True
    assert sim.run() == "map_lost"
    assert sim.now - sim.delay == sim.config.map_lost_reads * 3


def test_blind_zone_without_any_icon_detection() -> None:
    sim = MapSimulator((10, 0))
    sim.omit_blind_selected = True
    assert sim.run() == "on_target"
    assert any(e.get("card_proof") for e in sim.skill.logs)


def test_near_zoom_out_noop_retries() -> None:
    sim = MapSimulator((200, 0))
    while sim.skill.state != MapPanState.ZOOM_BACK:
        sim.tick()
        assert sim.skill.outcome is None
    sim.broken_zoom_direction = -1
    assert sim.run() == "zoom_failed"
    taps = [e for e in sim.skill.logs if e["phase"] == "zoom_back" and e["event"] == "zoom"]
    assert len(taps) == 1 + sim.config.max_zoom_retries


def test_zoom_in_from_far_noop_retries() -> None:
    sim = MapSimulator((200, 0))
    while sim.skill.state != MapPanState.ZOOM_NEAR:
        sim.tick()
        assert sim.skill.outcome is None
    sim.broken_zoom_direction = 1
    assert sim.run() == "zoom_failed"
    taps = [e for e in sim.skill.logs if e["phase"] == "zoom_near" and e["event"] == "zoom"]
    assert len(taps) == 1 + sim.config.max_zoom_retries


def test_long_hold_resends_and_comparison_budget() -> None:
    sim = MapSimulator((1500, 0))
    assert sim.run() == "on_target"
    assert any(e["event"] == "resend" for e in sim.skill.logs)
    assert sim.skill._hold_used
    assert all(action.payload["move_duration"] <= sim.config.burst_ms
               for _, action in sim.actions if "move_duration" in action.payload)
    assert max(math.hypot(p.dx, p.dy) for p in sim.pan_outputs if p.valid) <= 80


@pytest.mark.parametrize("delay", [3, 6])
def test_release_tail_settles_within_gate(delay: int) -> None:
    sim = MapSimulator((600, 0), release_tail_s=0.25, delay=delay)
    assert sim.run() == "on_target"


def test_snap_is_not_speed_learning() -> None:
    sim = MapSimulator()
    while sim.skill._push is None:
        sim.tick()
    skill = sim.skill
    start = skill._push["start_id"]
    _, state = sim.outputs[sim.now]
    skill._integrate(replace(state, map_pan=MapPanResult(-140, 0, 1, start + 3, True, 3)))
    assert skill._push_snap
    estimate = skill.speed_estimates["FAR"]
    frame, state = sim.outputs[sim.now]
    skill._end_push(frame, None)
    assert skill.speed_estimates["FAR"] == estimate


def test_incomplete_motion_does_not_update_speed_or_progress() -> None:
    sim = MapSimulator()
    while sim.skill._push is None:
        sim.tick()
    skill = sim.skill
    skill._push_invalid = True
    estimate = skill.speed_estimates["FAR"]
    frame, _ = sim.outputs[sim.now]
    skill._end_push(frame, None)
    assert skill.speed_estimates["FAR"] == estimate and skill._no_progress == 0


def test_cached_hover_cannot_confirm_twice() -> None:
    sim = MapSimulator((10, 0))
    while sim.skill._confirm_count != 1:
        sim.tick()
        assert sim.skill.outcome is None
    frame, state = sim.outputs[sim.now]
    assert state.map_hover is not None and state.map_icons is not None
    cached = replace(state.map_hover, frame_id=sim.skill._last_confirm_id)
    skill = sim.skill
    skill._log(frame, "decision", intervening=True)
    for i in range(1, 4):
        next_frame = replace(frame, frame_id=frame.frame_id + i, timestamp=frame.timestamp + i / sim.fps)
        next_state = replace(state, map_hover=cached, map_icons=replace(state.map_icons, frame_id=next_frame.frame_id))
        skill.step(next_frame, next_state, {})
    assert skill._confirm_count == 1 and skill.outcome is None


def test_reject_list_excludes_candidate() -> None:
    sim = MapSimulator((600, 0), reject_positions=((1518, 540),))
    assert sim.run() == "target_lost"


def test_custom_selector_returns_only_eligible_candidate() -> None:
    sim = MapSimulator((600, 0))
    sim.skill.selector = lambda candidates: replace(candidates[0], kind="city")
    with pytest.raises(ValueError, match="outside the eligible set"):
        sim.run()


def test_card_vanishing_during_near_zoom_is_expected() -> None:
    # The target is within target_identity_radius_px, so the neighbour's card is not a decoy snap.
    sim = MapSimulator((50, 0), kind="city", neighbour=SimIcon("neighbour", "waypoint", 0, 0))
    reads = []
    for _ in range(3000):
        sim.tick()
        if sim.skill.state == MapPanState.ZOOM_NEAR and sim.now % 3 == 0:
            reads.append(sim.latest_hover.title)
        if sim.skill.outcome is not None:
            break
    assert sim.skill.outcome == "on_target"
    assert reads[0] == "neighbour" and None in reads
    assert sim.icon_sizes["target"] == pytest.approx(28 * 1.35)


@pytest.mark.parametrize("radius", [10, 30])
def test_grab_radius_is_test_geometry_not_a_required_calibration(radius: float) -> None:
    sim = MapSimulator((600, 0))
    sim.grab_radius = radius
    assert sim.run() == "on_target"


def test_unstable_pre_zoom_frame_waits_for_full_plateau() -> None:
    sim = MapSimulator((600, 0))
    sim.unstable_until = 40
    assert sim.run() == "on_target"
    first = next(e for e in sim.skill.logs if e["event"] == "zoom")
    assert first["frame_id"] >= 40 + sim.config.zoom_settle_frames


def test_unstable_post_zoom_waits_without_resending_tap() -> None:
    sim = MapSimulator((600, 0))
    while not any(e["event"] == "zoom" for e in sim.skill.logs):
        sim.tick()
    sim.unstable_until = sim.now + 55
    last_unstable = sim.unstable_until
    assert sim.run() == "on_target"
    first_measurement = next(e for e in sim.skill.logs if "scale_ratio" in e)
    assert first_measurement["frame_id"] >= last_unstable + sim.config.zoom_settle_frames
    taps_before_measurement = [e for e in sim.skill.logs
                               if e["event"] == "zoom" and e["frame_id"] < first_measurement["frame_id"]]
    assert len(taps_before_measurement) == 1
    assert any(e.get("not_settled") for e in sim.skill.logs)


def test_unstable_zoom_exhausts_wait_retries() -> None:
    sim = MapSimulator((600, 0))
    sim.unstable_until = 1000
    assert sim.run() == "zoom_failed"
    assert not any("scale_ratio" in e or e["event"] == "zoom" for e in sim.skill.logs)
    retries = [e["settle_retry"] for e in sim.skill.logs if e.get("not_settled")]
    assert retries == list(range(1, sim.config.max_zoom_retries + 2))


def test_stability_gap_cannot_count_unobserved_frames() -> None:
    sim = MapSimulator()
    frame, state = sim._outputs()
    skill = sim.skill
    skill._observe_stability(frame, state)
    for i in range(1, 5):
        skill._observe_stability(replace(frame, frame_id=i), state)
    assert skill._stable_comparisons == 4
    skill._observe_stability(replace(frame, frame_id=10), state)
    assert skill._stable_comparisons == 0


FIRST_NEAR_TAP = 7  # four moving saturation taps, one no-op, one FAR tap.


def _near_entries(sim: MapSimulator) -> tuple[list[dict], list[dict]]:
    near = [e for e in sim.skill.logs if e["phase"] == "zoom_near"]
    return [e for e in near if e["event"] == "zoom"], [e for e in near if "scale_ratio" in e]


def _intercept_near_measurements(monkeypatch, sim: MapSimulator, results: list[tuple[float, int, bool]]) -> None:
    real = pan_module.measure_scale_stages

    def measure(*args):
        if sys._getframe(1).f_code.co_name == "_zoom" and sim.skill.state == MapPanState.ZOOM_NEAR and results:
            return _scale_result(*results.pop(0))
        return real(*args)

    monkeypatch.setattr(pan_module, "measure_scale_stages", measure)


def test_map_pan_03_invalid_near_measurement_never_resends(monkeypatch) -> None:
    # Live map_pan_03: the first NEAR tap really zoomed (hover card made it read invalid),
    # and the following real steps were 2.399 then 3.325. Plan the full three NEAR levels.
    sim = MapSimulator((200, 0))
    sim.skill.config = replace(sim.config, near_zoom_taps=3)
    _intercept_near_measurements(monkeypatch, sim, [(1.0000235199830987, 174, False)])
    assert sim.run() == "on_target"
    taps, measurements = _near_entries(sim)
    assert len(taps) == 3
    assert [e["scale_valid"] for e in measurements] == [False, True, True, True]
    assert [e["scale_ratio"] for e in measurements[1:]] == pytest.approx([1.875, 2.399, 3.325], rel=0.03)
    assert [e["level_index"] for e in measurements] == [1, 1, 2, 3]
    assert all(e["level_steps"] == 1 for e in measurements[1:])
    # No tap between the invalid result and its re-measurement of the same before frame.
    near = [e for e in sim.skill.logs if e["phase"] == "zoom_near"]
    invalid = near.index(measurements[0])
    assert near[invalid + 1].get("remeasure") == 1
    assert near.index(measurements[1]) < near.index(taps[1])
    assert not any(e.get("zoom_overshoot") for e in sim.skill.logs)
    back = [e for e in sim.skill.logs if e["phase"] == "zoom_back" and e["event"] == "zoom"]
    assert len(back) == 3 and sim.zoom_level == 1


def test_live_config_invalid_near_measurement_single_tap(monkeypatch) -> None:
    sim = MapSimulator((200, 0))
    _intercept_near_measurements(monkeypatch, sim, [(1.0000235199830987, 174, False)])
    assert sim.run() == "on_target"
    taps, measurements = _near_entries(sim)
    assert len(taps) == 1
    assert [e["scale_valid"] for e in measurements] == [False, True]
    assert measurements[1]["scale_ratio"] == pytest.approx(1.875, rel=0.03)
    assert sim.zoom_level == 1


def test_indeterminate_near_measurement_fails_without_resend(monkeypatch) -> None:
    sim = MapSimulator((200, 0))
    _intercept_near_measurements(monkeypatch, sim, [(1.0, 174, False)] * 10)
    assert sim.run() == "zoom_failed"
    taps, measurements = _near_entries(sim)
    assert len(taps) == 1
    assert len(measurements) == 1 + sim.config.max_zoom_retries
    assert not any(e["scale_valid"] for e in measurements)


def test_dropped_near_tap_is_resent_after_valid_noop() -> None:
    sim = MapSimulator((200, 0))
    sim.dropped_zoom_taps = {FIRST_NEAR_TAP}
    assert sim.run() == "on_target"
    taps, measurements = _near_entries(sim)
    assert len(taps) == 2
    assert [e["scale_ratio"] for e in measurements] == pytest.approx([1, 1.875], abs=0.04)


@pytest.mark.parametrize(("level", "direction", "ratio", "steps"), [
    (1, "in", 1.875 * 2.398, 2),
    (1, "in", 1.875 * 2.398 * 3.324, 3),
    (2, "in", 2.399, 1),
    (3, "in", 3.325, 1),
    (3, "out", 1 / (1.875 * 2.398), 2),
    (1, "in", 2.399, 0),
    (3, "in", 3.324 * 2, 0),
])
def test_ratio_based_level_inference(level, direction, ratio, steps) -> None:
    skill = MapSimulator().skill
    skill.level_taps, skill._zoom_direction = level, direction
    assert skill._infer_steps(ratio) == steps


def test_two_level_near_tap_counts_as_two() -> None:
    sim = MapSimulator((200, 0))
    sim.skill.config = replace(sim.config, near_zoom_taps=2)
    sim.double_zoom_taps = {FIRST_NEAR_TAP}
    assert sim.run() == "on_target"
    taps, measurements = _near_entries(sim)
    assert len(taps) == 1
    assert measurements[0]["scale_ratio"] == pytest.approx(1.875 * 2.398, rel=0.03)
    assert measurements[0]["level_steps"] == 2
    assert sim.zoom_level == 1


def test_near_overshoot_zooms_back_before_fine() -> None:
    sim = MapSimulator((200, 0))
    sim.double_zoom_taps = {FIRST_NEAR_TAP}
    seen = []
    while sim.skill.outcome is None and sim.now < 6000:
        sim.tick()
        if sim.skill.state == MapPanState.FINE and not seen:
            seen.append((sim.skill.level_taps, sim.zoom_level))
    assert sim.skill.outcome == "on_target"
    assert seen == [(2, 2)]
    taps, measurements = _near_entries(sim)
    assert [e["push"]["aim_y"] for e in taps] == [-100, 100]
    assert [e["level_steps"] for e in measurements] == [2, 1]
    assert measurements[1]["scale_ratio"] == pytest.approx(1 / 2.398, rel=0.03)
    overshoot = [e for e in sim.skill.logs if e.get("zoom_overshoot")]
    assert len(overshoot) == 1 and overshoot[0]["level_index"] == 3 and overshoot[0]["target_level"] == 2


def test_card_rect_and_margin_masked_in_both_images() -> None:
    sim = MapSimulator()
    frame, state = sim._outputs()
    config = sim.config
    hover = replace(state.map_hover, card_rect=(1100, 300, 200, 200), card_kind="waypoint", title="t")
    with_card = pan_module.scale_crop(frame, hover, config)
    without = pan_module.scale_crop(frame, replace(hover, card_rect=None, card_kind=None, title=None), config)
    assert with_card[2] == ((1076, 276, 248, 248),) and without[2] == ()
    for mask in (pan_module.pair_mask(with_card, without, config), pan_module.pair_mask(without, with_card, config)):
        x, y = config.scale_roi[:2]
        assert not mask[276 - y:524 - y, 1076 - x:1324 - x].any()
        assert mask[275 - y, 1200 - x] and mask[400 - y, 1324 - x]
    band = pan_module.scale_crop(frame, replace(hover, card_rect=None), config, band_confirmed=True)
    assert band[2] == (tuple(config.card_mask_band),)
    mask = pan_module.pair_mask(without, band, config)
    bx, by, bw, bh = config.card_mask_band
    x, y, w, h = config.scale_roi
    assert not mask[max(0, by - y):by + bh - y, bx - x:bx + bw - x].any()
    assert mask[h - 1, w - 1]


def test_reported_card_is_masked_and_measurements_stay_valid() -> None:
    sim = MapSimulator((200, 0))
    sim.card_artifact = True
    assert sim.run() == "on_target"
    assert all(e["scale_valid"] for e in sim.skill.logs if "scale_ratio" in e)


def test_card_without_rect_uses_band_and_never_resends() -> None:
    # The band covers the zoom centre, so a card that stays visible without a rect is indeterminate.
    sim = MapSimulator((200, 0))
    sim.card_artifact = sim.card_rect_unknown = True
    assert sim.run() == "zoom_failed"
    back = [e for e in sim.skill.logs if e["phase"] == "zoom_back"]
    assert len([e for e in back if e["event"] == "zoom"]) == 1
    measurements = [e for e in back if "scale_ratio" in e]
    assert len(measurements) == 1 + sim.config.max_zoom_retries
    assert not any(e["scale_valid"] for e in measurements)
    assert [e["remeasure"] for e in back if "remeasure" in e] == list(range(1, sim.config.max_zoom_retries + 1))


def test_map_pan_03_dungeon_card_rect_gives_valid_near_tap_ratio() -> None:
    # Replay of the live 514->553 NEAR tap: the detector's "other" card rect is masked in both images.
    from pathlib import Path

    import cv2
    import yaml

    from d4_bot.detectors import load_rois
    from d4_bot.detectors.map_hover import MapHoverDetector
    from d4_bot.detectors.map_pan import measure_scale
    from framework.interfaces import StampedFrame

    root = Path(__file__).resolve().parents[1]
    folder = root / "frames" / "map_pan_03" / "frames"
    paths = [folder / f"frame_{number:08}.jpg" for number in (514, 553)]
    if not all(path.exists() for path in paths):
        pytest.skip("map_pan_03 frames not available")
    settings = yaml.safe_load((root / "configs" / "detectors" / "map_hover.yaml").read_text(encoding="utf-8"))
    settings["cadence"] = 1
    hover = MapHoverDetector(settings, load_rois(root / "configs" / "rois.yaml"), root)
    config = MapSimulator().config
    crops = []
    for number, path in zip((514, 553), paths):
        frame = StampedFrame(number, number / 60, cv2.imread(str(path)))
        result = hover.update(frame)
        assert result is not None and result.card_kind == "other" and result.card_rect is not None
        crops.append(pan_module.scale_crop(frame, result, config))
    ratio, _, valid = measure_scale(crops[0][0], crops[1][0], pan_module.pair_mask(crops[0], crops[1], config))
    assert valid and ratio == pytest.approx(1.875, rel=0.01)


PAN04_FRAMES = Path(__file__).resolve().parents[1] / "frames" / "map_pan_04" / "frames"


def _pan04(number: int) -> np.ndarray:
    path = PAN04_FRAMES / f"frame_{number:08}.jpg"
    if not path.exists():
        pytest.skip("map_pan_04 frames not available")
    image = cv2.imread(str(path))
    assert image is not None
    return image


# Live map_pan_04 log for the tap sent on frame 222: refinement kept 43 inliers and reported invalid.
LIVE_PAN04 = (0.3008431591090126, 43, False)


@pytest.mark.parametrize("patched", [None, (1.0, 0), (0.3007, 82)])
def test_map_pan_04_first_saturation_tap_counts_as_moving(monkeypatch, patched) -> None:
    sim = MapSimulator()
    skill = sim.skill
    _, state = sim._outputs()
    state = replace(state, map_hover=None)
    before = StampedFrame(222, 222 / 60, _pan04(222))
    after = StampedFrame(266, 266 / 60, _pan04(266))
    if patched is not None:
        # Replay the live indeterminate refinement, with and without a stage-1 estimate.
        monkeypatch.setattr(pan_module, "measure_scale_stages",
                            lambda *args: ScaleMeasurement(*LIVE_PAN04, *patched))
    skill._stable_comparisons = skill.config.zoom_settle_frames
    skill._zoom_pending = skill._crop(before, state)
    assert skill._zoom_pending[2] == ()
    skill._zoom(after, state)
    entry = [e for e in skill.logs if "scale_ratio" in e][-1]
    assert entry["saturation_tap"] == "moved" and entry["scale_mad"] > sim.config.zoom_unstable_mad
    assert skill._saturation_taps == 1 and skill._zoom_retries == 0
    assert skill.outcome is None and skill._zoom_pending is None and not skill._saturated
    if patched != (1.0, 0):
        assert entry["scale_ratio"] == pytest.approx(0.3008, rel=0.01)


@pytest.mark.parametrize(("measurement", "mad", "expected"), [
    ((1.01, 50, True, 1.01, 50), 10.0, ("noop", None)),
    ((1.0, 0, False, 1.0, 0), 0.5, ("noop", None)),
    ((1.0, 0, False, 1.0, 0), 10.0, ("moved", None)),
    ((0.43, 43, False, 0.42, 25), 2.0, ("moved", 0.42)),
    ((0.6, 50, True, 0.6, 50), 2.0, ("moved", 0.6)),
    ((0.43, 43, False, 0.42, 10), 2.0, ("indeterminate", None)),
    ((0.95, 50, True, 0.95, 50), 2.0, ("indeterminate", None)),
    ((1.0, 0, False, 1.0, 0), None, ("indeterminate", None)),
    ((1.05, 30, False, 1.05, 30), 2.0, ("indeterminate", None)),
])
def test_saturation_movement_classification(measurement, mad, expected) -> None:
    sim = MapSimulator()
    scale = ScaleMeasurement(*measurement)
    valid = scale.valid and math.isfinite(scale.ratio) and scale.ratio > 0
    assert sim.skill._saturation_movement(scale, valid, mad) == expected


def test_saturation_needs_no_refined_ratio(monkeypatch) -> None:
    sim = MapSimulator((600, 0))
    real = pan_module.measure_scale_stages

    def measure(*args):
        result = real(*args)
        if sim.skill.state == MapPanState.ZOOM_FAR and not sim.skill._saturated:
            return result._replace(valid=False)
        return result

    monkeypatch.setattr(pan_module, "measure_scale_stages", measure)
    assert sim.run() == "on_target"
    saturation = [e["saturation_tap"] for e in sim.skill.logs if "saturation_tap" in e]
    assert saturation == ["moved"] * 4 + ["noop"]
    assert not any("remeasure" in e for e in sim.skill.logs)


def _hover(frame_id: int, kind=None, rect=None):
    return MapHoverResult(True, 1.0, kind, rect, 0.0, 0.0, 0.0, None, False, None, None, None, frame_id)


def test_spurious_single_other_read_never_masks_band() -> None:
    sim = MapSimulator()
    frame, state = sim._outputs()
    skill = sim.skill
    reads = [_hover(3), _hover(6, "other"), _hover(6, "other"), _hover(9), _hover(12)]
    for hover in reads:
        crop = skill._crop(frame, replace(state, map_hover=hover))
        assert crop[2] == ()
    # A spurious read with a rect masks only that rect (plus margin), never the band.
    crop = skill._crop(frame, replace(state, map_hover=_hover(15, "other", (900, 300, 100, 100))))
    assert crop[2] == ((876, 276, 148, 148),)


def test_band_needs_card_on_two_consecutive_reads() -> None:
    sim = MapSimulator()
    frame, state = sim._outputs()
    skill = sim.skill
    band = (tuple(sim.config.card_mask_band),)
    results = [skill._crop(frame, replace(state, map_hover=hover))[2] for hover in (
        _hover(3, "other"), _hover(3, "other"), _hover(6, "waypoint"), _hover(9), _hover(12, "other"),
    )]
    assert results == [(), (), band, (), ()]
    debounce = pan_module.CardBandDebounce(2)
    assert not debounce.observe(None)
    assert [debounce.observe(_hover(i, "whisper")) for i in (1, 2, 3)] == [False, True, True]


def _watch(sim: MapSimulator) -> tuple[list[dict], list[tuple[int, int | None, int]]]:
    pushes: list[dict] = []
    decisions: list[tuple[int, int | None, int]] = []
    start, step = sim.skill._start_push, sim.skill.step

    def start_push(frame, **kwargs):
        action = start(frame, **kwargs)
        pushes.append(dict(sim.skill._push))
        return action

    def watched(frame, state, services):
        fresh, count = sim.skill._evaluate_from, len(sim.skill.logs)
        action = step(frame, state, services)
        if any(e["event"] in ("push", "zoom") for e in sim.skill.logs[count:]):
            decisions.append((frame.frame_id, state.map_hover.frame_id if state.map_hover else None, fresh))
        return action

    sim.skill._start_push, sim.skill.step = start_push, watched
    return pushes, decisions


def test_phase_gate_stop_and_look_600px() -> None:
    sim = MapSimulator((600, 0), phase_gate=True)
    pushes, decisions = _watch(sim)
    assert sim.run() == "on_target" and sim.lock == "target"
    phases = set(sim.phases.values())
    assert phases == {"moving", "evaluating"}
    # (a) heavy detectors never run on a frame the skill processed while moving.
    assert sim.heavy_calls
    assert all(sim.phases[frame_id] == "evaluating" for frame_id, _, _ in sim.heavy_calls)
    assert all(phase == "evaluating" for _, _, phase in sim.heavy_calls)
    # Every push/zoom decision uses a hover read taken after the settle gate.
    assert decisions and all(hover_id is not None and hover_id >= fresh for _, hover_id, fresh in decisions)
    # Pushes never extend: resends stay inside the planned window and the release lands on end_id.
    logs = sim.skill.logs
    for push in pushes:
        window = [e for e in logs if e["event"] in ("resend", "release") and e["frame_id"] > push["start_id"]]
        resends = [e for e in window if e["event"] == "resend"]
        following = next((e for e in window if e["event"] == "release"), None)
        own = [e for e in resends if following is None or e["frame_id"] < following["frame_id"]]
        assert all(e["frame_id"] < push["end_id"] for e in own)
        if push["tap"]:
            assert not own and push["duration_ms"] <= sim.config.burst_ms
    assert all(not p["tap"] or p["distance_px"] <= sim.config.near_radius_px + 1e-6 for p in pushes)


def test_phase_gate_off_keeps_detectors_ungated() -> None:
    sim = MapSimulator((600, 0), phase_gate=False)
    assert sim.run() == "on_target"
    assert sim.phase_gate is None and sim.heavy_calls == []


def test_near_radius_uses_single_tap_and_evaluates_after_it() -> None:
    sim = MapSimulator((600, 0), phase_gate=True)
    pushes, decisions = _watch(sim)
    sim.skill.config = replace(sim.config, near_radius_px=80, fine_card_accept_radius_px=80,
                               neighbours_radius_px=80)
    assert sim.run() == "on_target"
    taps = [p for p in pushes if p["tap"]]
    assert taps
    logs = sim.skill.logs
    for tap in taps:
        after = [e for e in logs if e["frame_id"] > tap["start_id"] and e["event"] in ("push", "resend", "release", "zoom")]
        assert after and after[0]["event"] == "release"
        # One evaluation after the tap: no heavy read until the settle gate, then a fresh hover read.
        reads = [f for f, name, _ in sim.heavy_calls if name == "map_hover" and f > tap["start_id"]]
        assert reads and min(reads) >= after[0]["gate_until"] - 1
        later = [d for d in decisions if d[0] > tap["start_id"]]
        assert all(hover_id >= after[0]["gate_until"] - 1 for _, hover_id, _ in later)


@pytest.mark.parametrize("gate", [False, True])
def test_decoy_and_grab_outcomes_unchanged_by_gate(gate: bool) -> None:
    grab = MapSimulator((350, 0), kind="city", neighbour=SimIcon("neighbour", "waypoint", 340, 0), phase_gate=gate)
    assert grab.run() == "on_target" and grab.lock == "target"
    decoy = MapSimulator((600, 0), kind="waypoint", phase_gate=gate)
    decoy.icons.append(SimIcon("decoy", "waypoint", 243, 15))
    decoy.skill.selector = lambda allowed: max(allowed, key=lambda c: c.cx)
    assert decoy.run() == "on_target" and decoy.lock == "target"
    assert "decoy" in (lock for _, lock in decoy.lock_history)
    other = MapSimulator((600, 0), kind="waypoint", phase_gate=gate)
    other.icons.append(SimIcon("decoy", "waypoint", 243, 15))
    other.decoys.add("decoy")
    assert other.run() == "on_target" and other.lock == "target"
    assert any(e["event"] == "wrong_card" and e["card_kind"] == "other" for e in other.skill.logs)
    if gate:
        for sim in (grab, decoy, other):
            assert all(phase == "evaluating" for _, _, phase in sim.heavy_calls)


@pytest.mark.parametrize(("expected", "outcome"), [("TARG", "on_target"), ("target", "on_target")])
def test_expected_title_is_case_insensitive_substring(expected: str, outcome: str) -> None:
    sim = MapSimulator((10, 0), expected_title=True)
    sim.skill.expected_title = expected
    assert sim.run() == outcome
