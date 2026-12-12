from d4_bot.processors.teleport_transition import TeleportTransition, TeleportTransitionState
from d4_bot.state import GameState
from framework.interfaces import StampedFrame


def transition() -> TeleportTransition:
    return TeleportTransition(
        input_frame_id=10, input_timestamp=0, latency_frames=2, loop_margin_frames=1,
        cast_timeout_seconds=6, arrive_timeout_seconds=12, confirm_timeout_seconds=3,
        confirm_reads=3, arrival_predicate=lambda s: s.screen_mode == "IN_WORLD" and not s.in_town,
        wait_world=True,
    )


def tick(skill: TeleportTransition, frame_id: int, timestamp: float, mode: str) -> None:
    skill.step(StampedFrame(frame_id, timestamp, None),
               GameState(frame_id, timestamp, False, frame_id, screen_mode=mode,
                         screen_mode_frame_id=frame_id))


def test_wait_world_does_not_confuse_map_with_loading() -> None:
    skill = transition()
    tick(skill, 11, 0.1, "IN_WORLD")
    tick(skill, 13, 0.2, "MAP")
    assert skill.state == TeleportTransitionState.WAIT_WORLD
    tick(skill, 14, 0.3, "IN_WORLD")
    assert skill.state == TeleportTransitionState.CASTING
    tick(skill, 15, 1, "UNKNOWN")
    assert skill.state == TeleportTransitionState.LOADING
    for frame_id in (16, 17, 18):
        tick(skill, frame_id, 2 + (frame_id - 16) / 10, "IN_WORLD")
    assert skill.outcome == "arrived"


def test_origin_cast_never_leaves() -> None:
    skill = transition()
    tick(skill, 13, 0.5, "IN_WORLD")
    tick(skill, 20, 6.5, "IN_WORLD")
    assert skill.outcome == "cast_interrupted"


def test_wait_world_times_out_on_map() -> None:
    skill = transition()
    tick(skill, 13, 6, "MAP")
    assert skill.outcome == "cast_interrupted"


def test_timeout_does_not_transition_on_pre_effect_frame() -> None:
    skill = transition()
    tick(skill, 12, 7, "MAP")
    assert skill.state == TeleportTransitionState.WAIT_WORLD
    tick(skill, 13, 7, "MAP")
    assert skill.outcome == "cast_interrupted"
