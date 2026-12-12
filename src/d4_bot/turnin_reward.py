from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

from d4_bot.commands import build_command_registry, load_buttons_config
from d4_bot.detectors.reward_dialog import RewardKind
from d4_bot.state import GameState
from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action


def choose_row(rows: Sequence[RewardKind]) -> int:
    if len(rows) not in (3, 4) or any(row not in ("starred", "junk", "other") for row in rows):
        raise ValueError("rows must contain three or four reward kinds")
    for kind in ("starred", "other"):
        for index, row in enumerate(rows):
            if row == kind:
                return index
    return 0


def steps_to_row(highlighted_row: int, target_row: int, row_count: int = 4) -> int:
    if type(row_count) is not int or row_count not in (3, 4):
        raise ValueError("row_count must be three or four")
    if any(isinstance(row, bool) or not isinstance(row, int) or not 0 <= row < row_count
           for row in (highlighted_row, target_row)):
        raise ValueError("row indices must be within the dialog")
    return target_row - highlighted_row


def next_reward_action(
    state: GameState, latency_frames: int, last_press_frame_id: int | None,
    *, commands: CommandRegistry | None = None,
) -> Action | None | Literal["done"]:
    if isinstance(latency_frames, bool) or not isinstance(latency_frames, int) or latency_frames < 0:
        raise ValueError("latency_frames must be a non-negative integer")
    if last_press_frame_id is not None and (
        isinstance(last_press_frame_id, bool) or not isinstance(last_press_frame_id, int) or last_press_frame_id < 0
    ):
        raise ValueError("last_press_frame_id must be a non-negative integer or None")
    result = state.reward_dialog
    read_id = state.reward_dialog_frame_id
    if result is None or read_id is None or result.frame_id != read_id or read_id > state.frame_id:
        return None
    if last_press_frame_id is not None:
        if read_id <= last_press_frame_id or read_id < last_press_frame_id + latency_frames:
            return None
    elif read_id != state.frame_id:
        return None
    if not result.present:
        return "done" if last_press_frame_id is not None else None
    if result.highlighted_row is None:
        return None
    steps = steps_to_row(result.highlighted_row, choose_row(result.rows), len(result.rows))
    command = "menu_down" if steps > 0 else "menu_up" if steps < 0 else "press_a"
    if commands is None:
        buttons_path = Path(__file__).resolve().parents[2] / "configs" / "buttons.yaml"
        commands = build_command_registry(load_buttons_config(buttons_path))
    return Action(state.frame_id, state.timestamp, commands.get(command)())
