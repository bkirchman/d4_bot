from __future__ import annotations


def map_pan_burst(move_x: int, move_y: int, duration_ms: int) -> dict[str, int]:
    for name, value in (("move_x", move_x), ("move_y", move_y)):
        if isinstance(value, bool) or not isinstance(value, int) or not -100 <= value <= 100:
            raise ValueError(f"{name} must be an integer between -100 and 100")
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or not 1 <= duration_ms <= 2147483647:
        raise ValueError("duration_ms must be a positive integer in controller range")
    return {"move_x": move_x, "move_y": move_y, "move_duration": duration_ms}
