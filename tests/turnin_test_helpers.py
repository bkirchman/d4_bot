from __future__ import annotations

from dataclasses import asdict
from typing import Any

from d4_bot.turnin_walk import WalkSegment


TEST_WALK_SEGMENTS = (
    WalkSegment(150, 1.2),
    WalkSegment(180, 1.2),
    WalkSegment(-155, 1.1),
)


def use_test_walk_segments(data: dict[str, Any]) -> None:
    data["walk"]["segments"] = [asdict(segment) for segment in TEST_WALK_SEGMENTS]
