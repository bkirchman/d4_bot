from __future__ import annotations


class PhaseGate:
    """Opt-in switch a skill flips to pause heavy detectors while the view is moving.

    Detectors built with a gate skip inference while ``active`` is False and keep
    returning their last result, exactly as between cadence frames.
    """

    GATED_DETECTORS = ("map_hover", "map_icons", "map_legend", "screen_mode", "teleport_dialog")

    def __init__(self) -> None:
        self.active = True

    @property
    def phase(self) -> str:
        return "evaluating" if self.active else "moving"
