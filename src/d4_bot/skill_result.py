from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class SkillResult:
    skill: str
    status: str
    outcome: str
    retryable: bool
    seconds: float
    start_frame: int
    end_frame: int
    facts: Mapping[str, Any]
    evidence: tuple[str, ...] = ()


_ABORTED = {"character_dead", "left_world", "max_wall_seconds"}
_OK = {"in_town", "favors_read", "turnin_done", "ready_to_travel", "walk", "arrived", "whisper_complete",
       "surveyed", "cinder_target", "time_cap", "helltide_over"}
_FIELD = {"arrived", "guide_lost", "pin_not_reached", "stuck_unrecoverable", "travel_timeout",
          "combat_timeouts_exceeded", "mounted_at_start", "whisper_complete", "combat_clear",
          "combat_timeout", "max_engagements"}
_OUTCOME_NAMES = {
    "TOWN": {"in_town", "not_in_town", "teleport_not_started", "arrival_timeout"},
    "FAVORS": {"favors_read", "favors_unreadable", "map_open_timeout", "map_close_timeout"},
    "TURN_IN": {"turnin_done", "teleport_failed", "mount_failed", "crow_not_reached", "prompt_not_found",
                "reward_dialog_missing", "reward_not_accepted", "timeout", "in_town", "not_in_town",
                "teleport_not_started", "arrival_timeout", "favors_read", "favors_unreadable",
                "map_open_timeout", "map_close_timeout"},
    "SELECT": {"ready_to_travel", "arrived_no_pin", "walk", "pan_failed", "card_timeout", "dialog_not_seen",
               "dialog_not_confirmed", "dialog_cancelled", "dialog_not_cancelled", "arrival_timeout",
               "cast_interrupted", "not_arrived", "arrived", "selected", "accepted_dry", "no_whisper_found",
               "card_changed", "map_lost", "pin_not_confirmed", "select_not_confirmed", "map_close_timeout",
               "on_target", "target_lost", "wrong_card", "no_progress", "pan_timeout", "zoom_failed", "surveyed"},
    "TRAVEL": _FIELD,
    "CLEAR": _FIELD | {"no_targets"},
    "FARM": {"cinder_target", "time_cap", "helltide_over", "no_progress", "too_many_deaths", "revive_failed",
             "stuck_unrecoverable", "combat_timeouts_exceeded", "travel_timeout", "mounted_at_start", "interrupted"},
}
OUTCOMES = {
    stage: {outcome: ("aborted" if outcome in _ABORTED or (stage == "FARM" and outcome == "interrupted")
                      else "ok" if outcome in _OK else "failed",
                      (outcome == "left_world" and stage in ("TRAVEL", "CLEAR")) or
                      (outcome not in _ABORTED and outcome not in _OK and outcome != "interrupted"
                       and stage != "TURN_IN"))
            for outcome in outcomes | _ABORTED}
    for stage, outcomes in _OUTCOME_NAMES.items()
}


def to_skill_result(stage: str, child: Any, outcome: str, start_frame: int, end_frame: int,
                    seconds: float) -> SkillResult:
    mapped = OUTCOMES.get(stage, {}).get(outcome)
    if mapped is None:
        return SkillResult(stage, "failed", outcome, False, seconds, start_frame, end_frame, {"unmapped": True})
    facts: dict[str, Any] = {}
    if stage == "FAVORS":
        facts["favors"] = getattr(child, "favors", None)
    elif stage == "SELECT" and outcome == "surveyed":
        import json

        facts = {"candidates": json.loads(json.dumps(child.survey, allow_nan=False))}
        evidence = getattr(child, "evidence_path", None)
        return SkillResult(stage, mapped[0], outcome, mapped[1], seconds, start_frame, end_frame, facts,
                           (str(evidence),) if evidence is not None else ())
    elif stage == "SELECT":
        record = getattr(child, "record", None) or {}
        whisper = record.get("whisper") or {}
        waypoint = record.get("waypoint") or {}
        select = getattr(child, "select", None)
        rejects = getattr(select, "rejects", [])
        seed = record.get("seed_bearing")
        facts = {"whisper_title": whisper.get("title"), "expiry_minutes": whisper.get("expiry_minutes"),
                 "travel_mode": whisper.get("travel_mode"), "travel_title": waypoint.get("travel_title"),
                 "seed_bearing": list(seed) if seed is not None else None,
                 "visits": getattr(select, "visits", None), "reject_count": len(rejects),
                 "rejects": [{"reason": item.get("reason"), "expiry_minutes": item.get("expiry_minutes")}
                             for item in rejects]}
    elif stage in ("TRAVEL", "CLEAR"):
        facts["completion_reason"] = getattr(child, "completion_reason", None)
    elif stage == "FARM":
        facts = {name: getattr(child, name, None) for name in
                 ("cinders_start", "cinders_end", "deaths", "town_outcome")}
    return SkillResult(stage, mapped[0], outcome, mapped[1], seconds, start_frame, end_frame, facts)