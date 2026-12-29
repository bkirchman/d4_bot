from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from d4_bot.skill_result import SkillResult


@dataclass(frozen=True)
class LoopFacts:
    stage: str
    cycles_completed: int
    consecutive_failures: int
    pin_lost_streak: int
    town_attempts: int
    unread_retries: int
    favors: int | None
    cycle_silenced: bool
    resumes_this_cycle: int
    max_cycles: int
    max_consecutive_failures: int
    max_consecutive_pin_lost: int
    seed_walk_enabled: bool
    pin_lost_restart: bool
    no_whisper_wait_seconds: float
    select_failure_wait_seconds: float
    unread_retry_seconds: float
    max_resumes_per_cycle: int
    max_town_attempts: int
    max_unread_retries: int
    turnin_favors: int


@dataclass(frozen=True)
class Decision:
    next_stage: str
    stop_reason: str | None = None
    close_map_and_wait_seconds: float | None = None
    seed_bearing: tuple[float, float] | None = None
    count_failure: bool = False
    count_pin_lost: bool = False
    reset_pin_lost: bool = False
    cycle_complete: bool = False
    count_turnin: bool = False
    reset_town_attempts: bool = False
    unread_retry: bool = False
    resume_stage: bool = False


@dataclass(frozen=True)
class WhisperChoice:
    index: int | None
    reason: str


class Planner(Protocol):
    def decide(self, result: SkillResult, facts: LoopFacts) -> Decision: ...

    def decide_world_return(self, stage: str, tracker_incomplete: bool, facts: LoopFacts) -> Decision: ...

    def choose_whisper(self, survey: SkillResult) -> WhisperChoice | None: ...


class RulePlanner:
    def choose_whisper(self, survey: SkillResult) -> WhisperChoice:
        for index, candidate in enumerate(survey.facts["candidates"]):
            if candidate.get("accepted") is True:
                return WhisperChoice(index, "first_accepted")
        return WhisperChoice(None, "none_accepted")

    def decide(self, result: SkillResult, facts: LoopFacts) -> Decision:
        stage, outcome = facts.stage, result.outcome
        if outcome in ("character_dead", "left_world"):
            return Decision("STOP", stop_reason=outcome)
        if stage == "TOWN":
            if outcome == "in_town":
                return Decision("FAVORS", reset_town_attempts=True)
            reason = ("town_unreachable" if facts.town_attempts + 1 >= facts.max_town_attempts else
                      "max_consecutive_failures" if facts.consecutive_failures + 1 >= facts.max_consecutive_failures
                      else None)
            return Decision("STOP" if reason else "TOWN", stop_reason=reason, count_failure=True)
        if stage == "FAVORS" and outcome == "favors_read":
            favors = result.facts.get("favors")
            if favors is None:
                raise RuntimeError("favors_read without a favors value")
            return Decision("TURN_IN" if favors >= facts.turnin_favors else "SELECT")
        if stage == "TURN_IN":
            if outcome == "turnin_done":
                return Decision("FAVORS", count_turnin=True)
            return Decision("STOP", stop_reason="turnin_failed", count_failure=True)
        if stage == "SELECT" and outcome == "arrived_no_pin" and (
                not facts.seed_walk_enabled or facts.pin_lost_restart):
            return self._pin_lost(facts)
        if stage == "SELECT" and (outcome in ("ready_to_travel", "walk") or (
                outcome == "arrived_no_pin" and result.facts.get("seed_bearing") is not None)):
            if outcome == "arrived_no_pin":
                return Decision("CLEAR", seed_bearing=tuple(result.facts["seed_bearing"]))
            return Decision("TRAVEL")
        if stage == "SELECT":
            wait = facts.no_whisper_wait_seconds if outcome == "no_whisper_found" else facts.select_failure_wait_seconds
            rejects = result.facts.get("rejects", [])
            unread = outcome == "no_whisper_found" and bool(rejects) and (
                all(item.get("reason") == "expiry_unread" for item in rejects)
                or (not any(item.get("expiry_minutes") is not None for item in rejects)
                    and not any(item.get("reason") in ("expiry_short", "title", "objective") for item in rejects)))
            unread_retry = unread and facts.unread_retries < facts.max_unread_retries
            if unread_retry:
                wait = facts.unread_retry_seconds
            failed = outcome != "no_whisper_found"
            reason = ("max_consecutive_failures" if failed and
                      facts.consecutive_failures + 1 >= facts.max_consecutive_failures else None)
            return Decision("STOP" if reason else "FAVORS", stop_reason=reason,
                            close_map_and_wait_seconds=wait, count_failure=failed, unread_retry=unread_retry)
        if stage == "TRAVEL" and outcome == "arrived":
            return Decision("CLEAR", reset_pin_lost=True)
        if stage == "TRAVEL" and outcome in ("guide_lost", "pin_not_reached"):
            return self._pin_lost(facts)
        if stage in ("TRAVEL", "CLEAR") and outcome == "whisper_complete":
            complete = facts.cycles_completed + 1 >= facts.max_cycles
            return Decision("STOP" if complete else "TOWN", stop_reason="max_cycles" if complete else None,
                            reset_pin_lost=True, cycle_complete=True)
        reason = ("max_consecutive_failures" if facts.consecutive_failures + 1 >= facts.max_consecutive_failures
                  else None)
        return Decision("STOP" if reason else "TOWN", stop_reason=reason, count_failure=True)

    def _pin_lost(self, facts: LoopFacts) -> Decision:
        reason = ("pin_lost_repeated" if facts.pin_lost_streak + 1 >= facts.max_consecutive_pin_lost else None)
        return Decision("STOP" if reason else "TOWN", stop_reason=reason, count_pin_lost=True)

    def decide_world_return(self, stage: str, tracker_incomplete: bool, facts: LoopFacts) -> Decision:
        if tracker_incomplete and facts.resumes_this_cycle < facts.max_resumes_per_cycle:
            return Decision(stage, resume_stage=True)
        failed = not facts.cycle_silenced
        reason = ("max_consecutive_failures" if failed and
                  facts.consecutive_failures + 1 >= facts.max_consecutive_failures else None)
        return Decision("STOP" if reason else "TOWN", stop_reason=reason, count_failure=failed)