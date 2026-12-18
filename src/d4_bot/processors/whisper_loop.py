from __future__ import annotations

import json
import math
from dataclasses import asdict
from typing import Any, Callable, Mapping, TextIO

from framework.interfaces import Action, FrameProcessor, StampedFrame

from d4_bot.state import GameStateUpdater
from d4_bot.objective_tracker import ObjectiveTrackerResult
from d4_bot.planner import Decision, LoopFacts, Planner, RulePlanner
from d4_bot.skill_result import SkillResult, to_skill_result
from d4_bot.survival import SurvivalReflex
from d4_bot.processors.whisper_completion import WhisperCompletion


NEUTRAL = {"move_x": 0, "move_y": 0, "move_duration": 1,
           "aim_x": 0, "aim_y": 0, "aim_duration": 1}
STAGE_UPDATER = {"TOWN": "town", "FAVORS": "favors", "TURN_IN": "turnin",
                 "SELECT": "map", "TRAVEL": "field", "CLEAR": "field"}


class WhisperLoop(FrameProcessor):
    def __init__(
        self, updaters: Mapping[str, GameStateUpdater], factories: Mapping[str, Callable[[], Any]],
        survival: SurvivalReflex, close_payload: Mapping[str, Any], *, latency_frames: int,
        loop_margin_frames: int, max_cycles: int, max_wall_seconds: float,
        max_consecutive_failures: int = 3, no_whisper_wait_seconds: float = 300,
        select_failure_wait_seconds: float = 30,
        unread_retry_seconds: float = 15,
        pin_lost_restart: bool = True, max_consecutive_pin_lost: int = 5,
        seed_walk_enabled: bool = False,
        silenced_confirm_reads: int = 3, objective_fresh_seconds: float = 5.0,
        world_return_seconds: float = 1.0, world_return_timeout_seconds: float = 30.0,
        max_resumes_per_cycle: int = 2,
        max_town_attempts: int = 2, max_unread_retries: int = 3, turnin_favors: int = 10,
        clear_log_stream: TextIO | None = None,
        log_stream: TextIO,
        planner: Planner | None = None, planner_log_stream: TextIO | None = None,
    ) -> None:
        for name, value in (("latency_frames", latency_frames), ("loop_margin_frames", loop_margin_frames)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if type(max_resumes_per_cycle) is not int or max_resumes_per_cycle < 0:
            raise ValueError("max_resumes_per_cycle must be a non-negative integer")
        self.max_resumes_per_cycle = max_resumes_per_cycle
        for name, value in (("pin_lost_restart", pin_lost_restart), ("seed_walk_enabled", seed_walk_enabled)):
            if type(value) is not bool:
                raise ValueError(f"{name} must be a boolean")
        for name, value in (("max_cycles", max_cycles), ("max_consecutive_failures", max_consecutive_failures),
                            ("max_consecutive_pin_lost", max_consecutive_pin_lost),
                            ("max_town_attempts", max_town_attempts), ("turnin_favors", turnin_favors)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(max_unread_retries) is not int or max_unread_retries < 0:
            raise ValueError("max_unread_retries must be a non-negative integer")
        for name, value, zero in (("max_wall_seconds", max_wall_seconds, False),
                                  ("no_whisper_wait_seconds", no_whisper_wait_seconds, True),
                                  ("unread_retry_seconds", unread_retry_seconds, False),
                                  ("select_failure_wait_seconds", select_failure_wait_seconds, True)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (not zero and value == 0):
                raise ValueError(f"invalid {name}")
        for name, value in (("world_return_seconds", world_return_seconds),
                            ("world_return_timeout_seconds", world_return_timeout_seconds)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid {name}")
        if set(STAGE_UPDATER.values()) - updaters.keys() or set(STAGE_UPDATER) - factories.keys():
            raise ValueError("missing stage updater or child factory")
        self.updaters, self.factories, self.survival = updaters, factories, survival
        self.planner = planner if planner is not None else RulePlanner()
        self.planner_log_stream = planner_log_stream
        self.max_town_attempts, self.max_unread_retries, self.turnin_favors = (
            max_town_attempts, max_unread_retries, turnin_favors)
        self.close_payload = dict(close_payload)
        self.latency_frames, self.loop_margin_frames = latency_frames, loop_margin_frames
        self.max_cycles, self.max_wall_seconds = max_cycles, max_wall_seconds
        self.max_consecutive_failures, self.no_whisper_wait_seconds = max_consecutive_failures, no_whisper_wait_seconds
        self.select_failure_wait_seconds = select_failure_wait_seconds
        self.unread_retry_seconds = unread_retry_seconds
        self._unread_retries = 0
        self.pin_lost_restart = pin_lost_restart
        self.max_consecutive_pin_lost = max_consecutive_pin_lost
        self.seed_walk_enabled = seed_walk_enabled
        self.pin_lost_streak = 0
        self.world_return_seconds = world_return_seconds
        self.world_return_timeout_seconds = world_return_timeout_seconds
        self._world_wait_started: float | None = None
        self._world_seen_since: float | None = None
        self._world_last_read = -1
        self._world_screen_modes: list[str] = []
        self._world_resume_tracker: ObjectiveTrackerResult | None = None
        self._latest_screen_mode: str | None = None
        self._cycle_silenced = False
        self._cycle_completion = WhisperCompletion(silenced_confirm_reads, objective_fresh_seconds, log_stream)
        self.log_stream = log_stream
        self.clear_log_stream = clear_log_stream
        self.stage = "TOWN"
        self.child = factories["TOWN"]()
        self.outcome: str | None = None
        self.cycles_completed = self.failures = self.consecutive_failures = self.turnins = 0
        self.favors: int | None = None
        self.records: list[dict[str, Any]] = []
        self._record: dict[str, Any] = {"stages": [], "whisper_title": None, "travel_title": None, "resumes": 0}
        self._started: float | None = None
        self._stage_started: float | None = None
        self._stage_start_frame: int | None = None
        self._town_attempts = 0
        self._neutral_pending = False
        self._fresh_from = -1
        self._waiting_since: float | None = None
        self._wait_seconds = 0.0
        self._wait_world_fresh_from = -1
        self._close_pending = False
        self._stop_after_close = False
        self._stop_reason_after_close: str | None = None
        self._wait_next_stage = "FAVORS"
        self._last_frame_timestamp: float | None = None
        self._last_frame: StampedFrame | None = None
        self._town_close_fresh_from: int | None = None

    @property
    def elapsed_s(self) -> float:
        if self._started is None or self._last_frame_timestamp is None:
            return 0.0
        return self._last_frame_timestamp - self._started

    def _transition(self, frame: StampedFrame, target: str, outcome: str, *, reason: str | None = None,
                    seed_bearing: tuple[float, float] | None = None) -> None:
        source = self.stage
        elapsed = frame.timestamp - (self._stage_started if self._stage_started is not None else frame.timestamp)
        self._record["stages"].append({"stage": source, "outcome": outcome, "seconds": elapsed})
        completed_cycle = (source in ("TRAVEL", "CLEAR") and outcome == "whisper_complete") or outcome == "max_cycles"
        event = {"cycle": self.cycles_completed if completed_cycle else self.cycles_completed + 1,
                 "from": source, "to": target,
                 "child_outcome": outcome, "favors": self.favors, "elapsed_s": elapsed,
                 "consecutive_failures": self.consecutive_failures,
                 "pin_lost_streak": self.pin_lost_streak}
        if outcome == "whisper_complete":
            event["completion_reason"] = getattr(self.child, "completion_reason", None) or self._cycle_completion.reason
            self._record["stages"][-1]["completion_reason"] = event["completion_reason"]
            if self.clear_log_stream is not None and source == "TRAVEL":
                self.clear_log_stream.write(json.dumps({"event": "travel_outcome", "frame_id": frame.frame_id,
                                                        "outcome": outcome,
                                                        "completion_reason": event["completion_reason"]}) + "\n")
                self.clear_log_stream.flush()
        self.log_stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        self.log_stream.flush()
        self.stage = target
        self._stage_started = frame.timestamp
        self._stage_start_frame = frame.frame_id
        if target == "STOP":
            self.outcome = reason or outcome
            if not (source == "TOWN" and outcome == "max_cycles"):
                self.records.append(self._record)
            return
        self.child = (self.factories[target]() if seed_bearing is None
                      else self.factories[target](seed_bearing=seed_bearing))
        self._neutral_pending = True

    def _failure(self) -> bool:
        self.failures += 1
        self.consecutive_failures += 1
        return self.consecutive_failures >= self.max_consecutive_failures

    def _loop_facts(self) -> LoopFacts:
        return LoopFacts(self.stage, self.cycles_completed, self.consecutive_failures, self.pin_lost_streak,
                         self._town_attempts, self._unread_retries, self.favors, self._cycle_silenced,
                         self._record["resumes"], self.max_cycles, self.max_consecutive_failures,
                         self.max_consecutive_pin_lost, self.seed_walk_enabled, self.pin_lost_restart,
                         self.no_whisper_wait_seconds, self.select_failure_wait_seconds, self.unread_retry_seconds,
                         self.max_resumes_per_cycle, self.max_town_attempts, self.max_unread_retries,
                         self.turnin_favors)

    def _skill_result(self, frame: StampedFrame, outcome: str) -> SkillResult:
        start = self._stage_start_frame if self._stage_start_frame is not None else frame.frame_id
        started = self._stage_started if self._stage_started is not None else frame.timestamp
        return to_skill_result(self.stage, self.child, outcome, start, frame.frame_id, frame.timestamp - started)

    def _log_decision(self, result: SkillResult, decision: Decision) -> None:
        if self.planner_log_stream is not None:
            self.planner_log_stream.write(json.dumps({"event": "decision", "planner": "rule",
                                                      "result": asdict(result), "decision": asdict(decision)},
                                                     allow_nan=False) + "\n")
            self.planner_log_stream.flush()

    def _wait_for_world(self, frame: StampedFrame) -> Action:
        self._world_wait_started = frame.timestamp
        self._world_seen_since = None
        self._world_last_read = -1
        self._world_screen_modes = []
        if self._latest_screen_mode is not None:
            self._world_screen_modes.append(self._latest_screen_mode)
        tracker = self._cycle_completion.latest_tracker
        self._world_resume_tracker = (
            tracker if tracker is not None and tracker.done < tracker.total
            and 0 <= frame.timestamp - tracker.timestamp <= self._cycle_completion.objective_fresh_seconds * 6
            else None)
        self._fresh_from = frame.frame_id + self.latency_frames + self.loop_margin_frames
        self.log_stream.write(json.dumps({"event": "wait_world", "stage": self.stage,
                                          "frame_id": frame.frame_id}) + "\n")
        self.log_stream.flush()
        return Action(frame.frame_id, frame.timestamp, dict(NEUTRAL))

    def stop(self, reason: str) -> None:
        if self.outcome is None and self._last_frame is not None:
            self._transition(self._last_frame, "STOP", reason)

    def process(self, frame: StampedFrame, services: Mapping[str, Any]) -> Action | None:
        if self.outcome is not None:
            return None
        if self._started is None:
            self._started = self._stage_started = frame.timestamp
            self._stage_start_frame = frame.frame_id
        self._last_frame_timestamp = frame.timestamp
        self._last_frame = frame
        updater = "town" if self._waiting_since is not None else STAGE_UPDATER[self.stage]
        state = self.updaters[updater].update(frame)
        self._latest_screen_mode = state.screen_mode
        if (self.stage in ("TRAVEL", "CLEAR") and frame.frame_id >= self._fresh_from
                and self._cycle_completion.update(state)):
            self._cycle_silenced = True
        if self._world_wait_started is not None:
            if state.screen_mode == "DEATH":
                self._transition(frame, "STOP", "character_dead")
                return None
            if frame.timestamp - self._world_wait_started >= self.world_return_timeout_seconds:
                self._transition(frame, "STOP", "left_world")
                return None
            if self.elapsed_s >= self.max_wall_seconds:
                self._transition(frame, "STOP", "max_wall_seconds")
                return None
            read = state.screen_mode_frame_id
            if read is not None and read >= self._fresh_from and read > self._world_last_read:
                self._world_last_read = read
                if state.screen_mode not in self._world_screen_modes:
                    self._world_screen_modes.append(state.screen_mode)
                if state.screen_mode == "IN_WORLD":
                    if self._world_seen_since is None:
                        self._world_seen_since = frame.timestamp
                    elif frame.timestamp - self._world_seen_since >= self.world_return_seconds:
                        if getattr(self.survival, "terminal_reason", "left_world") == "left_world":
                            self.survival.clear_left_world()
                        duration = frame.timestamp - self._world_wait_started
                        event = {"event": "world_return", "frame_id": frame.frame_id,
                                 "left_world_seconds": duration, "screen_modes": self._world_screen_modes}
                        self._world_wait_started = None
                        self.log_stream.write(json.dumps(event) + "\n")
                        self.log_stream.flush()
                        if self.clear_log_stream is not None:
                            self.clear_log_stream.write(json.dumps(event) + "\n")
                            self.clear_log_stream.flush()
                        tracker = self._world_resume_tracker
                        latest = self._cycle_completion.latest_tracker
                        incomplete = tracker is not None and latest is not None and latest.done < latest.total
                        decision = self.planner.decide_world_return(self.stage, incomplete, self._loop_facts())
                        self._log_decision(self._skill_result(frame, "left_world"), decision)
                        if decision.resume_stage:
                            self._record["resumes"] += 1
                            self.log_stream.write(json.dumps({
                                "event": "resume_after_world_return", "stage": self.stage,
                                "done": tracker.done, "total": tracker.total, "resume": self._record["resumes"],
                                "left_world_seconds": duration, "screen_modes": self._world_screen_modes}) + "\n")
                            self.log_stream.flush()
                            self.child = self.factories[self.stage]()
                            self._neutral_pending = True
                        else:
                            if decision.count_failure:
                                self._failure()
                            if decision.next_stage == "STOP":
                                self._transition(frame, "STOP", "left_world", reason=decision.stop_reason)
                            else:
                                self._transition(frame, decision.next_stage, "world_return")
                else:
                    self._world_seen_since = None
            return None
        if self.stage == "SELECT" and self._waiting_since is None and state.screen_mode == "MAP":
            self.survival.expect_absence_until(frame.timestamp + max(1.0, self.no_whisper_wait_seconds + 1.0))
        elif (self._waiting_since is not None and state.screen_mode == "IN_WORLD"
              and state.screen_mode_frame_id is not None
              and state.screen_mode_frame_id >= self._wait_world_fresh_from):
            self.survival.clear_expected_absence()
        terminal = self.survival.check_terminal(frame, state)
        if terminal is not None:
            if terminal == "left_world" and self.stage in ("TRAVEL", "CLEAR"):
                if self.stage == "CLEAR" and self.clear_log_stream is not None:
                    self.clear_log_stream.write(json.dumps({"event": "clear_outcome", "frame_id": frame.frame_id,
                                                            "outcome": terminal}) + "\n")
                    self.clear_log_stream.flush()
                return self._wait_for_world(frame)
            self._transition(frame, "STOP", terminal)
            return None
        if self.elapsed_s >= self.max_wall_seconds:
            self._transition(frame, "STOP", "max_wall_seconds")
            return None
        if self._close_pending:
            self._close_pending = False
            self._waiting_since = frame.timestamp
            self._wait_world_fresh_from = frame.frame_id + self.latency_frames + self.loop_margin_frames
            if self._stop_after_close:
                self._transition(frame, "STOP", self.child.outcome, reason=self._stop_reason_after_close)
            if state.screen_mode == "MAP":
                return Action(frame.frame_id, frame.timestamp, dict(self.close_payload))
            if self.outcome is not None:
                return None
        if self._waiting_since is not None:
            if frame.timestamp - self._waiting_since >= self._wait_seconds:
                self._waiting_since = None
                self.survival.clear_expected_absence()
                self._transition(frame, self._wait_next_stage, self.child.outcome)
            return None
        if self._neutral_pending:
            self._neutral_pending = False
            self._fresh_from = frame.frame_id + self.latency_frames + self.loop_margin_frames
            return Action(frame.frame_id, frame.timestamp, dict(NEUTRAL))
        if frame.frame_id < self._fresh_from:
            return None
        if self.stage == "TOWN":
            if self._town_close_fresh_from is not None:
                if (frame.frame_id < self._town_close_fresh_from or state.screen_mode != "IN_WORLD"
                        or state.screen_mode_frame_id is None
                        or state.screen_mode_frame_id < self._town_close_fresh_from):
                    return None
                self._town_close_fresh_from = None
                self.survival.clear_expected_absence()
            elif state.screen_mode == "MAP":
                self._town_close_fresh_from = frame.frame_id + self.latency_frames + self.loop_margin_frames
                self.survival.expect_absence_until(frame.timestamp + self.max_wall_seconds)
                return Action(frame.frame_id, frame.timestamp, dict(self.close_payload))
        action = self.child.step(frame, state, services)
        outcome = (self.child.terminal_status if self.stage in ("TRAVEL", "CLEAR") else self.child.outcome)
        if outcome is None:
            return action
        if self.stage == "SELECT" and outcome not in ("ready_to_travel", "walk"):
            select = self.child.select
            event = {"event": "select_end", "outcome": outcome, "visits": select.visits,
                     "rejects": [{key: item.get(key) for key in ("title", "reason", "position")}
                                 for item in select.rejects]}
            if self.child.waypoint_active:
                event["waypoint"] = self.child.record.get("waypoint")
                event["seed_bearing"] = self.child.record.get("seed_bearing")
            self.log_stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
            self.log_stream.flush()
        if outcome == "left_world" and self.stage in ("TRAVEL", "CLEAR"):
            return self._wait_for_world(frame)
        result = self._skill_result(frame, outcome)
        decision = self.planner.decide(result, self._loop_facts())
        self._log_decision(result, decision)
        if decision.count_failure:
            self._failure()
            if self.stage == "TOWN":
                self._town_attempts += 1
        if decision.reset_town_attempts:
            self._town_attempts = 0
        if decision.count_turnin:
            self.turnins += 1
        if decision.count_pin_lost:
            self.pin_lost_streak += 1
        if decision.reset_pin_lost:
            self.pin_lost_streak = 0
        if self.stage == "FAVORS" and outcome == "favors_read":
            self.favors = result.facts["favors"]
        if decision.close_map_and_wait_seconds is not None:
            self._wait_seconds = decision.close_map_and_wait_seconds
            if decision.unread_retry:
                self._unread_retries += 1
                self.log_stream.write(json.dumps({"event": "unread_retry", "attempt": self._unread_retries,
                                                  "wait_seconds": self._wait_seconds}) + "\n")
                self.log_stream.flush()
            else:
                self._unread_retries = 0
            self._stop_after_close = decision.next_stage == "STOP"
            self._stop_reason_after_close = decision.stop_reason
            self._wait_next_stage = decision.next_stage
            self._close_pending = True
        elif self.stage == "SELECT" and decision.next_stage in ("TRAVEL", "CLEAR"):
            self._unread_retries = 0
            self._cycle_silenced = False
            self._cycle_completion.reset()
            self._record["whisper_title"] = result.facts["whisper_title"]
            self._record["travel_title"] = result.facts["travel_title"]
            self._transition(frame, decision.next_stage, outcome, seed_bearing=decision.seed_bearing)
        elif decision.cycle_complete:
            self.cycles_completed += 1
            self.consecutive_failures = 0
            self._cycle_silenced = False
            self._transition(frame, "TOWN", outcome)
            self.records.append(self._record)
            self._record = {"stages": [], "whisper_title": None, "travel_title": None, "resumes": 0}
            if decision.next_stage == "STOP":
                self._transition(frame, "STOP", "max_cycles", reason=decision.stop_reason)
        else:
            self._transition(frame, decision.next_stage, outcome, reason=decision.stop_reason)
        if outcome in ("character_dead", "left_world"):
            return None
        return action
