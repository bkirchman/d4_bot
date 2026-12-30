from __future__ import annotations

import json
import math
from collections import deque
from typing import Any, Callable, Mapping, TextIO

from framework.contrib.content_loops import CommandRegistry
from framework.interfaces import Action, FrameProcessor, StampedFrame

from d4_bot.fake_enemies import FakeEnemies
from d4_bot.helltide_farm_config import HelltideFarmConfig
from d4_bot.processors.whisper_loop import NEUTRAL
from d4_bot.state import GameState, GameStateUpdater
from d4_bot.wall_router import WallRouter


class HelltideFarmProcessor(FrameProcessor):
    def __init__(self, updaters: Mapping[str, GameStateUpdater], factories: Mapping[str, Callable[[], Any]],
                 commands: CommandRegistry, config: HelltideFarmConfig, latency_frames: int,
                 loop_margin_frames: int, log_stream: TextIO, router: WallRouter | None = None) -> None:
        if set(("field", "town")) - updaters.keys() or set(("field", "town")) - factories.keys():
            raise ValueError("field and town updaters and factories are required")
        if any(type(n) is not int or n < 0 for n in (latency_frames, loop_margin_frames)):
            raise ValueError("latency and margin must be non-negative integers")
        self.updaters, self.factories, self.commands, self.config = updaters, factories, commands, config
        self.latency_frames, self.loop_margin_frames, self.log_stream = latency_frames, loop_margin_frames, log_stream
        self.state = "FARM"
        self.router = router
        self.fakes = None
        if router is not None and config.fake_enemies.enabled:
            self.fakes = FakeEnemies(config.fake_enemies, router, latency_frames, self._log)
            updaters["field"].dot_filter = self.fakes.dot_filter
        self._seen_stalls = 0
        self.child = factories["field"]()
        self.outcome: str | None = None
        self.reason: str | None = None
        self.town_outcome: str | None = None
        self.cinders_start: int | None = None
        self.cinders_end: int | None = None
        self.deaths = 0
        self.death_records: list[dict[str, int | None]] = []
        self.seconds = {"fighting": 0.0, "chasing": 0.0, "walking": 0.0, "stuck_recovery": 0.0}
        self._started: float | None = None
        self._last_timestamp: float | None = None
        self._last_status: float | None = None
        self._last_cinder_frame = -1
        self._progress_at: float | None = None
        self._panel_last_id = -1
        self._panel_missing_since: float | None = None
        self._panel_missing_count = 0
        self._timer: int | None = None
        self._restarts: deque[float] = deque()
        self._neutral_pending = True
        self._fresh_from = -1
        self._death_active = False
        self._death_started = 0.0
        self._revive_attempts = 0
        self._revive_last_press: float | None = None
        self._revive_fresh_from = -1
        self._revive_cinder_after = -1
        self._world_started = 0.0
        self._world_seen_since: float | None = None
        self._world_last_read = -1
        self._waiting_after_death = False
        self._stop_outcome: str | None = None
        self._stop_reason: str | None = None
        self._town_since: float | None = None
        self._town_gap_since: float | None = None
        self._town_attempts = 0  # deaths while returning
        self._town_casts = 0
        self._town_last_cast = False
        self._town_casting = False
        self._revive_from_town = False
        self._town_death_exhausted = False
        self._seen_stuck = 0

    @property
    def elapsed_seconds(self) -> float:
        return (self._last_timestamp - self._started
                if self._started is not None and self._last_timestamp is not None else 0.0)

    @property
    def record(self) -> dict[str, Any]:
        gained = (self.cinders_end - self.cinders_start
                  if self.cinders_end is not None and self.cinders_start is not None else None)
        minutes = self.elapsed_seconds / 60
        return {"outcome": self.outcome or self._stop_outcome, "reason": self.reason or self._stop_reason,
                "minutes": minutes, "cinders_start": self.cinders_start, "cinders_end": self.cinders_end,
                "cinders_gained": gained, "cinders_per_minute": gained / minutes if gained is not None and minutes > 0 else None,
                "deaths": self.deaths, "death_records": self.death_records, "town_outcome": self.town_outcome,
                "seconds": dict(self.seconds)}

    def _log(self, frame: StampedFrame, event: str, **values: Any) -> None:
        self.log_stream.write(json.dumps({"event": event, "frame_id": frame.frame_id,
                                          "timestamp": frame.timestamp, **values}, allow_nan=False) + "\n")
        self.log_stream.flush()

    def _replace(self, kind: str) -> None:
        self.child = self.factories[kind]()
        self._neutral_pending = True
        self._seen_stuck = 0
        self._seen_stalls = 0
        self._town_gap_since = None

    def _enter_town(self, timestamp: float) -> None:
        self.state = "TO_TOWN"
        self._town_casting = False
        self._town_gap_since = None
        if self._town_since is None:
            self._town_since = timestamp

    def _forget_walls(self, reason: str) -> None:
        if self.router is not None:
            self.router.clear(reason)

    def _finish(self, frame: StampedFrame, outcome: str, reason: str | None = None) -> None:
        self.outcome, self.reason, self.state = outcome, reason or outcome, "DONE"
        self._log(frame, "stop", **self.record)

    def request_stop(self, frame: StampedFrame, outcome: str, reason: str | None = None) -> None:
        if self._stop_outcome is not None or self.outcome is not None:
            return
        self._stop_outcome, self._stop_reason = outcome, reason or outcome
        if self.state in ("REVIVE", "WAIT_WORLD"):
            return
        self._enter_town(frame.timestamp)
        if getattr(self.child, "terminal_status", None) is not None:
            self._replace("field")

    def interrupt(self, frame: StampedFrame) -> None:
        if self._started is None:
            self._started = frame.timestamp
            self._log(frame, "start")
        self._last_timestamp = frame.timestamp
        self._stop_outcome = self._stop_reason = "interrupted"
        self._finish(frame, "interrupted")

    def _death(self, frame: StampedFrame) -> None:
        from_town = self.state == "TO_TOWN" or (
            self.state == "WAIT_WORLD" and self._waiting_after_death and self._revive_from_town)
        if from_town:
            self._town_attempts += 1
            self._town_death_exhausted = self._town_last_cast or self._town_attempts >= self.config.town_attempts
        self._revive_from_town = from_town
        self.deaths += 1
        self.death_records.append({"before": self.cinders_end, "after": None})
        self._log(frame, "death", deaths=self.deaths, cinders=self.cinders_end)
        self._forget_walls("death")
        self._death_active = True
        self._death_started = frame.timestamp
        self._revive_attempts = 0
        self._revive_last_press = None
        self.state = "REVIVE"
        self.child = None
        self._neutral_pending = True

    def _world_wait(self, frame: StampedFrame, after_death: bool) -> None:
        self.state = "WAIT_WORLD"
        self._waiting_after_death = after_death
        self._world_started = frame.timestamp
        self._world_seen_since = None
        self._world_last_read = -1
        self._panel_missing_since = None
        self._panel_missing_count = 0
        self.child = None
        self._neutral_pending = True

    def _account(self, frame: StampedFrame) -> None:
        if self._last_timestamp is None or self.child is None or self._town_casting:
            return
        delta = max(0.0, frame.timestamp - self._last_timestamp)
        mode = getattr(getattr(self.child, "mode", None), "value", None)
        pursue = getattr(self.child, "non_fight", None)
        driver = getattr(pursue, "_driver", None)
        if getattr(driver, "active_recovery", None) is not None:
            self.seconds["stuck_recovery"] += delta
        elif mode == "fight":
            self.seconds["fighting"] += delta
        elif mode == "navigate" and getattr(pursue, "walking_no_target", False):
            self.seconds["walking"] += delta
        elif mode == "navigate" and getattr(pursue, "pursuing", False):
            self.seconds["chasing"] += delta

    def _panel(self, frame: StampedFrame, state: GameState, *, allow_stop: bool = True) -> None:
        panel = state.helltide_panel
        if (state.screen_mode != "IN_WORLD" or state.screen_mode_frame_id is None
                or state.screen_mode_frame_id < self._fresh_from or panel is None):
            return
        if panel.timer_seconds is not None:
            self._timer = panel.timer_seconds
        if panel.cinders is not None and panel.cinders_frame_id is not None and (
                panel.cinders_frame_id >= self._fresh_from and panel.cinders_frame_id > self._last_cinder_frame):
            previous = self.cinders_end
            self._last_cinder_frame = panel.cinders_frame_id
            self.cinders_end = panel.cinders
            if self.cinders_start is None:
                self.cinders_start = panel.cinders
            if previous is None or panel.cinders > previous:
                self._progress_at = frame.timestamp
                if self.fakes is not None:
                    self.fakes.reset()
            if self.death_records and self.death_records[-1]["after"] is None and (
                    panel.cinders_frame_id > self._revive_cinder_after >= 0):
                self.death_records[-1]["after"] = panel.cinders
                self._progress_at = frame.timestamp
                self._log(frame, "revive", cinders_after=panel.cinders, deaths=self.deaths)
                self._revive_cinder_after = -1
        if panel.frame_id < self._fresh_from or panel.frame_id <= self._panel_last_id:
            return
        self._panel_last_id = panel.frame_id
        if panel.present:
            self._panel_missing_count = 0
            self._panel_missing_since = None
        else:
            if self._panel_missing_since is None:
                self._panel_missing_since = frame.timestamp
            self._panel_missing_count += 1
            if (allow_stop and self._panel_missing_count >= self.config.panel_missing_reads
                    and frame.timestamp - self._panel_missing_since >= self.config.panel_missing_seconds):
                self.request_stop(frame, "helltide_over",
                                  "ended" if self._timer is not None
                                  and self._timer < self.config.ended_timer_seconds else "left_zone")

    def process(self, frame: StampedFrame, services: Mapping[str, Any]) -> Action | None:
        if self.outcome is not None:
            return None
        if self._started is None:
            self._started = self._progress_at = frame.timestamp
            self._last_status = frame.timestamp
            self._log(frame, "start")
        self._account(frame)
        self._last_timestamp = frame.timestamp
        updater = "town" if self.state == "TO_TOWN" and self._town_casting else "field"
        state = self.updaters[updater].update(frame)
        if self.router is not None:
            self.router.observe(frame, state.screen_mode == "IN_WORLD")
        screen_fresh = state.screen_mode_frame_id is not None and state.screen_mode_frame_id >= self._fresh_from
        if screen_fresh and state.screen_mode == "DEATH" and not self._death_active:
            self._death(frame)
        if self._last_status is not None and frame.timestamp - self._last_status >= self.config.status_interval_seconds:
            self._last_status = frame.timestamp
            self._log(frame, "status", cinders=self.cinders_end, timer_seconds=self._timer, deaths=self.deaths,
                      state=self.state, travel_mode=getattr(getattr(self.child, "mode", None), "value", None))
        if self._neutral_pending:
            self._neutral_pending = False
            self._fresh_from = frame.frame_id + self.latency_frames + self.loop_margin_frames
            return Action(frame.frame_id, frame.timestamp, dict(NEUTRAL))
        if frame.frame_id < self._fresh_from or not screen_fresh:
            return None
        if self.state == "REVIVE":
            if self._revive_last_press is not None and state.screen_mode != "DEATH" and (
                    state.screen_mode_frame_id is not None and state.screen_mode_frame_id >= self._revive_fresh_from):
                self._revive_cinder_after = self._revive_fresh_from - 1
                self._world_wait(frame, True)
                return None
            if state.screen_mode != "DEATH":
                return None
            ready = (frame.timestamp - self._death_started >= self.config.revive_delay_seconds
                     if self._revive_last_press is None else
                     frame.timestamp - self._revive_last_press >= self.config.revive_retry_seconds
                     and state.screen_mode_frame_id >= self._revive_fresh_from)
            if ready:
                if self._revive_attempts >= self.config.revive_attempts:
                    self._finish(frame, "revive_failed")
                    return None
                payload = dict(self.commands.get("press_y")())
                durations = [v for k, v in payload.items() if k.endswith("_duration")]
                if len(durations) != 1 or type(durations[0]) is not int or durations[0] <= 0:
                    raise ValueError("press_y must be a bounded duration command")
                fps = services["capture"].fps
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError("capture fps must be positive")
                self._revive_fresh_from = (frame.frame_id + math.ceil(durations[0] * fps / 1000)
                                           + self.latency_frames + self.loop_margin_frames)
                self._revive_last_press = frame.timestamp
                self._revive_attempts += 1
                self._log(frame, "revive", attempt=self._revive_attempts)
                return Action(frame.frame_id, frame.timestamp, payload)
            return None
        if self.state == "WAIT_WORLD":
            if self._waiting_after_death:
                self._panel(frame, state, allow_stop=False)
            if frame.timestamp - self._world_started >= self.config.world_return_timeout_seconds:
                self._finish(frame, "revive_failed" if self._waiting_after_death else "left_world")
                return None
            read = state.screen_mode_frame_id
            if read is not None and read > self._world_last_read:
                self._world_last_read = read
                if state.screen_mode == "IN_WORLD":
                    if self._waiting_after_death:
                        self._death_active = False
                        if self._town_death_exhausted:
                            self.town_outcome = "died"
                            assert self._stop_outcome is not None
                            self._finish(frame, self._stop_outcome, self._stop_reason)
                            return None
                    if self._world_seen_since is None:
                        self._world_seen_since = frame.timestamp
                    elif frame.timestamp - self._world_seen_since >= self.config.world_return_seconds:
                        if self._waiting_after_death:
                            self._death_active = False
                            self._progress_at = frame.timestamp
                            if self.deaths > self.config.max_deaths and self._stop_outcome is None:
                                self._stop_outcome = self._stop_reason = "too_many_deaths"
                        if self._stop_outcome is not None:
                            self._enter_town(frame.timestamp)
                        else:
                            self.state = "FARM"
                            self._town_casting = False
                        self._replace("field")
                else:
                    self._world_seen_since = None
            return None
        self._panel(frame, state)
        if self.state == "FARM":
            if self.cinders_end is not None and self.cinders_end >= self.config.cinder_target:
                self.request_stop(frame, "cinder_target")
            elif self.elapsed_seconds >= self.config.time_cap_seconds:
                self.request_stop(frame, "time_cap")
            elif self._progress_at is not None and frame.timestamp - self._progress_at >= self.config.no_progress_seconds:
                self.request_stop(frame, "no_progress")
        if self.state == "TO_TOWN" and not self._town_casting:
            assert self._town_since is not None
            waited = frame.timestamp - self._town_since
            fresh_enemies = all(read is not None and read >= self._fresh_from for read in (
                state.enemy_present_frame_id, state.enemy_nearby_frame_id))
            if fresh_enemies:
                if state.enemy_engaged:
                    self._town_gap_since = None
                elif self._town_gap_since is None:
                    self._town_gap_since = frame.timestamp
            self._town_last_cast = waited >= self.config.town_give_up_seconds
            if self._town_last_cast or (
                    fresh_enemies and self._town_gap_since is not None
                    and frame.timestamp - self._town_gap_since >= self.config.town_gap_seconds):
                self._town_casting = True
                self._town_casts += 1
                self._log(frame, "town_cast", attempt=self._town_casts, seconds=round(waited, 2))
                self._forget_walls("town")
                self._replace("town")
                return None
        if not self._town_casting:
            reads = (state.enemy_present_frame_id, state.enemy_nearby_frame_id)
            if any(read is None or read < self._fresh_from for read in reads):
                return None
            if self.fakes is not None:
                fighting = getattr(getattr(self.child, "mode", None), "value", None) == "fight"
                self.fakes.observe(frame, state, self.child.last_switch_frame_id if fighting else None)
        action = self.child.step(frame, state, services)
        if self._town_casting:
            outcome = self.child.outcome
            if outcome is not None:
                self.town_outcome = outcome
                if outcome != "in_town":
                    self._log(frame, "town_cast_failed", outcome=outcome)
                if outcome == "in_town" or self._town_last_cast:
                    assert self._stop_outcome is not None
                    self._finish(frame, self._stop_outcome, self._stop_reason)
                else:
                    self._town_casting = False
                    self._replace("field")
        else:
            stuck_count = getattr(getattr(self.child, "non_fight", None), "stuck_event_count", 0)
            if stuck_count > self._seen_stuck:
                self._seen_stuck = stuck_count
                self._log(frame, "stuck", count=stuck_count)
            stalls = getattr(getattr(self.child, "counters", None), "stalls", 0)
            if stalls > self._seen_stalls:
                self._seen_stalls = stalls
                if self.router is not None:
                    self.router.save_stuck(frame, "fight")
            outcome = self.child.terminal_status
            if outcome == "left_world":
                self._forget_walls("left_world")
                self._world_wait(frame, False)
            elif outcome == "character_dead":
                if not self._death_active:
                    self._death(frame)
            elif outcome in ("combat_timeouts_exceeded", "stuck_unrecoverable", "travel_timeout"):
                self._log(frame, "restart", outcome=outcome)
                if self.state == "FARM":
                    while self._restarts and frame.timestamp - self._restarts[0] > self.config.restart_window_seconds:
                        self._restarts.popleft()
                    self._restarts.append(frame.timestamp)
                    if len(self._restarts) > self.config.max_restarts:
                        self.request_stop(frame, outcome)
                    else:
                        self._replace("field")
                else:
                    self._replace("field")
            elif outcome is not None:
                self.request_stop(frame, outcome)
        return action
