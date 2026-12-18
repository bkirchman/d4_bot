# Architecture (current as of 2026-12-15)

d4_bot plays Diablo IV on an Xbox Series X. Frames come from a capture card through OpenCV, and controller input goes over UDP to an Arduino controller emulator (firmware v2.1). It is built on `bot_framework`, a sibling repo installed in editable mode.

## Layers
1. **Capture and output** (framework): `AVerMediaCapture`, `ReplayCapture`, `UDPXboxOutput`, `BotLoop`.
2. **Detectors** (`src/d4_bot/detectors/`, configs in `configs/detectors/*.yaml`): each one reads one ROI or signal and runs at its own cadence. `cadence.py` schedules them. `phase_gate.py` pauses chosen detectors while the map is moving (stop-and-look).
3. **GameState** (`state.py`): one typed snapshot per tick. Every detector field has a matching `*_frame_id`, which is the frame it was computed from. `StateDiff` derives edges such as `enemy_appeared` or `death_entered`. Readers never call detectors directly.
4. **Skills** (`src/d4_bot/processors/`): small state machines, one per job (see `skills/`).
5. **Orchestrator**: `WhisperLoop` runs one skill at a time through TOWN, FAVORS, TURN_IN, SELECT, TRAVEL, CLEAR.
6. **Runners** (`scripts/run_*.py`): wire config, capture, detectors, recorder and one skill or the loop. Each runner has supervised stop points and `--record`.

## The skill pattern (follow it for new skills)
- `step(frame, state, services) -> Action | None`. A skill never sleeps or blocks; `BotLoop` owns time.
- Terminal result: discrete skills set `.outcome: str | None`. Field processors (TRAVEL, CLEAR) expose `.terminal_status`. The loop reads whichever one applies. Every outcome string a skill can produce is listed in its note.
- Freshness gate: after any input, set `fresh_from = frame.frame_id + latency_frames + loop_margin_frames`, and conclude nothing from a detector read whose `*_frame_id < fresh_from`. Count only distinct reads, where the read frame id increased. This is how the capture lag is honoured.
- Leaving the world on purpose (map, teleport, loading): call `survival.expect_absence_until(t)` before the press and `survival.clear_expected_absence()` after. Otherwise the survival reflex ends the run with `left_world` after `left_world_seconds` (3 s).
- Records and logs: a skill keeps a `record` dict of facts for the loop, and writes JSON lines (`{"event": ..., "frame_id": ...}`) to an injected `log_stream`.
- Every skill's terminal outcome is wrapped in a `SkillResult` (`skill_result.py`: skill, status ok/failed/aborted, outcome, retryable, facts). `WhisperLoop` asks a `Planner` (`planner.py`, today `RulePlanner`) for the next stage and only applies the `Decision`. A new outcome must be added to `OUTCOMES`, or the drift-guard test fails. See `skills/planner.md`.

## Timing (hard rule)
Capture runs `latency_frames` behind real time (6 at 60 fps, declared only in `configs/hardware.yaml`, read at runtime from the capture). Never write the literal into logic. A duration command's effect ends at issue + duration + latency. `loop_margin_frames` (3) covers processing age. Frame ids count loop iterations, not 60 fps capture frames; the loop runs 13 to 40 fps depending on which detectors are active.

## Controller
All commands are single, self-releasing packets (`button_N_duration`, `hat_duration`, `move_duration`, `aim_*`, `trigger_duration`). Game code uses semantic names from `configs/buttons.yaml` (`press_a`, `press_b`, `mount_horse`, `map_zoom_out`, `map_pin_location`, `teleport_favorite`). Button indices never appear in code.

## Config
YAML only, loaded with `load_layered_config` plus a typed `*_config.py` dataclass per skill that validates at load time. Pixel coordinates belong in `configs/rois.yaml` or a detector config. Thresholds, durations and tick counts are config values. `PLACEHOLDER` marks values that haven't been tuned live yet. Season-specific data lives in `configs/seasons/`, and text vocabularies live in `configs/vocab/`.

## Framework import surface (what d4_bot actually uses)
- `framework.interfaces`: `Action`, `StampedFrame`, `FrameProcessor`, `CaptureSource`, `OutputDevice`
- `framework.loop`: `BotLoop`. `framework.temporal`: `FrameHistory`
- `framework.contrib.hardware`: `AVerMediaCapture`, `ReplayCapture`, `UDPXboxOutput`
- `framework.contrib.content_loops`: `CommandRegistry`
- `framework.contrib.config`: `load_layered_config`. `framework.contrib.recording`: `FrameRecorder`
- `framework.contrib.detection`: `DebouncedFlag` (and Color/Template match detectors)
- `framework.contrib.ml`: `YoloDetector`. `framework.contrib.text`: `TextReader`, `TextEngine`, `ReadStatus`

Anything else needs a framework change first. Read the framework source for signatures; don't rely on memory. Game knowledge (ROIs, thresholds, D4 names) never goes into `bot_framework`.

## Execution model
Single-threaded `BotLoop` tick: capture, record, process, execute. Processors and detectors use no threads, asyncio, timers or sleeps. The only exemption is `FrameRecorder`'s writer thread in the framework.

## Tests
- `pytest` runs the default suite, which skips `@pytest.mark.slow` recorded-frame replays (over 3 s each). Run everything with `-m "slow or not slow"`.
- Many tests replay recorded frames from `frames/` (not in git); they skip when the frames are missing.
- `tests/map_sim.py` simulates the world map for map pan and select tests.
- Tests that need OCR require `easyocr`.
