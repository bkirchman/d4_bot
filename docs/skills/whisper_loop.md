# Whisper loop (WL-6) — `processors/whisper_loop.py`

**Job:** farm Cull whispers unattended. Run with `scripts/run_whisper_loop.py`; config is `configs/whisper_loop.yaml`, plus the CLEAR keys in `configs/clear.yaml`.

## Stages
`TOWN → FAVORS → (TURN_IN if favors ≥ 10 → FAVORS) → SELECT → TRAVEL → CLEAR → TOWN`. A runner-built factory creates each stage's child skill fresh on every entry (see `run_whisper_loop.py`). The loop sends a neutral stick on each transition and waits for fresh frames before stepping the child.

`RulePlanner` makes these decisions using `SkillResult` and `LoopFacts`; see `planner.md` for the contract.

| From | Child outcome | Goes to |
|---|---|---|
| TOWN | `in_town` | FAVORS |
| TOWN | other (2nd time) | STOP `town_unreachable` |
| FAVORS | `favors_read` | TURN_IN if ≥ 10, else SELECT |
| TURN_IN | `turnin_done` | FAVORS |
| TURN_IN | other | STOP `turnin_failed` |
| SELECT | `ready_to_travel`, `walk` | TRAVEL |
| SELECT | `arrived_no_pin` | TOWN, counted as pin-lost (or CLEAR with a seed bearing if `seed_walk_enabled` and not `pin_lost_restart`) |
| SELECT | `no_whisper_found` | close map, wait `no_whisper_wait_seconds`, FAVORS (not a failure). If every reject was an unreadable expiry, it waits `unread_retry_seconds` instead, up to 3 times. |
| SELECT | other failure | close map, wait `select_failure_wait_seconds`, FAVORS (counts as a failure) |
| TRAVEL | `arrived` | CLEAR |
| TRAVEL | `guide_lost`, `pin_not_reached` | TOWN, counted as pin-lost |
| TRAVEL/CLEAR | `whisper_complete` | TOWN; the cycle counts; failures reset |
| any | `character_dead` | STOP |
| TRAVEL/CLEAR | `left_world` | wait for world return (below) |
| any | other | TOWN, counted as a failure |

## Caps and streaks
`max_cycles`, `max_wall_seconds`, and `max_consecutive_failures` (STOP `max_consecutive_failures`). Pin loss has its own streak, `max_consecutive_pin_lost` (STOP `pin_lost_repeated`), and doesn't count as a failure. `max_town_attempts`, `max_unread_retries`, and `turnin_favors` configure the existing town, unread-expiry, and turn-in thresholds. `planner` must be `rule`.

## Completion
`WhisperCompletion` (`whisper_completion.py`) declares a whisper complete when the "WHISPER SILENCED" banner reads true `silenced_confirm_reads` times in a row, or when the objective tracker reads done = total twice. A fresh incomplete tracker (done < total within `objective_fresh_seconds`) vetoes the banner, because unrelated events also show it. The reason is logged as `banner`, `tracker` or `banner_tracker`.

## Left world during TRAVEL or CLEAR
The loop waits until IN_WORLD has held for `world_return_seconds` (timeout `world_return_timeout_seconds` gives STOP `left_world`). If the tracker was fresh and incomplete before leaving, it restarts the same stage (at most `max_resumes_per_cycle` per cycle). Otherwise it goes to TOWN, counted as a failure unless the cycle was already silenced.

## Logs
JSON lines per transition (`cycle`, `from`, `to`, `child_outcome`, `favors`, `elapsed_s`, streaks), plus `select_end`, `wait_world`, `world_return`, `resume_after_world_return` and `unread_retry`. Planner decisions go to `planner.jsonl`.

## Known issues
- While a run is going, opening the map by hand for 3 s or more trips `left_world`.
