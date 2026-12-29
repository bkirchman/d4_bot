# Rule planner and skill results

`SkillResult` is a frozen record containing `skill` (the stage name), `status`,
the original `outcome`, `retryable`, elapsed `seconds`, `start_frame`,
`end_frame`, JSON-safe `facts`, and an `evidence` tuple. Status is `ok`
for the documented success outcomes, `aborted` for `character_dead`,
`left_world`, and `max_wall_seconds`, and `failed` otherwise. Retryability is
false for successes and aborted outcomes, except `left_world` in TRAVEL/CLEAR.
Failures are retryable when the rule planner can continue (TOWN, FAVORS or a
wait), and not retryable for TURN_IN. Unknown outcomes become non-retryable failures with
`{"unmapped": true}` facts.

Facts expose favors, selection details and rejects, or field completion reason
according to the stage. They come from the child, not new detections.
The standalone FARM result exposes cinders_start, cinders_end, deaths, and
town_outcome. Its `cinder_target`, `time_cap`, and `helltide_over` outcomes are
ok; `left_world` and `interrupted` are aborted; other documented farm outcomes
are failures.

`RulePlanner` takes a result and `LoopFacts` and returns a frozen `Decision`.
Its fields are `next_stage`, `stop_reason`, `close_map_and_wait_seconds`,
`seed_bearing`, `count_failure`, `count_pin_lost`, `reset_pin_lost`,
`cycle_complete`, `count_turnin`, `reset_town_attempts`, `unread_retry`, and
`resume_stage`. World-return decisions use the same facts and decision shape.
The loop owns actions, waits, freshness, counters, and transition logging.
The runner accepts only `planner: rule` and writes decisions to `planner.jsonl`.

For a SELECT survey, `choose_whisper` returns a `WhisperChoice`: the rule planner
chooses the first accepted index, or chooses none if there are no accepts. A
planner may instead return `None` to defer its choice. Survey results contain
JSON-safe candidates and, when available, the indexed image path in evidence.

When adding an outcome, update the corresponding stage in `OUTCOMES`, its skill
note, and planner decisions and tests as needed. The AST drift guard scans the
loop's processor modules and recovery for literal outcomes.