# Helltide farm — `processors/helltide_farm.py`

Start in an active Helltide. The standalone runner pursues the nearest red or
orange minimap enemy using episodic combat. With no target it keeps walking in
the last pursuit direction; an active stall exclusion sends it away from the
excluded bearing. The usual stuck recovery remains active.
With `routing_enabled`, a stall first tries a way around, and repeated stalls
retrace the walked trail. After a few seconds with no target it walks to
unexplored Helltide floor ([minimap walls](minimap_walls.md)).

**Fake enemies** (`fake_enemies.py`, needs `routing_enabled`): some map icons
read as enemy dots. A target dot within the engage radius that stays within
`match_px` of one map position for `seconds` of fighting, with no target bar
and no cinder gain, is fake. Time adds up across fights; a bar, a cinder gain
or death starts over. The field state then ignores every dot within
`ignore_px` of it: for the run, or for `blocked_seconds` when a map wall is in
between. Losing the map scroll forgets all marks. Marking logs `fake_enemy` and
starts roaming if nothing else is in sight. The stuck folder also gets
`fake_*.jpg`, and `fight_*.jpg` when a fight ends in a stall.

The opt-in panel reader checks the flame and heart icons and reads only the
flame's cinder count. It commits two consecutive cinder reads only when the
second is no smaller and at most `cinder_pair_max_gain` higher. A missing read
does not refresh the last committed count. A read over `cinder_max`, or with
badly grouped commas, is rejected and also breaks the pair; loot labels behind
the count cause such reads. A value more than `cinder_pair_max_gain` above the
committed count needs `cinder_resync_reads` consecutive paired reads, while
drops need only the pair. The icon threshold is 0.65
(measured inside minimum 0.8714, outside maximum 0.4369).

FARM restarts recoverable field failures within a rolling budget. Death enters
REVIVE (Y at checkpoint), then WAIT_WORLD; the sixth death revives before
heading to town. A temporary `left_world` also waits for a stable world and
starts a fresh child. Stops other than `revive_failed` and `left_world` enter
TO_TOWN: keep farming, and cast only once fresh enemy reads show no engaged
enemy for `town_gap_seconds` without a break. A failed cast goes back to farming
and waits for the next gap, without limit. After `town_give_up_seconds` in
TO_TOWN (reviving included) one last cast is made whatever is near, and its
outcome is final. `farm.jsonl` logs `town_cast` and `town_cast_failed`. Child
changes neutralize the stick and gate stale reads. Only deaths use up
`town_attempts`. Once they are exhausted, the bot finishes with `town_outcome`
set to `died` on the first fresh in-world read after revival, without waiting to
resume movement.
Ctrl+C immediately sends one neutral stick and stops without fighting or
teleporting, including during the startup countdown.

Outcomes: `cinder_target`, `time_cap`, `helltide_over` (`ended` or
`left_zone`), `no_progress`, `too_many_deaths`, `revive_failed`, `left_world`,
`stuck_unrecoverable`, `combat_timeouts_exceeded`, `travel_timeout`,
`mounted_at_start`, and `interrupted`. The original outcome is retained after
the town attempt; `town_outcome` records the cast result.

Config is `configs/helltide_farm.yaml`; thresholds marked PLACEHOLDER need live
tuning. `scripts/run_helltide_farm.py` always writes `farm.jsonl`, optionally
records frames, and reports cinders, deaths, and fighting/chasing/walking/stuck
times. It refuses a non-empty run directory.
