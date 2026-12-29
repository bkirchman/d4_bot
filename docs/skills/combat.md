# Combat (M1, PALADIN-1/2) — `processors/combat.py`, `combat/loadout.py`, `combat/config.py`

**Job:** fight what's in reach, then report. In the loop it runs episodically inside TravelProcessor. Config: `configs/combat.yaml`, loadout `configs/loadouts/paladin_melee.yaml`; detectors `target_bar_presence`, `target_bar_fill`, `minimap_enemy_dots`, `health_globe`, `screen_mode`.

**States:** START (opener, then wait `opener_settle_seconds`) → IDLE → ATTACKING → KILL_VERIFY (`latency_frames + kill_verify_extra_ticks`) → IDLE or TERMINAL.

**Loot stars:** legendary drops are orange stars on the minimap, and pieces of a partly covered star look like enemy dots. A band's optional `loot_icon` (orange only) finds stars by area and mean hue and drops every same-band component within `fragment_radius_px`, counted in `loot_ignored`. An orange enemy that close to a star is ignored too.

**Attacking:** aim the stick at the nearest dot cluster (re-aim when the bearing changes by ≥ `aim_threshold_degrees`), hold the primary attack (sustain), and cast the loadout's timed rotation. Paladin melee reach is 25 minimap px.

**Stalls (break off, then ignore new fights for `stall_ignore_seconds` unless health is LOW):**
- bar stall: target bar fill hasn't changed by `stall_min_change_px` in `stall_window_seconds`
- far-dot stall: no bar, nearest dot ≥ `far_dot_px` for `far_stall_window_seconds`
- static stall: no bar, cluster distance and count unchanged for `static_stall_window_seconds`

**Outcomes:** `combat_clear` (idle for `idle_clear_seconds`), `combat_timeout` (one engagement longer than `engagement_timeout_seconds`), `max_engagements`, plus survival outcomes (`character_dead`, `left_world`). In episodic mode an episode result is reported to the arbiter instead of ending the run.

**Survival** (`survival.py`, shared): it drinks a potion on `health_low` (with a cooldown) and returns `character_dead` or `left_world` (out of world for more than `left_world_seconds` (3 s) without an expected absence).

**Sustain:** A is Clash. The timed Clash is skipped while an interact prompt shows, so the bot doesn't accidentally interact.
