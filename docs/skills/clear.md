# Clear (WL-3) — `processors/clear.py`, `processors/pursue.py`, `processors/whisper_completion.py`

**Job:** at the whisper area, hunt red objective enemies until the whisper completes. Config: `configs/clear.yaml` (it has its own `travel:` block and `navigation_overrides`).

**Composition:** `ClearProcessor` → `TravelProcessor(non_fight=PursueMode, combat=CombatProcessor)`. PursueMode steers toward the nearest targetable red-dot cluster on the minimap and stops inside `pursue_stop_radius_px` (30, which is below the dots detector's 40 px engage radius, so combat takes over).

**Stall handling:** when a cluster stalls (no damage, or the bot is stuck on a wall), its bearing is excluded for `stall_exclusion_seconds` within ±`stall_exclusion_degrees`, up to `max_wall_exclusions`. Recovery uses the navigation overrides (re-approach offsets ±60°/±120°).

**Seed walk (opt-in, `seed_walk_enabled: false`):** if the bot arrives with no pin, it walks the select's `seed_bearing` for up to `seed_walk_max_seconds` until red is seen.

**Outcomes:** `whisper_complete` (see completion in `whisper_loop.md`), `no_targets` (no red seen for `respawn_wait_seconds` while navigating), and the TravelProcessor statuses.

**Facts:** every red dot seen counts toward a Cull, whether or not it's inside the whisper area. DOTS-1 rejects red terrain (in Helltide) that would otherwise read as dots.
