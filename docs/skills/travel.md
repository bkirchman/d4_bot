# Travel to pin (NAV-1/2, M2) — `processors/travel.py`, `processors/navigation.py`

**Job:** walk to the map pin by following the on-screen green nav guide, fighting red enemies on the way. Config: `configs/travel.yaml`, `configs/navigation.yaml`; detectors `nav_arrow` (YOLO, threshold about 0.25), `minimap_pin`, `minimap_motion`, `minimap_enemy_dots`.

**TravelProcessor** is an arbiter over a non-fight mode (NavigationProcessor here, PursueMode in CLEAR) and an episodic CombatProcessor. Its modes are STARTING, NAVIGATE, FIGHT and TERMINAL. A fight may start after `min_navigate_dwell_ticks` in NAVIGATE, and not again until `reengage_cooldown_ticks` after the last episode. The non-fight mode is suspended during fights.

**NavigationProcessor:** steers by the nav guide arrows, with pin homing on the minimap pin when it's near. A stuck monitor watches minimap motion outside the pre-effect window, and a recovery ladder handles walls (reverse, re-approach offsets, interact presses).

**Outcomes (`terminal_status`):** `arrived`, `guide_lost` (the guide vanished with no pin, which is a failure and not arrival), `pin_not_reached`, `stuck_unrecoverable`, `travel_timeout`, `combat_timeouts_exceeded`, `mounted_at_start`, `whisper_complete` (when `stop_on_whisper_complete` is set, as in the loop).

**Facts:** the minimap is fixed at about (1610,51), 292×210, and doesn't rotate. The character renders at about (954,447). Wall contact gives interleaved motion (about 67% not moving), not a clean stop. Planned: mounted travel (ride through orange enemies, dismount for red objective dots).
