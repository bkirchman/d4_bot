# Town teleport (WL-2) — `processors/town_teleport.py`, `processors/teleport_transition.py`

**Job:** from the open world, teleport to the favourite town (Temis) and confirm arrival. Config: `configs/town.yaml`. Command: `teleport_favorite`.

**Flow:** START (must be IN_WORLD) → press → `TeleportTransition` WAIT_WORLD → CASTING (leaves IN_WORLD) → LOADING → CONFIRMING (`in_town` read `town_confirm_reads` times) → done. An expected-absence window of `session_max_seconds` is armed at the press.

**Outcomes:** `in_town`, `not_in_town`, `teleport_not_started` (the cast never left the world, for example because a hit cancelled it), `arrival_timeout`.

**TeleportTransition** is shared with the waypoint teleport. It takes an arrival predicate and a read-frame accessor. Its outcomes are `arrived`, `not_arrived`, `cast_interrupted` and `arrival_timeout`, which the town skill translates. Remember that the origin cast (about 3 s) is still IN_WORLD and is not arrival.

**Facts:** the cast takes about 3.2 s and the loading screen is out of world for about 5.5 s.
