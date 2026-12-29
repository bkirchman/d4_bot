# Waypoint teleport (WL-5B) — `processors/waypoint_teleport.py`, `processors/whisper_travel.py`

**Job:** after a whisper is selected, pan to the nearest waypoint or city icon, press A Travel, accept the Teleport Confirmation dialog, ride out the transition, and check for the pin on arrival. Config: the `waypoint_teleport:` section of `configs/whisper_select.yaml`; detectors `teleport_dialog`, `map_hover`, `minimap_pin`.

**Flow:** pan (MapPanSkill, target kind `waypoint` or `city`, back to FAR) → card (2 fresh waypoint card reads; titles aren't required) → A → dialog (`teleport_dialog` present) → A accept → `TeleportTransition` (the map closes by itself) → pin check (`minimap_pin` within `pin_timeout_seconds`).

**Outcomes:** `ready_to_travel` (arrived with a pin), `arrived_no_pin`, `walk`, `pan_failed`, `card_timeout`, `dialog_not_seen`, `dialog_not_confirmed`, `dialog_cancelled`, `dialog_not_cancelled` (for the `stop_after_dialog` test mode), and transition failures. As the SELECT child, `WhisperToWaypoint` can also end `map_close_timeout`.

**WhisperToWaypoint** (`whisper_travel.py`) is the SELECT stage child. It runs WhisperSelectSkill and then this skill. If select chose `travel_mode: walk`, it presses B to close the map and returns `walk` (or `map_close_timeout`). It exposes `seed_bearing`, which is the whisper position minus the travel point (or the player, when walking) in FAR px; CLEAR uses it when there's no pin.

With a planner it first surveys, waits without input for a choice while maintaining expected absence, and selects the chosen candidate. The select child retains the survey's visit and reject history. Without a planner the original direct selection remains available.

**Facts:** the origin cast (about 3 s) is still IN_WORLD, and arrival comes about 7 s after accept. Known item: the pick sometimes misses a closer city waypoint whose icon is occluded by the whisper's highlight ring.
