# Read favors (WL-1) — `processors/map_favors.py`

**Job:** open the map, read the Grim Favors count, and close the map (or keep it open below a threshold). Config: `configs/map.yaml`; detector: `configs/detectors/grim_favors.yaml`.

**Flow:** START → OPENING (`press_back`, wait for committed MAP) → READ (`favors_reads_required` agreeing reads from distinct frames) → CLOSING (`press_b`, unless the count is below `keep_open_below`; the loop passes 10 so the map stays open for SELECT) → TERMINAL.

**Outcomes:** `favors_read` (`.favors` is set), `favors_unreadable`, `map_open_timeout`, `map_close_timeout`.

**Notes:** the expected-absence window is armed for `session_max_seconds`. If the map is already open at start, it reads without pressing.
