# Minimap walls

`minimap_walls.py` reads walls from the minimap, finds a way around them and measures map scroll.
It is called on demand. Only the Helltide runner steers with it, through `WallRouter`. Offsets are
minimap pixels from the player, north up, y down, like `DotBlob`.

- `read_walls(frame, config)` -> `WallMap`: Otsu on the median-blurred green channel; darker is
  wall. Dots, the arrow and near-black icon outlines count as floor.
- `readable` is False when the split explains less than `clarity_min` of the brightness variation,
  or the walls are so ragged that `edge_share` exceeds `wall_edge_max`. The share is measured before
  icon outlines are cut out, because live frames are sharper than recorded JPEGs and the cut then
  punches holes in dim terrain. Callers must then keep today's straight-line behaviour.
- `find_route(wall_map, goal, config, extra_blocked)` -> `Route` or None: 8-connected, no corner
  cutting, walls inflated by `wall_margin_px`. `extra_blocked` circles (dx, dy, radius) override
  the free area around the player.
- `straight_line_clear(wall_map, goal, config)`.
- `minimap_shift(previous, current, config)` -> (dx, dy, confidence) of the map content (the
  player moves the opposite way). Eight green-channel patches are template-matched and vote, because
  the screen-fixed overlay (red hatch on unwalkable ground) reads as "no movement". Confidence is
  the share of patches within `shift_agree_px` of the median; under `shift_min_patches` matches
  gives (0, 0, 0). Shifts beyond `shift_search_px` can't be measured.

Settings: `configs/minimap_walls.yaml`. Scoring: `python scripts/diag_minimap_walls.py <recording>...`
writes `frames/_logs/walls/`.

## Routing - `wall_router.py`

Pursuit stays straight until a stall, or until the line crosses a learned spot. `PursueMode(router=...)`
then adds three spots across the push and routes to the nearest-by-route of 5 target dots, instead of
the recovery rung. With no route, recovery and bearing exclusion run as before. A stall on a route
replans; `route_max_stalls` excludes the goal bearing. A stalled fight routes only if its dot is
behind a wall. While routing, combat needs a target bar, LOW health or a clear line to a near dot.

One router lasts the whole run. Only the spots of the newest `max_spot_stalls` stalls are kept;
if they block every route, only the newest stall's spots are used. Spots scroll with the map and
expire by age and distance. Everything remembered clears on death, town, `left_world` or
`lost_scroll_reads` bad scroll samples in a row (single bad ones are skipped); teleports rely on
those clears, since scroll confidence alone cannot detect them. A dot inside the stop radius counts
as reached only with a clear straight line. A route whose dot vanishes ends if at most
`detour_min_px` is left; otherwise it keeps the goal, following the last route's points while the
goal is off the minimap.

- **Trail**: while in the world, a point every `trail_spacing_px` walked, `trail_max_points` kept.
- **Escape**: `escape_after_stalls` stalls within `escape_window_seconds` and `escape_radius_px`
  retrace the trail, ignoring walls and spots. A fight only pauses it (and its clock). Ends
  `escaped` (`escape_distance_px` from the trap, or trail used up) or `escape_failed`
  (`escape_max_stalls`, `escape_max_seconds`; then none for `escape_retry_seconds`). A shorter trail
  than `escape_min_trail_points` leaves ordinary recovery in charge.
- **Trap zone**: after an escape the spot is a `trap_radius_px` wall for `trap_seconds`; dots whose
  straight line crosses it are skipped. Ignored while the player is inside it.

Settings are under `router`; events are `wall_spot`, `route_start`, `route_end`, `escape_start`,
`escape_end`. Recorded runs save up to `max_route_images` minimap PNGs in `<record-dir>/minimap/`.
Every run saves full frames in `<record-dir>/stuck/`: stalls at most every `stuck_image_seconds`
and each escape start, `max_stuck_images` in all.

## Roaming

With `keep_walking` and `roam_enabled`, after `roam_after_seconds` with no target and no route or
escape, the router walks to unexplored floor. Any target ends it at once.

- `reachable_floor(wall_map, config, extra_blocked)` gives the floor the player can walk to and its
  distance along the floor. Spots and trap zones are blocked.
- `pale_floor(frame, wall_map, config)` marks ground outside the Helltide, off limits to goal and
  path: red minus green below `roam_floor_ratio` times the median within `roam_floor_radius_px`.
  Pale patches under `roam_pale_min_area` px that don't touch the minimap edge are map icons.
- Goal: the farthest floor within `roam_border_px` of the minimap edge, else the farthest floor,
  skipping `roam_trail_skip_px` around the trail. With nothing left, the floor farthest from the
  trail. It is reached within `roam_reach_px`; then the next one is picked.
- A stall learns a spot and replans; after `route_max_stalls`, or `route_max_seconds`, the goal is
  given up and avoided for `spot_ttl_seconds`. An unreadable map keeps the last direction.

Events are `roam_start` (goal, length, border) and `roam_end` (reason, seconds).

## Limits

- Walls within `player_radius_px` (14) of the player are hidden by the arrow.
- Thin ledge lines are missed (`helltide_run_02` frame 12355, straight south).
- An icon drawn over a wall can leave a floor patch there.
- On an unseen ledge a route only steps around the learned spots (about 15 px) and may hit it again.
- The Helltide's redness is uneven in places (`helltide_run_02` frame 3001: 17% of reachable floor
  reads as pale).
