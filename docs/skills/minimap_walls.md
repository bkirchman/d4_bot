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
if they block every route, only the newest stall's spots are used. Spots scroll with the map, expire by age and distance, and clear on
death, town, `left_world` or `lost_scroll_reads` bad scroll samples in a row (single bad ones are
skipped). A dot inside the stop radius counts as reached only with a clear straight line. Teleports
rely on those clears: scroll confidence alone cannot detect them. Settings are under `router`;
events are `wall_spot`, `route_start`, `route_end`. Recorded runs also save up to
`max_route_images` minimap PNGs, one per route start, in `<record-dir>/minimap/`.

## Limits

- Walls within `player_radius_px` (14) of the player are hidden by the arrow.
- Thin ledge lines are missed (`helltide_run_02` frame 12355, straight south).
- An icon drawn over a wall can leave a floor patch there.
- On an unseen ledge a route only steps around the learned spots (about 15 px) and may hit it again.
