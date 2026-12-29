# Minimap walls

`minimap_walls.py` reads walls from the minimap, finds a way around them and measures map scroll.
It is called on demand (planned: after a stall). Nothing steers with it yet. Offsets are minimap
pixels from the player, north up, y down, like `DotBlob`.

- `read_walls(frame, config)` -> `WallMap`: Otsu on the median-blurred green channel; darker is
  wall. Dots, the arrow and near-black icon outlines count as floor.
- `readable` is False when the split explains less than `clarity_min` of the brightness variation,
  or the walls are so ragged that outline pixels exceed `wall_edge_max`. Callers must then keep
  today's straight-line behaviour.
- `find_route(wall_map, goal, config, extra_blocked)` -> `Route` or None: 8-connected, no corner
  cutting, walls inflated by `wall_margin_px`. `extra_blocked` circles (dx, dy, radius) override
  the free area around the player.
- `straight_line_clear(wall_map, goal, config)`.
- `minimap_shift(previous, current, config)` -> (dx, dy, confidence) of the map content (the
  player moves the opposite way). It matches edges because the screen overlay does not scroll.

Settings: `configs/minimap_walls.yaml`. Scoring: `python scripts/diag_minimap_walls.py <recording>...`
writes `frames/_logs/walls/`.

## Limits

- Walls within `player_radius_px` (14) of the player are hidden by the arrow.
- Thin ledge lines are missed (`helltide_run_02` frame 12355, straight south).
- An icon drawn over a wall can leave a floor patch there.
