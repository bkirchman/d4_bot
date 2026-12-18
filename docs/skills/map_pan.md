# Map pan (MAP-1) — `processors/map_pan.py`, `detectors/map_pan.py`, `map_pan_config.py`

**Job:** with the world map open, move the fixed reticle (about (918,540)) onto a target icon and confirm that the hover card belongs to that target. It never presses A or closes the map. Config: `configs/map_pan.yaml`; detectors `map_pan` (odometry), `map_hover` (card), `map_icons`, `map_legend`.

**Flow:** ZOOM_FAR (saturate zoom-out, then 1 tap in; fight whispers are drawn only at this level) → SELECT target → COARSE pushes (aim at `push_undershoot` 70% of the distance) → ZOOM_NEAR → FINE → ZOOM_BACK to FAR (zooming out re-forms the icon lock) → CONFIRM card. RESCUE_ZOOM and RESCUE_FINE recover when a neighbouring icon grabs the cursor (`wrong_card`).

**Outcomes:** `on_target` (`selected_kind`, `target_position`), `target_lost`, `wrong_card`, `no_progress`, `pan_timeout`, `zoom_failed`, `map_lost`.

**Key mechanics:**
- Zoom is stepped. There are 4 levels out from the opening zoom (ratios 0.30, 0.42, 0.53, 0.62), and the map always opens fully zoomed in. `map_zoom_out` is aim_y +100 and `map_zoom_in` is aim_y −100.
- Stop-and-look (`phase_gate: true`): `map_hover`, `map_icons` and `screen_mode` pause from push start until release + settle. Odometry always runs. The settle gate is `latency_frames + loop_margin_frames + pan/zoom_settle_frames`.
- Push speed ramps from about 450 to 1250 px/s over 1.5 s. Speed is learned online per level (FAR prior 535 px/s), and snap jumps are excluded from the estimate.
- Icons magnetically grab the cursor (radius ≥ 160 px at FAR). Zooming in drops the lock and zooming out re-locks. `fine_card_accept_radius_px` accepts a matching card at NEAR when a magnet holds the cursor.
- Card position depends on card type. The whisper card is up and right of the reticle (x1005-1405, y65-660); a short waypoint card is above it; a tall city card is up and right.

**Simulator:** `tests/map_sim.py`. The slow sim tests are `test_map_pan_skill.py`.
