# FEATURE_SPECS.md — d4_bot

**Status:** Implementation authority. Copilot builds from these specs — not from tutorials, not from memory, not from game_bot source.
**Scope:** Everything needed through the navigation milestone (BUILD_PLAN.md Phases 0–4), plus the framework gaps that must land in `bot_framework` first. Combat and later features are listed as deferred stubs only.
**Reading rule:** Where this document cites a framework class signature, that citation is the spec. If framework source on main disagrees at implementation time, framework source wins and this document gets corrected — never silently adapted around.

**Feature ID scheme:** `FG-*` framework gaps (built in `bot_framework`), `F-CFG-*` configuration, `F-CAP-*` capture, `F-CTL-*` controller, `F-DET-*` detection, `F-GS-*` game state, `F-NAV-*` navigation, `F-FLOW-*` flow/entry points, `F-DIAG-*` diagnostics. Complexity: **L**ow / **M**edium / **H**igh (Copilot risk, not lines of code).

---

## 0. Framework Surface Reference (import contract)

All `d4_bot` code imports from exactly this surface. Anything else is a violation.

| Import | Provides |
|---|---|
| `from framework.interfaces import CaptureSource, OutputDevice, FrameProcessor, StampedFrame, Action` | Core ABCs and data types. `StampedFrame(frame_id: int, timestamp: float, frame: np.ndarray, metadata: dict)`. `Action(frame_id: int, timestamp: float, payload: Any)`. `FrameProcessor.process(frame: StampedFrame, services: ProcessorServices) -> Action | None` — `services` bundles the per-tick collaborators the processor needs (frame history, <fill from framework/interfaces.py: e.g. command registry access, capture metadata, whatever else the dataclass carries>). Read the dataclass in framework/interfaces.py for the exact field list; that source is the spec of record for this signature. |
| `from framework.loop import BotLoop` | `BotLoop(capture, output, processor, history)`; methods `start()`, `step()`, `stop()`. Synchronous: capture → record → process → execute → re-record. |
| `from framework.temporal import FrameHistory, TemporalAligner` | `FrameHistory(capacity: int)`; rolling `(StampedFrame, Action | None)` pairs, queryable by `frame_id` and timestamp. |
| `from framework.contrib.hardware import AVerMediaCapture, CaptureDeviceInfo, list_capture_devices, UDPXboxOutput, ReplayCapture` | Capture sources, device enumeration and controller output. `AVerMediaCapture(device_index=None, *, device_name=None, ..., fps_check_frames=60, min_fps_fraction=0.9)`; exactly one selector is required. `UDPXboxOutput(udp_ip, udp_port, response_port, response_mode, debug_mode)`. |
| `from framework.contrib.detection import ColorMatchDetector, TemplateMatchDetector` | Existing detectors. |
| `from framework.contrib.content_loops import ContentLoopProcessor, CommandRegistry, DetectorRegistry, load_loops_from_file` | YAML loop machinery. |
| `from framework.contrib.ml import YoloDetector, Detection` | **New — FG-1.** |
| `from framework.contrib.detection import RoiMotionDetector` | **New — FG-2.** |
| `from framework.contrib.recording import FrameRecorder` | **New — FG-3.** |
| `from framework.contrib.config import load_layered_config` | **New — FG-4.** |

---
**Signature history:** `process(frame, history)` → `process(frame, services)` per ADR-<NNN>. Any older doc reference to a `history` parameter is stale and must be corrected in place when found.

## 1. Framework Gaps (build these in `bot_framework` first)

These are mechanisms, not game knowledge. Litmus test passed for each: "works unchanged for Halo."

### FG-1 — YoloDetector (`framework/contrib/ml/`)

- **Purpose:** Game-agnostic YOLO inference wrapper that consumes StampedFrames at a declared cadence and returns typed detections.
- **Layer:** framework contrib, behind the `[ml]` optional extra (adds `ultralytics` + torch deps; core stays stdlib+numpy).
- **Origin:** New (replaces game_bot's NavIconDetector *mechanism*; the model itself is carried data).
- **Surface (spec):**
  - `Detection` dataclass: `class_name: str`, `confidence: float`, `bbox: tuple[int, int, int, int]` (x, y, w, h in source-frame pixels), `frame_id: int`.
  - `YoloDetector(weights_path: str | Path, class_map: dict[int, str], confidence_threshold: float, cadence: int = 1, roi: tuple[int, int, int, int] | None = None, device: str = "cuda")`.
  - `update(frame: StampedFrame) -> list[Detection]` — runs inference only when `frame.frame_id % cadence == 0`; on off-ticks returns the cached last result unchanged (whose `frame_id` fields still carry the *origin* frame, which is how consumers measure staleness).
  - `last_result: list[Detection]` and `last_inference_frame_id: int | None` properties.
- **Inputs:** StampedFrame (1920×1080 BGR ndarray); optional ROI crops before inference; bbox output is mapped back to full-frame coordinates when an ROI is used.
- **Outputs:** `list[Detection]`. No side effects beyond internal cache.
- **Dependencies:** ultralytics YOLO load/predict; numpy. No framework-core changes.
- **Do-NOT guardrails:** No D4 class names, paths, or thresholds as defaults. No threading. No drawing/visualization inside the class. No per-call model reload.
- **Complexity:** M.
- **Acceptance (replay-testable):** Given a directory of recorded frames containing the nav guide and the carried-forward weights, a harness script prints ≥1 detection with correct class name on frames where the guide is visible, 0 on frames where it isn't, and demonstrates cadence (inference count = frame count / cadence).

### FG-2 — RoiMotionDetector (`framework/contrib/detection/`)

- **Purpose:** Answers "is this region of the screen changing?" via frame differencing on a named ROI, with hysteresis — the generic mechanism behind minimap-based stuck detection (ADR-009).
- **Layer:** framework contrib (sibling of ColorMatchDetector).
- **Origin:** Redesigned from game_bot's frame-freshness/differencing ideas; hot-path-safe this time (the old freshness check throttled the loop to 7 fps and was removed — see Key Learnings; this detector must be O(ROI size) with no full-frame work).
- **Surface (spec):**
  - `RoiMotionDetector(roi: tuple[int, int, int, int], diff_threshold: int, changed_fraction: float, hysteresis_ticks: int)`.
  - `update(frame: StampedFrame) -> bool` — grayscale absdiff of the ROI vs. the previous ROI crop; "raw motion" when the fraction of pixels with diff > `diff_threshold` exceeds `changed_fraction`; the returned boolean only flips state after `hysteresis_ticks` consecutive raw readings agree (debounce both directions).
  - `raw_motion: bool` property (undebounced, for the tuner diagnostic).
- **Inputs:** consecutive StampedFrames; ROI in full-frame pixel coords.
- **Outputs:** debounced boolean; stores previous ROI crop internally (ROI-sized copy only — never the full frame).
- **Dependencies:** numpy only (absdiff and thresholding in numpy; no OpenCV needed).
- **Do-NOT guardrails:** No full-frame differencing. No storing full frames. No adaptive/learned thresholds. First call (no previous crop) returns False.
- **Complexity:** L.
- **Acceptance (replay-testable):** Against a recorded sequence of walking-then-standing, the detector's debounced output transitions True→False within `hysteresis_ticks` + a small margin of the visible stop, with zero flicker during either steady state.

### FG-3 — FrameRecorder (`framework/contrib/recording/`)

- **Purpose:** Dump frames and an action log to disk during live runs so datasets are a byproduct of normal sessions (ADR-012).
- **Layer:** framework contrib.
- **Origin:** New.
- **Surface (spec):**
  - `FrameRecorder(output_dir: str | Path, every_n: int = 1, jpeg_quality: int = 90)`.
  - `record(frame: StampedFrame, action: Action | None) -> None` — writes `frame_{frame_id:08d}.jpg` for every `every_n`-th frame and appends one line per call to `actions.jsonl` (`frame_id`, `timestamp`, action payload or null).
  - `close() -> None` — flushes the log.
  - Output layout must be directly consumable by `ReplayCapture` (same directory convention it already reads).
- **Inputs:** every tick's (frame, action) pair. Two sanctioned call sites: a capture-only harness loop (`scripts/record_dataset.py`, Phase 1 — no BotLoop involved), or an entry script that steps `BotLoop` manually and records the newest (frame, action) pair from `FrameHistory` after each step (`run_nav.py --record`, Phase 4a). `BotLoop` itself is never modified to know about recording.
- **Outputs:** JPEG files + `actions.jsonl` on disk.
- **Do-NOT guardrails:** No threading, no video encoding, no compression queues — if JPEG writes are too slow at 60 fps, the knob is `every_n`, not architecture. Never enabled by default.
- **Complexity:** L.
- **Acceptance (live-only):** A 30-second live run with recording enabled sustains ≥ 45 loop FPS and produces a directory that `ReplayCapture` can replay end-to-end without error.

### FG-4 — load_layered_config (`framework/contrib/config/`)

- **Purpose:** Load a base YAML config directory with a season/variant overrides file merged on top (overrides win), so seasonal churn is data, not code (ADR-013).
- **Layer:** framework contrib (generic: any game with content patches needs this).
- **Origin:** New.
- **Surface (spec):**
  - `load_layered_config(base_path: str | Path, overrides_path: str | Path | None = None) -> dict` — deep-merge: override scalars replace, override dicts merge recursively, override lists replace wholesale.
  - Raises on missing base file; missing overrides file is not an error (returns base).
- **Do-NOT guardrails:** No schema validation here (loaders in d4_bot validate their own schemas). No environment-variable magic. No caching.
- **Complexity:** L.
- **Acceptance (offline unit test):** A pytest covering scalar override, nested-dict merge, list replacement, and the no-overrides path.

### FG-6 — Capture device selection by name + achieved-fps check (`bot_framework`)

- **Purpose:** ADR-026. Identify the capture device by name, never by unstable index; refuse to run at a degraded delivered frame rate.
- **Layer:** `framework/contrib/hardware/avermedia.py`, plus a public helper `list_capture_devices(backend: str) -> list[CaptureDeviceInfo]` in `framework/contrib/hardware/`.
- **Surface (spec):**
  - `CaptureDeviceInfo` frozen dataclass: `index: int`, `name: str`, `path: str | None`, `backend: str`.
  - `AVerMediaCapture(device_index: int | None = None, *, device_name: str | None = None, ..., fps_check_frames: int = 60, min_fps_fraction: float = 0.9)`. Exactly one of `device_index` / `device_name`.
  - Properties: `device_name_resolved: str`, `device_path: str | None`, `device_index_resolved: int`, `achieved_fps: float`.
- **Behavior:**
  - Name match: case-insensitive substring against enumerated names for the backend being opened. 0 or >1 matches → `RuntimeError` listing all devices. Re-resolve on MSMF → DSHOW fallback.
  - Use the index exactly as `cv2_enumerate_cameras` reports it. Read the library source before writing the open call: it may encode the backend into the index (e.g. 700 + n for DSHOW). Pass it to `cv2.VideoCapture` the way the library documents.
  - fps check runs once, after ADR-022 warm-up, inside the constructor. Measured as `(fps_check_frames - 1) / elapsed` across consecutive blocking reads. Below `min_fps_fraction × fps` → `RuntimeError` stating configured vs achieved fps and the resolved device name.
  - The frames consumed by the fps check are discarded; `frame_id` numbering still starts at 0 for the caller.
- **Dependency:** `cv2_enumerate_cameras` added to the `hardware` extra with marker `sys_platform == "win32"`. Import lazily, only when `device_name` is used; on import failure raise naming the package and the `python -m pip` install command.
- **Do-NOT guardrails:** no index fallback on name miss; no game knowledge (no ROI, template, or game name); no threads; no change to warm-up semantics or `latency_frames`.
- **Complexity:** M.
- **Acceptance (offline, pytest with fake cv2 + fake enumerator):** single match opens the right index; zero and two matches raise listing devices; both/neither selector raises; MSMF→DSHOW fallback re-resolves; fps check passes at 60, raises at 27; frame_id starts at 0 after the check.
- **Acceptance (live):** with webcam, Cam Link, GC573 and OBS Virtual Camera all present, `device_name="GC573"` opens the GC573 on repeated runs regardless of enumeration order; banner shows its name and path; `device_name="C920"` raises at the fps check (webcam delivers ~30).

---

## 2. Configuration Layer (`d4_bot/configs/`)

Schemas are specified as key tables. All files are YAML. All keys snake_case. The config loader for each file lives beside its consumer (`commands.py`, `detectors.py`, etc.) and **validates required keys at startup, failing loudly with the missing key name.**

### F-CFG-1 — `hardware.yaml`

- **Purpose:** Rig facts. Zero game knowledge.
- **Origin:** Redesigned from diablo_bot's CLI-args approach (flags move to config; CLI may override).

| Key | Type | Value on this rig | Notes |
|---|---|---|---|
| `capture.device_name` | str | `GC573` | **Required.** Substring of the DirectShow device name. Replaces `capture.device_index` (ADR-026) |
| `capture.fps_check_frames` | int | (framework default 60) | Optional |
| `capture.min_fps_fraction` | float | (framework default 0.9) | Optional |
| `capture.backend` | str | `dshow` | |
| `capture.width` / `capture.height` | int | 1920 / 1080 | Asserted at startup (ADR/§9.1 of ARCHITECTURE) |
| `capture.fps` | float | 60.0 | |
| `capture.latency_frames` | int | 6 | The ONLY place this literal lives. Passed to `AVerMediaCapture`; all logic reads `capture.latency_frames` off the object at runtime. |
| `controller.udp_ip` / `controller.udp_port` | str / int | 192.168.1.196 / 5005 | |
| `controller.response_port` / `controller.response_mode` | int | 5006 / 0 | |
| `active_season` | str | e.g. `s09` | Selects `configs/seasons/<active_season>/overrides.yaml`; CLI flag may override |

`capture.device_index` is removed from `REQUIRED_HARDWARE_KEYS`. If present alongside `device_name`, startup fails with a one-line error telling the operator to delete it.

- **Complexity:** L. **Acceptance:** startup with a wrong resolution or a missing key exits with a clear one-line error naming the key.

### F-CFG-2 — `rois.yaml`

- **Purpose:** The only file in the repo where pixel coordinates may appear. Named regions at 1920×1080.
- **Origin:** New (game_bot scattered ROIs across settings and JSON; that pattern is dead).
- **Schema:** flat map of `roi_name: [x, y, w, h]`. Initial names: `minimap`, `nav_arrow_window` (region where the pin guide renders — likely full playfield minus HUD; tuned via F-DIAG-1), plus future HUD slots.
- **Complexity:** L. **Acceptance:** F-DIAG-1 renders every named ROI in the right place on live capture.

### F-CFG-3 — `buttons.yaml`

- **Purpose:** Semantic command names → firmware v2.1 single-packet duration commands. The quarantine for button indices (they appear here and nowhere else).
- **Origin:** Redesigned from diablo_bot `registries.py` constants + game_bot's JSON command libraries (contents hand-translated where useful; JSON files not carried).
- **Schema:** map of `command_name:` → `{ type: <button_duration | hat_duration | move_duration | trigger_duration>, index: <int, for buttons>, direction/axis parameters per type, duration_ms: <int> }`. Exact parameter names per command type mirror `protocol.md` — Copilot must be given the relevant protocol.md section when touching this file or `commands.py`.
- **Command policy: grow-on-demand, starting at two.** Initial contents: `press_a` (button_1_duration) and `press_b` (button_2_duration) — the only named commands the nav milestone consumes (popup dismissal; B-escape in recovery). All movement is parametric via the steering helper (F-CTL-2) and never appears here. New commands are added one at a time via prompt C-1 when a consumer (a loop, a processor) actually needs them — never pre-populated as a full controller map. The per-game tunable in each entry is `duration_ms`: what registers as a "click" varies per game, which is why atoms live in the game repo.
- **Heritage note (why this file is small):** game_bot's `basic_commands.json` press/release pairs are absorbed by the v2.1 firmware (the duration packet *is* the click; release is the Arduino's job); its `commands.json` multi-step sequences are replaced by YAML content loops. buttons.yaml is only the thin atom layer between a referenceable name and a firmware packet. Situational button semantics (B = dodge in combat, cancel in menus) belong to processors reading `GameState.screen_mode`, not to this file. (Deliberately no camera-rotation command: Diablo 4's camera is fixed isometric.)
- **Firmware truth restated:** button_0=X, button_1=A, button_2=B, button_3=Y; hat_y positive = up. Single-packet self-releasing only; two-packet press/release is forbidden.
- **Complexity:** L (schema) but **H-risk for Copilot** (index confusion is a repeat offender — see TROUBLESHOOTING). **Acceptance:** F-DIAG-3 fires each named command and the character visibly performs it.

### F-CFG-4 — `configs/detectors/*.yaml` (one file per detector; filename = registry name)

- **Purpose:** Per-detector tuning, referencing ROIs and models by name/path — never inline coordinates.
- **Origin:** New.
- **Common keys:** `type` (`yolo` | `roi_motion` | `color_match` | `template_match`), `roi` (name from rois.yaml), `cadence` (int, default 1).
- **`nav_arrow.yaml`:** `type: yolo`, `weights: models/nav_arrow/best.pt`, `classes: models/nav_arrow/classes.yaml`, `confidence_threshold`, `cadence: 2` (starting value; tuned live), `roi: nav_arrow_window`.
- **`minimap_motion.yaml`:** `type: roi_motion`, `roi: minimap`, `diff_threshold`, `changed_fraction`, `hysteresis_ticks` (starting value: 6 — coincidentally near latency_frames but unrelated; it's a debounce).
- **Complexity:** L. **Acceptance:** `build_detector_registry()` constructs every detector in the directory without error; F-DIAG-2 can live-tune each.

### F-CFG-5 — Season assets & refresh workflow

- **Purpose:** Make the ~12-week churn a procedure: `configs/seasons/sNN/{icons/, overrides.yaml}` layered via FG-4; captured with F-DIAG-4.
- **Origin:** New (game_bot had no seasonal story; this was tribal knowledge).
- **Complexity:** L. **Acceptance:** switching `active_season` between two season folders changes a detector threshold without touching any Python file.

---

## 3. Capture Layer

### F-CAP-1 — Capture wiring

- **Purpose:** Construct `AVerMediaCapture` from `hardware.yaml`, assert geometry, expose `latency_frames` to everything downstream.
- **Layer:** d4_bot (`scripts/run_nav.py` + a small shared builder in `src/d4_bot/`).
- **Origin:** Carried from diablo_bot's `run_farm_v1.py` pattern, minus CLI-flag sprawl.
- **Consumes:** `AVerMediaCapture` (signature in §0).
- **Behavior:** first frame's ndarray shape is checked against configured width/height; mismatch = exit with error. Prints `latency_frames` at startup (as run_farm_v1.py does).
- `build_capture` passes `device_name` (not `device_index`).
- Banner adds: `device="<resolved name>" path=<path> backend=<active backend> achieved_fps=<x.x>`.
- New advisory check after the first frame: template-match the minimap at ROI `minimap` from `rois.yaml` using a template under `configs/`; threshold from config (`capture_content_check_threshold`, starting value 0.6). On miss: print `WARNING: capture content check failed — minimap not found. Device "<name>" may not be showing the game (or the game is on a non-HUD screen).` Never raises.
- **Do-NOT guardrails:** no coordinates or threshold literals in Python; no raise on content miss.
- **Complexity:** L. **Acceptance (live):** startup banner shows resolution, fps, and `latency_frames=6` sourced from the object.

---

## 4. Controller Layer

### F-CTL-1 — build_command_registry (`src/d4_bot/commands.py`)

- **Purpose:** Read `buttons.yaml`, produce the framework `CommandRegistry` mapping semantic names → `Action` payloads in firmware v2.1 form.
- **Layer:** d4_bot wiring.
- **Origin:** Redesigned from diablo_bot's `build_command_registry()` (hardcoded constants → YAML-driven).
- **Surface (spec):** `build_command_registry(buttons_config: dict) -> CommandRegistry`.
- **Do-NOT guardrails:** no button-index literals in the function body; no press/release pairs; no direct socket use (payloads only — `UDPXboxOutput` does transport).
- **Complexity:** M. **Acceptance (live):** F-DIAG-3 passes for every command in buttons.yaml.

### F-CTL-2 — Steering emission helper (`src/d4_bot/processors/navigation.py`, internal)

- **Purpose:** Convert a steering vector (screen-space direction toward the nav guide) into a left-stick `move_duration` payload: angle → stick x/y, fixed magnitude, short duration bursts.
- **Layer:** d4_bot (stick semantics are camera-relative and game-specific; candidate for framework promotion later, not now).
- **Origin:** New. Explicitly does **not** use game_bot's axis-calibration CSVs — per intake, diagonal calibration was only needed for map-cursor work and is a non-issue for world movement; stored timing values suffice.
- **Behavior:** emits movement as overlapping `move_duration` bursts. Emission cadence (`emission_interval_ms`, config) is shorter than burst duration (`burst_duration_ms`, config) so a new packet always supersedes the running firmware timer before it expires, per protocol.md §3.2. The character never sees a neutral stick during normal operation. Burst duration functions as a dead-man's-switch safety timer — if the processor stops emitting (crash, hang), the firmware self-releases within `burst_duration_ms`. Direction is recomputed on every emission from the freshest available detection, subject to the direction-freshness rule in F-NAV-2. Neither `emission_interval_ms` nor `burst_duration_ms` is a literal — both are `navigation.yaml` values. See ADR-014.
- **Stale-direction tolerance:** when the freshest available detection is stale for direction purposes (per F-NAV-2), the processor continues emitting bursts using the last known good direction for up to `stale_direction_tolerance_ticks` (config). Beyond that, the processor skips emission and the firmware self-releases within `burst_duration_ms`. See ADR-014.
- **Emission is decoupled from verdict gating.** The processor emits bursts on the emission cadence continuously. Verdicts (arrival, stuck, correction against just-issued command) gate on the pre-effect window relative to the most recent *significant direction change*, not the most recent emission. Small continuous corrections during steady walking do not reset the verdict window.
- **Complexity:** M. **Acceptance:** covered by F-NAV-1's acceptance.

---

## 5. Detection Layer (d4_bot side)

### F-DET-1 — build_detector_registry (`src/d4_bot/detectors.py`)

- **Purpose:** Read every YAML in `configs/detectors/`, construct the corresponding framework detector (`YoloDetector`, `RoiMotionDetector`, `ColorMatchDetector`, `TemplateMatchDetector`), resolve ROI names via `rois.yaml`, return a `DetectorRegistry` plus a plain dict for GameState use.
- **Layer:** d4_bot wiring.
- **Origin:** Redesigned from diablo_bot's hardcoded `build_detector_registry(config)`.
- **Surface (spec):** `build_detectors(detector_dir: str | Path, rois: dict, season_overrides: dict) -> dict[str, object]` and `build_detector_registry(...) -> DetectorRegistry` (the latter for YAML-loop compatibility).
- **Do-NOT guardrails:** no detector construction outside this module; no coordinate literals; unknown `type` = loud failure listing valid types.
- **Complexity:** M. **Acceptance:** constructs all shipped detector configs; unknown type and unknown ROI name each produce a clear error naming the file.

### F-DET-2 — Nav-arrow model as data (`models/nav_arrow/`)

- **Purpose:** House the carried-forward game_bot YOLO nav model (proven; no retraining) + `classes.yaml` (class index → name, per-class confidence overrides).
- **Origin:** Carried (data only).
- **Complexity:** L. **Acceptance:** FG-1's acceptance harness passes using these exact files.

### F-DET-3 — Minimap-pin detector (`src/d4_bot/detectors/minimap_pin.py`)

- **Purpose:** detect the destination pin on the minimap as a second arrival signal, independent of the nav_arrow detector. See ADR-015.
- **Surface:** `MinimapPinDetector(config: dict, template_path: str)` implementing the framework detector interface. Consumes `StampedFrame`, produces `pin_visible: bool` and `pin_position: tuple[int, int] | None` (position in full-frame pixel coordinates, or None if not visible).
- **Method:** `cv2.matchTemplate` with `TM_CCOEFF_NORMED` correlation and an alpha-derived mask when the template PNG has transparency. Templates are loaded with `IMREAD_UNCHANGED` to preserve alpha. If alpha exists, opaque pixels form the match mask; transparent pixels are ignored during correlation. Crops the search ROI from the frame, matches against the loaded template, thresholds the max correlation. Above threshold: `pin_visible=True`, `pin_position` is the match location's center in full-frame coordinates. Below threshold: `pin_visible=False`, `pin_position=None`.
- **Runtime config (from `navigation.yaml`):**
  - `minimap_pin_template_path: str` — path relative to config directory. Default: `minimap_pin_template.png`.
  - `minimap_pin_search_roi_x1: int` — left edge of search ROI (pixel column).
  - `minimap_pin_search_roi_y1: int` — top edge of search ROI (pixel row).
  - `minimap_pin_search_roi_x2: int` — right edge of search ROI.
  - `minimap_pin_search_roi_y2: int` — bottom edge of search ROI.
  - `minimap_pin_match_threshold: float` — correlation floor for pin_visible=True. Starting value: 0.7.
  - `minimap_pin_detector_cadence: int` — run detector every N frames. Starting value: 1 (every frame; UI element is cheap to detect and freshness matters).
- **Starting ROI values (Phase 4a.1 baseline, from real minimap measurement):**
  - `minimap_pin_search_roi_x1: 1590`
  - `minimap_pin_search_roi_y1: 41`
  - `minimap_pin_search_roi_x2: 1922`
  - `minimap_pin_search_roi_y2: 271`
- **Do-NOT guardrails:** no literals for ROI or threshold; no OpenCV drawing; do not consume from GameState (produces state, doesn't consume); do not modify the frame in place.
- **Complexity:** L. Straightforward template match with configurable ROI and threshold.
- **Acceptance:** offline diagnostic (`scripts/diag_minimap_pin_tuner.py`) runs the detector across a recorded run and reports per-frame `pin_visible` and max correlation. Manual review confirms the detector correctly identifies pin-visible vs pin-absent frames throughout a Phase 4a-style navigation to a pinned destination.

---

## 6. Game State Layer

### F-GS-1 — GameState snapshot (`src/d4_bot/state.py`)

- **Purpose:** The single typed truth-per-tick that decision logic reads (ADR-005).
- **Origin:** Redesigned from game_bot's GameStateManager (bus removed).
- **Surface (spec):** frozen dataclass `GameState`:
  - `frame_id: int`, `timestamp: float`
  - `character_moving: bool`, `character_moving_frame_id: int` (origin of the reading)
  - `character_moving_raw: bool = False`
  - `nav_arrows: list[Detection]`, `nav_arrows_frame_id: int | None` (origin; None until first inference)
  - `screen_mode: str = "UNKNOWN"`, `screen_mode_frame_id: int | None = None` (origin of the latest screen-mode inference; None until first inference), `mounted: bool = False` (true only when the committed mode is IN_WORLD and the matched evidence includes a configured mounted-evidence name).
  - `health_status: str = "UNKNOWN"` (OK, LOW, OCCLUDED or UNKNOWN) and `health_low: bool = False`, derived from `health_status == "LOW"`.
  - Future stub: `enemy_present: bool = False`.
  - Reserved, not built: `menu_tab` belongs to the GameState sub-state ADR (item E), not the coarse screen-mode classifier.
  - Helper: `staleness(self, field_frame_id: int) -> int` returning `self.frame_id - field_frame_id`.
  - Screen-mode readings are at least 6 frames old relative to action effects (3 capture + 3 action); use `screen_mode_frame_id` to account for additional staleness.
- **Status:** Screen-mode state fields and updater wiring are implemented.
- **Complexity:** L. **Acceptance (unit test):** construction, immutability, staleness math, mode origin and mounted derivation.

### F-GS-2 — StateDiff (`src/d4_bot/state.py`)

- **Purpose:** Edge detection between consecutive snapshots — the replacement for game_bot's events.
- **Surface (spec):** `diff(prev: GameState | None, curr: GameState) -> StateDiff` with boolean fields named after the old events where meaningful: `movement_started`, `movement_stopped`, `nav_guide_appeared`, `nav_guide_lost`, `enemy_appeared` (future-live), `screen_mode_changed` (previous and current modes differ), and `death_entered` (current mode is DEATH and previous mode was not). `prev=None` yields all-False.
- **Complexity:** L. **Acceptance (unit test):** table-driven edges.

### F-GS-3 — GameStateUpdater (`src/d4_bot/state.py`)

- **Purpose:** The per-tick step that feeds the frame to every detector (each honoring its own cadence internally) and assembles the snapshot.
- **Surface (spec):** `GameStateUpdater(detectors: dict[str, object])` with `update(frame: StampedFrame) -> GameState`.
- **Do-NOT guardrails:** no decision logic here; no action emission; no detector construction.
- **Complexity:** L–M. **Acceptance (replay-testable):** on a recorded walk sequence, snapshots show `character_moving` transitions and nav_arrow staleness never exceeding the configured cadence.

---

## 7. Navigation Layer (the milestone)

### F-NAV-1 — NavigationProcessor (`src/d4_bot/processors/navigation.py`)

- **Purpose:** The continuous `FrameProcessor` that walks the character to a human-pinned map marker by steering toward the on-screen nav guide, detecting stuckness, recovering, and stopping on arrival (ADR-006, ADR-010).
- **Layer:** d4_bot.
- **Origin:** Redesigned from game_bot's NavigationManager (threaded → synchronous; minimap planning → arrow steering).
- **Consumes:** `FrameProcessor` ABC; `GameStateUpdater`; `StateDiff`; command registry payloads; `FrameHistory`; `capture.latency_frames` (injected at construction — the processor never sees a literal).
- **Runtime config (`configs/navigation.yaml`, layered per season via load_layered_config):**
  - `arrival_confirm_ticks: int` — sustained `both_lost` ticks required for ARRIVED under compound-signal arrival (see ADR-015). Starting value: 24 (400 ms). Previously 120 under nav_arrow-only heuristic; dropped because compound-signal false-positive risk is much lower.
  - `burst_duration_ms: int` — length of each steering move_duration burst (F-CTL-2).
  - `character_anchor_x: int` — pixel column of the character's on-screen render position at the configured capture resolution.
  - `character_anchor_y: int` — pixel row of the character's on-screen render position at the configured capture resolution.
  - `emission_interval_ms: int` — how often a new steering burst is emitted (F-CTL-2 continuous emission per ADR-014). Must be less than `burst_duration_ms` so bursts overlap and firmware never self-releases during normal operation. Starting value: 200.
  - `nav_arrow_only_arrival_backstop_ticks: int` — safety-net timeout: if nav_arrows have been lost this long, fire arrival regardless of pin state (protects against pin detector failure). Starting value: 300 (5 seconds at 60fps). Per ADR-015.
  - `nav_arrow_min_confidence: float` — floor applied on top of the detector's own threshold; defense against the known nav_arrow false-positive shelf (QUESTIONS.md, pending retrain). Detections below the floor are treated as absent for steering purposes.
  - `search_grace_ticks: int` — SEARCHING hold before terminal `guide_lost`.
  - `stale_direction_tolerance_ticks: int` — number of ticks the processor will continue emitting bursts using the last known good direction when detection is stale (F-CTL-2 / ADR-014). Beyond this tolerance, emission is skipped and the firmware self-releases the stick. Starting value: 3.
  - `significant_direction_change_degrees: float` — angle threshold below which a new burst's direction is considered a "small correction" rather than a "significant direction change." Verdict gating anchors on the last significant change, not every emission. Starting value: 15.0.
  - `<any additional keys you actually injected — list them all; the spec is the schema>`
  No literal for any of these anywhere in Python.
- **Surface (spec):** `NavigationProcessor(updater, state_differ, commands, latency_frames: int, config: dict)` implementing `process(frame: StampedFrame, services: ProcessorServices) -> Action | None`. FrameHistory is reached via `services`, not passed directly (ADR-019).
- **State machine (explicit, an enum):**
  - `STEERING` — nav arrows fresh → compute steering vector → emit movement burst → enter pre-effect window.
  - `PRE_EFFECT` — verdict-gating window relative to the most recent significant direction change (see F-NAV-2). During PRE_EFFECT, the processor continues emitting steering bursts on the emission cadence (this is where the character keeps walking; emission is not gated). No verdicts (no stuck, no arrival, no correction against the just-issued significant change) are evaluated within `latency_frames + <resolution TBD by implementation, likely bounded to a small integer of ticks>` of the change. Detectors keep updating state throughout. The pre-effect window ends when the freshest state reflects post-change reality, per F-NAV-2's frame_id arithmetic. See ADR-014.
  - `SEARCHING` — nav arrows stale/absent outside the pre-effect window and *without* recent-movement context: hold position for `search_grace_ticks` (config). Guide reappears → `STEERING`; still lost after the grace period → terminal status `guide_lost`. (No scan maneuver: the camera is fixed, so waiting is the only honest search; the recent-movement case belongs to the arrival condition below.)
  - `STUCK_RECOVERY` — delegated to F-NAV-3's ladder; returns to `STEERING` on success.
  - `ARRIVED` — terminal; emits nothing; sets a done flag the entry script polls (mirroring `interpreter.status` in the diablo_bot scripts).
- **Arrival condition (spec):** `nav_guide_lost` AND `pin_lost` sustained simultaneously for `arrival_confirm_ticks` (config; starting value 24 = 400 ms under compound-signal design). Distinguished from `SEARCHING`'s lost-guide case by recent-movement context. See ADR-015 for compound-signal rationale and Interpretation A timing model. Backstop: if `nav_arrows` alone have been lost for `nav_arrow_only_arrival_backstop_ticks` (config; starting value 300 = 5 seconds), arrival fires regardless of pin state to prevent hangs if the pin detector itself fails.
- **Do-NOT guardrails:** no threads; no sleeps (BotLoop owns time); no direct UDP; no OpenCV drawing; no literals for latency/durations/thresholds (all injected config); never query detectors directly (GameState only).
- **Complexity:** **H** — this is the phase where Copilot most needs the spec pasted whole.
- **Acceptance (live):** with a marker pinned ≥ 30 seconds of travel away across at least one obstacle: the character reaches the marker; ≥ 1 stuck-recovery is induced (walk it into a wall corner mid-run) and survived; the processor reaches `ARRIVED` and the script exits cleanly. Three consecutive successful runs.

### F-NAV-2 — Steering law (internal to F-NAV-1)

- **Purpose:** arrows → direction. Take the highest-confidence fresh detection, compute bearing of its bbox center relative to screen center / character anchor, map to stick angle.
- **Latency handling (spec):** detections lag reality by `latency_frames`; under overlapping-burst emission (ADR-014), direction is computed from the freshest detection whose origin frame_id postdates the *most recent significant direction change*, plus latency_frames. Detections older than that are treated as stale for direction purposes. Correction gain: full re-aim on every emission (no incremental gain tuning; emission cadence is short enough that oscillation is not a risk). Additionally, if all available detections are stale, the last known good direction is reused for up to `stale_direction_tolerance_ticks` before emission is skipped, per F-CTL-2's stale-direction tolerance.
- **Complexity:** M. **Acceptance:** folded into F-NAV-1.

### F-NAV-3 — StuckMonitor + RecoveryLadder (`src/d4_bot/recovery.py`)

- **Purpose:** Decide "stuck" from minimap motion and execute the ordered escalation ladder (ADR-009, §8.4 of ARCHITECTURE; ADR-025 amends the traversal command identity).
- **Origin:** Feature intent carried from game_bot (its recovery patterns worked; its axis-variance stuck signal is replaced by minimap motion, which was the stable signal per intake).
- **Stuck definition (spec):** Stuck is true when ALL are true: `state.nav_arrows` present in GameState, the pre-effect window has elapsed, and at least `stuck_quiet_fraction` of the last `stuck_window_ticks` ticks read not-moving in `state.character_moving_raw` (ADR-023).
- **Config keys (starting values; pending Phase 4b live acceptance):** `stuck_window_ticks: 90`, `stuck_quiet_fraction: 0.5`, `stuck_event_budget: 6`, `recovery_reverse_ticks: 30`, `recovery_interact_press_count: 6`, `recovery_interact_press_interval_ticks: 5`, `recovery_reapproach_offset_degrees: 45`, `recovery_reapproach_ticks: 30`. The `interact_` prefix on the two press keys is historical; the command is `press_b`. The traversal press schedule must fit inside the reverse duration: `(recovery_interact_press_count - 1) * recovery_interact_press_interval_ticks <= recovery_reverse_ticks`; this is validated in the NavigationProcessor constructor.
- **Ladder (spec):** ordered rungs, each = (named command sequence from buttons.yaml, post-check delay respecting pre-effect, max attempts before escalating): 1) single traversal press (`press_b`) with the character stationary; 2) reverse along the inverse of the current nav bearing for `recovery_reverse_ticks`, with `recovery_interact_press_count` traversal presses (`press_b`) distributed across that movement at `recovery_interact_press_interval_ticks` spacing, overlapping the movement rather than following it; 3) reverse along the inverse nav bearing for `recovery_reverse_ticks`, then steer along the nav bearing rotated by `recovery_reapproach_offset_degrees` for `recovery_reapproach_ticks`, with no interact presses. Rotation direction alternates between consecutive rung 3 executions within a run (first one direction, then the other) so repeated rung 3 attempts do not retry an identical path against the same geometry; alternation is tracked on the processor and is not configurable; 4) terminal fail → processor stops with status `stuck_unrecoverable`. Ladder resets to rung 1 after any post-recovery window with confirmed movement, and a per-run `stuck_event_budget` bounds total stuck events across the run.
- **Surface (spec):** `StuckMonitor(latency_frames: int, config: dict)` with `update(state: GameState) -> bool`; `RecoveryLadder(commands, config)` with `next_action() -> Action | None` and `report_outcome(moved: bool) -> None`.
- **Complexity:** M–H. **Acceptance (live):** walking deliberately into a wall triggers rung 1 within ~1.5 s of visible stop; ladder escalates on repeated failure; recovers and resumes steering in the corner-obstacle test.

### F-NAV-4 — Navigation suspend/resume

- **Purpose:** Pause navigation while another mode owns control and resume without judging combat-induced immobility as a stuck event.
- **Layer:** d4_bot navigation.
- **Surface:** `NavigationProcessor.suspend()`, `resume()`, `is_suspended`, and state-injected `step(frame, state, services)`. Suspending is idempotent; stepping while suspended raises `RuntimeError`. Resume clears transient direction, search, recovery, previous-state and stuck-window data while preserving the run-wide stuck-event count, terminal outcome and latency history.
- **Runtime config:** No suspend-specific keys. The inherited `configs/navigation.yaml` values relevant to the stuck window are `stuck_window_ticks: 90`, `stuck_quiet_fraction: 0.5`, and `stuck_event_budget: 6`; `latency_frames` is injected from capture.
- **Outputs/terminals:** No action is emitted by suspend/resume; navigation retains its existing `arrived`, `guide_lost` and `stuck_unrecoverable` outcomes.
- **Do-NOT guardrails:** Do not step while suspended, reset the per-run stuck budget, send release packets, or change navigation verdicts during suspension.
- **Acceptance:** Unit tests cover suspension and reset; live T8 requires no stuck event or `guide_lost` caused by a fight.

---

## 8. Combat Layer

M1 scope is defensive combat only (not area-clear): detect target acquisition from the game's targeting HUD, run a loadout rotation, verify kills with latency-aware gating, sweep for off-cone targets, and report terminal outcomes (`combat_clear`, `combat_timeout`, `character_dead`).

### F-DET-4 — Enemy health-bar presence detector

- **Purpose:** Detect whether the game's targeting UI health bar is present, providing the unchanged `GameState.enemy_present` signal. Combat engagement also uses the separately debounced minimap signal described in ADR-029.
- **Layer:** d4_bot detector wiring (`src/d4_bot/detectors/`) using framework detector primitives.
- **Origin:** New detector policy chosen for M1 combat: rely on stable HUD targeting UI rather than visual monster detection.
- **Surface (spec):** `EnemyHealthBarDetector(config: dict)` implementing the framework detector interface.
- **Method:** ROI-constrained template/color detection over the enemy-target health-bar UI region. The detector returns a boolean presence verdict and a confidence-like score used for diagnostics.
- **Runtime config (combat detector YAML):**
  - `enemy_health_bar_roi: [x, y, w, h]` — named via `rois.yaml` indirection at build time; no coordinates in Python.
  - `enemy_health_bar_threshold: float` — minimum match/confidence to classify as present.
  - `enemy_health_bar_hysteresis_ticks: int` — debounce to prevent one-frame flicker.
  - `enemy_health_bar_cadence: int` — detector cadence in frames.
  - `enemy_health_bar_variant: str` — selector for measured variant set (`normal`, `elite`) when separate templates are needed.
- **Outputs:**
  - `enemy_present: bool` — debounced verdict.
  - `enemy_health_bar_score: float` — raw detector score for tuning and logs.
  - `enemy_health_bar_frame_id: int` — origin frame of the current reading for staleness checks.
- **Do-NOT guardrails:** no monster-body/YOLO logic, no direct GameState mutation, no coordinate literals in code, no drawing side effects.
- **Complexity:** M.
- **Acceptance (live and replay):** with captured targeted/non-targeted sequences, detector cleanly separates bar-present vs bar-absent states; with intentional one-frame noise, debounced output does not flicker; elite/normal variants are both detected according to measured configuration.

### F-DET-5 — Health globe fill detector

- **Purpose:** Estimate player survivability by reading the health globe fill level and exposing `health_fill_fraction` for potion policy.
- **Layer:** d4_bot detector wiring (`src/d4_bot/detectors/`) over framework `FillLevelDetector`.
- **Origin:** New for unattended-farming survivability in M1.
- **Surface (spec):** framework `FillLevelDetector`, wrapped by `CadencedFillLevelDetector` for stamped frames and origin tracking.
- **Method:** In the center-strip ROI, classify liquid pixels by HSV and find the first row that starts a run of `min_consecutive_rows` rows where more than `row_fraction` of the pixels match. Convert the ROI-relative top row to `clamp((empty_row - top_row) / (empty_row - full_row), 0.0, 1.0)`. No qualifying liquid run yields `liquid_found: False` and a `None` fraction, never `0.0`.
- **Runtime config:** `configs/detectors/health_globe.yaml` selects `type: fill_level`, `roi: health_globe` and `cadence: 2`; `configs/rois.yaml` defines the measured 1920×1080 ROI `[143, 814, 15, 138]`. The measured color and row parameters are `hue_range: [160, 25]` (red wrap), `saturation_min: 150`, `value_min: 45`, `row_fraction: 0.5`, and `min_consecutive_rows: 3`. Calibration rows `full_row: 14` and `empty_row: 136` are ROI-relative (frame y 828 and 950); `empty_row` is an estimate pending a near-empty frame.
- **Verdict config:** `configs/health.yaml` provides `low_threshold: 0.60`, `release_threshold: 0.70`, `max_age_frames: 4` and `potion_cooldown_s: 5.0`; the `health` section of season overrides may replace these values. The cooldown is a placeholder for future M1 potion policy, loaded and validated but not used by the verdict (see QUESTIONS.md deferred debt).
- **Measured census readings:** healthy globes read 0.98–1.0; the low-health sequence read 0.91, 0.86, 0.63, 0.41, 0.35. HUD-hidden death-transition, death-screen and map frames returned `liquid_found: False`.
- **Outputs:**
  - `health_fill_fraction: float | None` — normalized fill estimate, or `None` when no liquid is found.
  - `health_status: str` — implemented verdict: OK, LOW, OCCLUDED or UNKNOWN.
  - `health_low: bool` — implemented, true only when `health_status` is LOW. The registry predicate reads the current GameState via an injected provider, not the detector; it raises when the provider or snapshot is absent. The caller publishes an updated snapshot before evaluation.
  - `health_fill_frame_id: int | None` — origin frame for latency-aware decision gating.
  - `health_liquid_found: bool` (`liquid_found` on the detector result) — whether a qualifying liquid run was found.
- **Verdict (implemented):** missing or older-than-`max_age_frames` health or screen-mode readings yield UNKNOWN; a fresh non-IN_WORLD mode yields OCCLUDED. With fresh IN_WORLD and liquid, fill below `low_threshold` yields LOW, fill at or above `release_threshold` yields OK, and the band preserves a previous LOW or OK, otherwise defaults to OK. Without liquid, retain LOW only after LOW; otherwise yield OCCLUDED. `health_low` is false for UNKNOWN and OCCLUDED.
- **Known limits:**
  - A missing liquid run may reflect a hidden HUD while IN_WORLD is being revoked. The verdict does not treat it as an empty globe; an occluded reading must never trigger a potion.
  - Helltide veins were confirmed harmless to the measurement. `empty_row` remains an estimate until a near-empty globe is captured.
  - The potion threshold (approximately 0.60) is config data and unvalidated. Torment X drains approximately 90% to 30% in approximately 2 seconds, then death follows within 0.25 seconds.
  - Detector cadence must be at most 4 frames. Consumers must treat the reading as at least 6 frames old (3 capture + 3 action) and use `health_fill_frame_id` for staleness.
  - Census samples are 0.25 seconds apart; drain timing between samples is not validated.
  - The legacy meniscus-highlight method (HSV V>=108, S<=149, first hit row, motion gated) is rejected: it read 1 on healthy globes.
- **Do-NOT guardrails:** no potion emission in detector code, no hardcoded thresholds in Python, no full-screen processing.
- **Complexity:** L–M.
- **Acceptance:** synthetic tests cover verdict transitions, freshness, hysteresis, missing liquid, config validation and cooldown independence. Live validation of fill readings and future potion policy remains outstanding.

### F-DET-6 — Revive-screen detector (superseded)

- **Status:** Superseded by the F-DET-7 DEATH rule (ADR-027); do not build a separate detector. `revive_visible`, where needed, is derived from the committed DEATH mode. Detection does not auto-revive.

### F-DET-7 — Screen-mode classification

- **Purpose:** Provide a conservative screen-mode signal for skills, navigation, combat and health policy (ADR-027).
- **Layer:** d4_bot YAML and detector wiring over framework `ScreenModeClassifier`; the mechanism accepts ordered named any-of/all-of predicates and is game-agnostic.
- **Modes and priority:** DEATH > MAP > MENU_OTHER > IN_WORLD > UNKNOWN; the first matching rule wins. LOADING is reserved and currently classifies as UNKNOWN.
- **Evidence:** DEATH matches the death-banner template; MAP matches the red active map tab by color pixel count; MENU_OTHER requires both LB and RB tab-bar glyph templates; IN_WORLD matches either the gargoyle or horse-corner template. The health globe and HUD label row are not evidence.
- **Runtime config:** `configs/detectors/screen_mode.yaml` defines rules, evidence, template paths, thresholds, `enter_evaluations: 2`, `cadence: 2` and `mounted_evidence: [horse_corner]`; ROI names resolve via `configs/rois.yaml`. The classifier reports committed mode, raw mode and names of matched evidence. A cadence wrapper caches the result and records `last_inference_frame_id`.
- **Hysteresis:** One differing raw evaluation immediately revokes the committed mode to UNKNOWN. Entering a new mode requires two consecutive evaluations of that raw mode. Cadence is in frames, not evaluations; skipped frames retain the last result and its origin.
- **State contract:** `screen_mode` defaults to UNKNOWN; `screen_mode_frame_id` identifies the inference frame. `mounted` is true only for committed IN_WORLD with configured mounted evidence matched. Skills requiring IN_WORLD must emit no inputs otherwise. Account for at least 6 frames of capture and action latency and use the origin frame for additional staleness.
- **Status:** Classifier, YAML, cadence wrapper, GameState and health-verdict integration are implemented; skill gating and navigation are separate pending changes. `menu_tab` is reserved for the GameState sub-state ADR (item E).
- **Do-NOT guardrails:** no coordinates or thresholds in Python, no health-globe evidence, no input emission from the detector, and no separate revive detector.
- **Acceptance:** synthetic frames cover each rule, priority, hysteresis through cadence and config errors; replay census and live validation should cover the modes and mounted transitions, including the as-yet untested mounted-menu case.

### F-DET-8 — Text reader

- **Purpose and layer:** Read UI text on demand using the synchronous, game-agnostic framework `contrib/text` reader, with d4_bot configuration and validation (ADR-028). No OCR thread or cadenced OCR detector.
- **Regions and profiles:** `configs/text.yaml` defines `target_bar`, `zone`, `difficulty` and `timer` ROIs at 1920×1080; `plain` and `digits` use grayscale, `colored_line` uses red channel, 3× upscale and otsu. The timer has a digits-and-colon allowlist. Season overrides may replace config data.
- **Policy:** `max_reads_per_second: 2.0`, `stall_budget_ms: 50.0`; warm easyocr GPU before use. The framework hashes processed ROI pixels and caches unchanged reads, rate-limits changed reads and exposes READ, CACHED, RATE_LIMITED and SUPPRESSED statuses. d4_bot provides a suppression hook for `health_status == "LOW"`; the live script injects it. Reads are normally requested only in IN_WORLD; map, menu and death reads require explicit overrides. These request policies are caller responsibilities.
- **Validation and parsing:** Operator-maintained `configs/vocab/affixes.yaml`, `zones.yaml` and `waypoints.yaml` hold canonical names; whitespace-normalized, case-insensitive fuzzy matching uses the configured `vocabulary_match_threshold`. `TargetBarReading` takes the first non-empty line as the name and matches later lines as affixes; unmatched lines remain verbatim. A one-line boss bar is a name, not an affix list. Raw OCR must not reach a skill unvalidated.
- **Staleness:** Results preserve both requested `frame_id` and OCR `source_frame_id`. OCR is at least 3 capture frames old when read; actions add 3 frames, and cached or suppressed results may be older.
- **Cost and open gate:** The change gate hashes processed ROI pixels, so it is fragile where the background animates; the rate limit (`max_reads_per_second` × read latency) is the guaranteed bound on stall cost. The live measurement (`scripts/measure_ocr_live.py`) decides whether a more stable gate is needed, such as hashing the binarized (otsu) output or gating reads on a cheap target-bar presence detector (the F-DET-4 enemy-present signal).
- **Status and acceptance:** Config, parser, framework reader and live measurement script are implemented. Acceptance remains open: live measurement with nav YOLO running must hold at least 45 fps average over 5-second windows. The script omits BotLoop, navigation processing and output, so validate the real loop too. The F-DET-4 amendment (target bar vs affix line vs seasonal "Tear" bars) will consume this reader.

### F-CBT-1 — CombatProcessor state machine

- **Purpose:** Synchronous combat control loop that consumes detector-driven `GameState` and emits combat actions until a terminal outcome (`combat_clear`, `combat_timeout`, `character_dead`).
- **Layer:** d4_bot processor (`src/d4_bot/processors/combat.py`) implementing `FrameProcessor`.
- **Origin:** New M1 processor design, aligned with defensive-combat scope and honest-failure terminal statuses.
- **Consumes:** `GameStateUpdater`, `StateDiff`, command registry payloads, and `capture.latency_frames` (or injected `latency_frames`) for all verdict-gating windows.
- **Surface (spec):** `CombatProcessor(updater, state_differ, commands, latency_frames: int, config: dict, loadout: dict)` implementing `process(frame: StampedFrame, services: ProcessorServices) -> Action | None`.
- **State machine (explicit enum):**
  - `IDLE` — engage when `enemy_present` or debounced `enemy_nearby` is true.
  - `ENGAGE` — preserve/acquire facing that produced targeting; initialize attack rotation context.
  - `ATTACKING` — execute F-CBT-2 loadout steps while either engagement signal remains true.
  - `KILL_VERIFY_PRE_EFFECT` — after a candidate kill/loss signal, hold verdicts until the latency gate expires.
  - `SWEEP` — short facing sweeps to reacquire off-cone targets; reacquire returns to `ENGAGE`, completed sweep with no target returns `combat_clear`.
  - `TERMINAL` — no emission; exposes terminal status to the entry script.
- **Latency-gating contract (hard rule):**
  - No kill, stuck, or arrival-style verdict may evaluate inside the post-action pre-effect window.
  - The gate duration is computed from runtime `latency_frames` plus action duration where applicable; no literal frame counts in processor logic.
  - Mid-fight health-bar loss shorter than the gate is treated as transient loss/reposition, not kill confirmation.
  - A kill-verification verdict requires both signals false for the configured window, measured against the latest signal origin frame ID, not merely the current tick.
- **Failure outcomes:**
  - `combat_timeout` when target presence persists beyond configured engage timeout.
  - `character_dead` when F-DET-7 reports committed DEATH after entry hysteresis (superseding F-DET-6).
- **Runtime config (`configs/navigation.yaml` or dedicated combat config):**
  - `combat_engage_timeout_ticks: int`
  - `combat_sweep_step_duration_ms: int`
  - `combat_sweep_steps: int`
  - `combat_post_action_verify_ticks: int` (additional guard beyond `latency_frames` where needed)
  - `combat_tick_cadence_divisor: int` (optional cadence for costly checks)
- **Do-NOT guardrails:** no threads/async/sleeps, no direct UDP calls, no detector bypasses, no latency literals.
- **Complexity:** H.
- **Acceptance (live):** three consecutive combat-only sessions: all spawned normals are engaged and killed; off-cone enemies are reacquired by sweep; clear state exits as `combat_clear`; induced obstruction exits cleanly as `combat_timeout`; forced death exits as `character_dead`.

### F-CBT-2 — Loadout rotation with gate fields

- **Purpose:** Define and execute an ordered per-build combat rotation where each step may be conditionally gated by resource/cooldown predicates.
- **Layer:** d4_bot combat policy data + runner (`src/d4_bot/combat/loadout.py` and config YAML under `configs/`).
- **Origin:** New, with gate architecture intentionally present even though v1 defaults to ungated presses.
- **Surface (spec):**
  - `CombatLoadout` schema loaded from YAML.
  - `LoadoutRunner(loadout: dict, commands: CommandRegistry, config: dict)` with `next_action(state: GameState) -> Action | None`.
- **YAML schema (ordered `rotation` list):** each entry includes
  - `command: str` — semantic command name from `buttons.yaml`.
  - `delay_ticks: int` — delay before this step may fire again.
  - `gate: str` — one of `none`, `resource`, `cooldown`.
  - `gate_field: str | null` — state field the gate evaluates (required when gate != `none`).
  - `gate_threshold: float | null` — threshold comparator value for numeric gates.
  - `gate_polarity: str | null` — `gte` or `lte` for threshold semantics.
- **Gate semantics:**
  - `none`: always eligible when timing allows.
  - `resource`: eligible only if the bound resource field satisfies threshold/polarity.
  - `cooldown`: eligible only if the bound cooldown-ready field indicates ready state.
- **v1 operating policy:** all shipped M1 entries use `gate: none` by default; gate fields are mandatory schema support for evidence-driven upgrades without redesign.
- **Execution rules:**
  - Preserve list order cyclically.
  - Skip (do not block) ineligible gated entries and evaluate the next step.
  - Never emit multiple button actions in one tick.
  - All press durations live in `buttons.yaml`; loadout never hardcodes firmware timings.
- **Do-NOT guardrails:** no implicit command name remapping, no hardcoded build assumptions, no direct detector reads outside `GameState`.
- **Complexity:** M.
- **Acceptance:** with an M1 loadout configured to `gate: none`, combat runs stable timed rotation; with synthetic state fixtures, `resource` and `cooldown` gates correctly suppress/allow only the targeted steps.

### F-CBT-3 — Combat entry script (`scripts/run_combat.py`)

- **Purpose:** Dedicated live harness for M1 combat verification with navigation disabled, so combat behavior is testable in isolation.
- **Layer:** d4_bot flow script.
- **Origin:** New entry-point parallel to `run_nav.py`.
- **Behavior:**
  - Loads layered config and season overrides.
  - Builds capture, controller output, command registry, detectors, `GameStateUpdater`, loadout, and `CombatProcessor`.
  - Runs synchronous `BotLoop` stepping until processor reaches terminal status.
  - Prints terminal status and key counters (`kills`, `sweeps`, `potions_used`, timeout/death reason).
  - Optional `--record` path uses `FrameRecorder` exactly like navigation flow, without modifying `BotLoop` internals.
- **CLI flags (minimum):**
  - `--season <name>`
  - `--config-dir <path>`
  - `--loadout <name-or-path>`
  - `--record` and recording output options consistent with existing flow conventions
- **Do-NOT guardrails:** no concurrent NavigationProcessor in M1 script, no background threads, no hidden fallback configs.
- **Complexity:** M.
- **Acceptance (live):** combat-only run exits with one of the declared terminal statuses and prints enough structured output for `verify_phase_*` style pass/fail checks.

### F-DET-9 — Minimap enemy dots

- **Purpose:** Detect nearby orange enemy blobs and provide a nearest-cluster bearing for combat (ADR-029). Subo's Seeker perk requires Subo as the active mercenary; reinforcement or party use does not supply the signal.
- **Layer:** d4_bot detector and `GameStateUpdater`.
- **Surface:** `MinimapEnemyDotsDetector(roi, config).update(frame)` returns a cadenced `MinimapEnemyDotsResult`; `detect(image)` returns a result immediately. `DotBlob` contains `dx`, `dy`, `area`, `est_count`; `nearest_cluster` is a `ClusterBearing` with `dx`, `dy`, `distance`, `est_count`, or `None`.
- **Runtime config (`configs/detectors/minimap_enemy_dots.yaml`, shipped):** `type: dot_count`, `roi: minimap`, `hue_range: [10, 18]`, `saturation_min: 100`, `value_min: 160`, `min_area: 6`, `max_area: 60`, `single_dot_area: 10`, `bearing_radius_px: 100`, `cluster_radius_px: 20`, `center_offset: null`, `radius_px: 40`, `min_dots: 1`, `diagnostic_radii: [40, 60, 80, 100]`, `cadence: 2`. Independent target-bar and nearby debounce values in `configs/enemy.yaml` are `enter_evaluations: 2`, `exit_evaluations: 3`, `nearby_enter_evaluations: 2`, `nearby_exit_evaluations: 3`.
- **Outputs/terminals:** `dots_total`, `dots_in_radius` and `diagnostic_counts` count blobs; `est_in_radius` sums estimated counts, `present` compares that estimate to `min_dots`, and `dots` and `nearest_cluster` expose geometry. This detector has no terminal status.
- **Do-NOT guardrails:** Do not interpret orange blobs as guaranteed individual enemies, include red objective markers, bypass cadence/debounce, or treat placeholder radii as live-calibrated.
- **Acceptance:** Replay and detector tests verify counts, clustering and bearing; live T8 validates reaching and aiming at enemies, including from behind.

### F-SRV-1 — Survival reflex

- **Purpose:** Share terminal and potion decisions between standalone combat and the composed travel arbiter.
- **Layer:** d4_bot reflex.
- **Surface:** `SurvivalReflex(commands, potion_command, potion_cooldown_seconds, left_world_seconds)`; `check_terminal(frame, state)` and `maybe_potion(frame, state)`; `potions_used` and `terminal_reason`.
- **Runtime config:** `configs/survival.yaml`: `left_world_seconds: 3.0`. `configs/health.yaml`: `low_threshold: 0.60`, `release_threshold: 0.70`, `max_age_frames: 4`, `screen_unknown_hold_frames: 600`, `potion_cooldown_s: 1.0`. The shipped loadout uses `potion.command: press_lb`; in `buttons.yaml`, `press_lb` is `type: button_duration`, `index: 4`, `duration_ms: 80`.
- **Outputs/terminals:** `character_dead` on DEATH; `left_world` after continuous `MENU_OTHER`, `MAP` or `UNKNOWN` for the configured duration; otherwise a cooldown-limited potion action on `health_low`, or `None`.
- **Do-NOT guardrails:** Do not use wall clock, act on the potion and a child in the same travel tick, or assume every short screen transition ends the run.
- **Acceptance:** Unit tests cover cooldown and terminal handling; live T8 tests low health in both modes and real death.

### F-CBT-4 — Combat aiming and episodic mode

- **Purpose:** Aim rooted Blazing Scream at nearby minimap clusters and return control safely between fights.
- **Layer:** d4_bot combat.
- **Surface:** `CombatProcessor(..., episodic=True, standalone_survival=False)` exposes `episodic`, `episode_active`, `last_episode_result`, `combat_state`, and counters. A sustain refresh carries an aim (normalised stick vector toward the nearest minimap enemy cluster, plus `move_duration`) only when a nearest cluster with non-zero distance exists and either no aim has been sent this engagement or the bearing differs from the last aim by at least `aim_threshold_degrees`; otherwise the refresh is the plain sustain packet.
- **Runtime config (`configs/combat.yaml`, shipped):** `loadout_path: loadouts/blazing_scream_warlock.yaml`, `opener_settle_seconds: 1.5`, `idle_clear_seconds: 15.0`, `engagement_timeout_seconds: 60.0`, `kill_verify_extra_ticks: 12`, `max_engagements: 10`, `aim_threshold_degrees: 45.0`, `aim_stick_magnitude: 100`, `aim_move_duration_ms: 200`, `detectors: [target_bar_presence, minimap_enemy_dots, health_globe, screen_mode]`, `history_capacity: 64`, `record_output_dir: frames/combat_run`. The shipped loadout has `name: blazing_scream_warlock`, `opener: [press_rb]`, `engage: [press_left_trigger]`, `sustain: {command: sustain_a, hold_behaviour: aim, refresh_ticks: 15}`, `potion: {command: press_lb}`, `rotation: []`; `sustain_a` has a 500 ms press duration in `buttons.yaml`.
- **Outputs/terminals:** Aimed or plain sustain actions; episodic results `cleared` or `timeout`, with counters. Episodic IDLE does not terminate for `combat_clear` or `max_engagements`; `episode_active` remains true until the last sustain expires, and a returning enemy can re-engage during that hold.
- **Do-NOT guardrails:** No separate release action; aim duration must be shorter than the sustain press and refresh period at most half the press. The loadout loader rejects `hold_behaviour: move` in v1.
- **Acceptance:** Processor tests cover episodic transitions, aiming and release timing; live T8 checks facing, one Dark Prison cast per engagement and Blazing Scream.

---

## 8a. Composition Layer

### F-ARB-1 — Travel arbiter

- **Purpose:** Walk toward a pinned marker, fight enemies within reach and return to navigation with one controller owner per tick (ADR-030).
- **Layer:** d4_bot composition.
- **Surface:** `TravelProcessor(updater, non_fight, combat, survival, config, latency_frames)` implements `process`; `NonFightMode` supplies `step`, `suspend`, `resume`, `is_suspended`, `is_terminal`, `terminal_status`. Exposes modes STARTING, NAVIGATE, FIGHT, TERMINAL, status, latest state, switch reason/frame and counters.
- **Runtime config (`configs/travel.yaml`, shipped):** `min_navigate_dwell_ticks: 12`, `reengage_cooldown_ticks: 60`, `travel_timeout_seconds: 600.0`, `max_combat_timeouts: 2`, `history_capacity: 64`, `record_output_dir: frames/travel_run`; layered season overrides apply. Both tick counts must be at least injected `latency_frames`.
- **Outputs/terminals:** Survival terminal checks precede the screen gate, initial mounted guard, travel timeout, potion, then child stepping. When the screen is not IN_WORLD the arbiter emits nothing; if it is in NAVIGATE it suspends the non-fight mode and resumes it when IN_WORLD returns. In FIGHT, combat is not stepped (held buttons self-release); in STARTING nothing is stepped. The initial guard consumes `latency_frames` IN_WORLD frames and reports `mounted_at_start` if mounted on any; zero latency disables the guard. NAVIGATE starts a fight only when unmounted, engaged, and dwell/cooldown are satisfied. STARTING steps combat after the guard without checking `mounted` again. Terminals pass through from survival or navigation, or are `mounted_at_start`, `travel_timeout`, `combat_timeouts_exceeded`.
- **Do-NOT guardrails:** Do not step a child on a potion tick, step both children in one tick, use wall-clock sleeps or release actions, or resume navigation while the last combat sustain remains held. In FIGHT a mounted read does not block combat stepping.
- **Acceptance:** Processor tests cover ownership and switching; T8 is the live acceptance in BUILD_PLAN Phase 6.

---

## 9. Flow Layer / Entry Points

### F-FLOW-1 — `scripts/run_nav.py`

- **Purpose:** Live entry point: load layered config → build capture/output/commands/detectors/updater → construct NavigationProcessor → BotLoop start/step until processor reports terminal status → clean stop. Flags: `--record` (enables FrameRecorder), `--season`, `--config-dir`.
- **Origin:** Carried pattern from `run_farm_v1.py` (including the printed `latency_frames` banner and the step-until-status loop).
- **Complexity:** M. **Acceptance:** is itself the harness for F-NAV-1's acceptance.

### F-FLOW-2 — `verify_phase_N.py` convention

- **Purpose:** One executable acceptance check per BUILD_PLAN phase (ADR-011). Each prints PASS/FAIL lines per criterion and exits nonzero on any FAIL; live-only checks prompt the operator to confirm observed behavior (y/n) rather than pretending to automate the unautomatable.
- **Complexity:** L each. **Acceptance:** self-evident.

### F-FLOW-3 — `scripts/run_travel.py`

- **Purpose:** Run the cautious navigation/combat composition on live capture.
- **Layer:** d4_bot flow script.
- **Surface:** `main(argv, deps=...)`; flags `--season`, `--config-dir`, `--skip-opener`, `--dry-run`, `--record`, `--record-dir`, `--verbose`, `--start-delay` (default 3.0 s). Builds all detectors, one updater, navigation, episodic combat, survival and the arbiter.
- **Runtime config:** Uses all F-ARB-1 travel values, F-CBT-4 combat/loadout values, F-SRV-1 survival/health values and F-DET-9 detector/enemy values; default recording directory `frames/travel_run`. `configs/navigation.yaml` shipped keys: `steering_command: move_nav_burst`, `stick_magnitude: 100`, `character_anchor_x: 960`, `character_anchor_y: 450`, `minimap_pin_template_path: minimap_pin_template.png`, `minimap_pin_search_roi_x1: 1590`, `minimap_pin_search_roi_y1: 41`, `minimap_pin_search_roi_x2: 1922`, `minimap_pin_search_roi_y2: 271`, `minimap_pin_match_threshold: 0.7`, `minimap_pin_detector_cadence: 1`, `emission_interval_ms: 200`, `burst_duration_ms: 400`, `significant_direction_change_degrees: 15.0`, `stale_direction_tolerance_ticks: 60`, `search_grace_ticks: 24`, `arrival_confirm_ticks: 24`, `nav_arrow_only_arrival_backstop_ticks: 300`, `stuck_window_ticks: 90`, `stuck_quiet_fraction: 0.5`, `stuck_event_budget: 6`, `recovery_reverse_ticks: 30`, `recovery_interact_press_count: 6`, `recovery_interact_press_interval_ticks: 5`, `recovery_reapproach_offset_degrees: 45`, `recovery_reapproach_ticks: 30`, `history_capacity: 512`, `target_class_name: Navigation`, `record_output_dir: frames/nav_run`, `record_every_n: 1`, `record_jpeg_quality: 90`. The travel runner uses the travel recording/history settings rather than navigation's.
- **Outputs/terminals:** Prints preflight, mode switches, actions and a terminal line with `status`, `episodes`, `engagements`, `combat_timeouts`, `potions_used`, `bursts_sent`, `sustains_sent`, `aims_sent`, `suspends`, `ticks`, `elapsed_s`, `fps`. Optional recording includes frames and `travel_events.jsonl` mode/action/terminal events. Exit codes: `arrived` 0; `guide_lost`, `stuck_unrecoverable`, `travel_timeout`, `combat_timeouts_exceeded` 2; `character_dead` 3; `left_world` 4; `mounted_at_start` 5; `interrupted` 130; unknown status 1.
- **Do-NOT guardrails:** Refuse a non-empty recording directory; do not construct UDP output in dry-run or bypass detector requirements. Interrupt handling relies on timed self-release.
- **Acceptance:** Script tests verify refusal, terminal fields and exit codes; T8 requires a live pinned-marker run.

---

## 10. Diagnostics (first-class deliverables, built early)

| ID | Script | Purpose | Acceptance |
|---|---|---|---|
| F-DIAG-1 | `diag_roi_viewer.py` | Live capture window with every `rois.yaml` region outlined + named. The tool for placing `minimap` and `nav_arrow_window`, and for seasonal re-checks. | Every named ROI visibly matches its region on the live HUD. **Complexity L.** |
| F-DIAG-2 | `diag_detector_tuner.py --detector <name>` | Live view of one detector: raw + debounced output for `roi_motion`, drawn boxes + confidences for `yolo`, pixel counts for `color_match`. Prints current YAML values so tuned numbers can be copied back into config (the tool never writes config). | For `minimap_motion`: standing still shows False, walking shows True, on screen in real time. **Complexity M.** |
| F-DIAG-3 | `diag_udp_echo.py --command <name>` | Loads buttons.yaml + command registry, fires one named command through `UDPXboxOutput`, prints the payload sent. The button-mapping truth test. | Each nav-milestone command produces the correct visible in-game act. **Complexity L.** |
| F-DIAG-4 | `capture_icons.py --roi <name> --out <season_dir>` | Grabs cropped template images from live capture on keypress into a season icons folder — the seasonal refresh capture tool (F-CFG-5). | A captured crop is immediately usable by TemplateMatchDetector. **Complexity L.** |
| F-DIAG-5 | `diag_combat_tuner.py` | Combat-focused live tuner for F-DET-4/F-DET-5/F-DET-7 inputs. Displays configured combat ROIs and detector telemetry: enemy health-bar presence + score, health-globe fill fraction + low-health verdict, screen mode and death evidence. Provides hotkey-adjustable thresholds/hysteresis for live experimentation and prints copy-ready YAML fragments; never writes config files directly. | In a live combat scene, operator can tune bar/globe/screen-mode thresholds until outputs are stable (no idle flicker, responsive under combat effects), then paste emitted YAML into detector configs and reproduce the same behavior on a replay clip. **Complexity M.** |
| F-DIAG-6 | `diag_list_capture_devices.py` | Prints `list_capture_devices("dshow")` (index, name, path) and, if `hardware.yaml` is present, marks which device `capture.device_name` resolves to, or states 0 / multiple matches. | Output matches Device Manager; marked device is the GC573. **Complexity L.** |
| F-DIAG-7 | `diag_console_wake.py --measure` / `--wake --i-am-not-playing` | Measures live-frame luma statistics to help choose the console-dark threshold, or explicitly invokes the IR wake path with the configured controller output and reports whether video returns. Wake mode is refused without the play-safety flag. | Awake and sleeping measurements show whether their luma ranges separate; wake mode reports whether video appeared after `wake_console()`. **Complexity L.** |

Shared guardrail for all diagnostics: read-only with respect to configs; no controller output except F-DIAG-3's single explicit command and F-DIAG-7's guarded wake action; safe to run while the game sits idle.

`scripts/probe_capture_indexes.py` and `scripts/live_capture_preview.py` gain `--device-name` (mutually exclusive with the existing index arguments).

---

## 11. Dependency Graph (build-order truth)

- FG-4 → F-CFG-* loaders → everything.
- FG-1 + F-DET-2 → nav_arrow detection → F-GS-3 → F-NAV-1/2.
- FG-2 → minimap_motion → F-NAV-3.
- F-CTL-1 → F-DIAG-3 → F-CTL-2 → F-NAV-1.
- FG-3 → recorded datasets → replay-testable acceptances (FG-1, FG-2, F-GS-3).
- F-DIAG-1 → F-CFG-2 values → every ROI-consuming detector.

BUILD_PLAN.md sequences phases along this graph.

- F-DET-9 → F-CBT-4.
- F-SRV-1 + F-CBT-4 + F-NAV-4 → F-ARB-1.
- F-ARB-1 → F-FLOW-3.

---

*End of FEATURE_SPECS.md. Next document: BUILD_PLAN.md.*
