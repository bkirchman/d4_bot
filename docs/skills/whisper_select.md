# Whisper select (WL-5A) — `processors/whisper_select.py`

**Job:** on the open map, find a Cull whisper worth doing, select it (Auto-Pin on), and verify the pin. Config: `configs/whisper_select.yaml` (`whisper_select:` section); it runs MapPanSkill for each visit.

**Flow:** rank fight-whisper candidates from `map_icons` by distance to the nearest unoccluded waypoint or city icon → VISIT (MapPanSkill to the icon) → READ the card (title, objective and expiry must agree over `field_agree_reads` reads) → DECIDE → SELECT (one A) → VERIFY the legend pin state (if it shows "unpinned" twice, press X once). Up to `max_visits` visits; rejected positions are remembered so they aren't revisited.

Optional survey mode records ranked candidates and their decisions without selecting; it stops after `survey_stop_after_accepts` accepts or `max_visits`. The loop config defaults this threshold to 1. Candidate positions follow the moving FAR map frame. With an evidence directory, the first FAR icon read produces one indexed JPEG. A target selection checks the surveyed title and can reuse a still-fresh matching hover card; otherwise it pans to that candidate.

**Accept rule (`decide()`):** the title starts with `title_prefix` ("Cull"), the objective matches `objective_pattern` ("Slay …: n/m"), and expiry ≥ `min_expiry_minutes` (8). Hours are parsed too. With `require_expiry`, an unreadable expiry is a reject.

**Reject reasons:** `title`, `objective`, `expiry_unread`, `expiry_short`.

**Outcomes:** `selected`, `surveyed`, `accepted_dry` (when `allow_select` is false), `no_whisper_found`, `pan_failed`, `card_changed`, `map_lost`, `pin_not_confirmed`, `select_not_confirmed`.

**Record:** `whisper_far` and `player_far` (FAR map px), `nearest_travel_kind` and `nearest_travel_distance`, `travel_mode` (`walk` when the player is within `walk_radius_px` (150) of the whisper and closer than any waypoint or city, else `teleport`), `pinned_by` (`auto` or `x`).

**Facts:** after A the card stays open (Track becomes Untrack) and the game nudges the map about 50 px. Fight-whisper icon thresholds are 0.50 (proposal) and 0.55 (plain); the real gate is the card OCR. Expiry digits are often unread (a known item).
