# Turn-in (WL-4) — `processors/turnin.py`, `turnin_walk.py`, `turnin_reward.py`

**Job:** with 10 favors, teleport to Temis, walk to the Crow of the Tree, interact, and take a reward. Config: `configs/turnin.yaml`; detectors `minimap_crow`, `interact_label`, `interact_prompt`, `reward_dialog`.

**Flow:** TELEPORT (TeleportToTownSkill) → MOUNT (only if `mount.enabled`; it's off) → WALK → INTERACT (one A on the fresh label) → REWARD → VERIFY.

**Walk (mode `crow`, current):** a closed loop on the Crow's own minimap icon. It moves through `checkpoints` (icon offsets from the character, in minimap px) in 200 ms bursts. If there's no progress of `min_progress_px` within `progress_window_seconds`, the walk is blocked. If the icon is missing for `icon_lost_seconds`, the result is `icon_lost` or `crow_icon_missing`. Mode `timed` (open-loop `segments` plus a closed-loop `creep`) is legacy and kept only as a fallback.

**Reward:** the dialog has 3 or 4 rows. Pick starred first, else non-junk, else row 0. Navigate with the D-pad, then press A once.

**Outcomes:** `turnin_done`, `teleport_failed`, `mount_failed`, `crow_not_reached`, `prompt_not_found`, `reward_dialog_missing`, `reward_not_accepted`, `character_dead`, `timeout`.

**Facts:** the label is "Crow of the Tree (A) Interact". The Crow icon is purple only when favors are full, so the walk needs 10 favors. Live runs with 0 favors end at `reward_dialog_missing`, which counts as a pass for walk tests. Mounting pushes the character about 37 px left and 34 px down and then coasts, which is why the walk is done on foot.
