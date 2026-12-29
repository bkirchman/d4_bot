# d4_bot docs

Short, current notes. Each one stays under about 4 KB, so it is cheap to read.

| File | Read it when |
|---|---|
| `architecture.md` | Every task. It covers layers, the skill pattern, timing, config, tests and the framework import surface. |
| `skills/<name>.md` | The task names that skill, or changes its code, config or outcomes. |
| `DECISIONS.md` | The task names an ADR, or you are about to change something an ADR decided. It is long, so search it and don't read it whole. |
| `archive/` | Only when a task tells you to. These files are the July to early-December design docs (ARCHITECTURE, FEATURE_SPECS, BUILD_PLAN). They are kept for history and no longer describe the code. |

Operational docs stay at the repo root: `CHEATSHEET.md` (run commands) and `TROUBLESHOOTING.md`.

## Keeping these current
- A change that adds, renames or removes a skill outcome, a config key or a stage transition updates that skill's note in the same commit.
- Notes describe what the code does now. History belongs in commit messages, and decisions belong in `DECISIONS.md`.
- When the code and a note disagree, the code wins. Fix the note.

## Skill index
| Skill | Code | Note |
|---|---|---|
| Whisper loop (orchestrator) | `processors/whisper_loop.py` | `skills/whisper_loop.md` |
| Rule planner and skill results | `planner.py`, `skill_result.py` | `skills/planner.md` |
| Town teleport | `processors/town_teleport.py`, `teleport_transition.py` | `skills/town_teleport.md` |
| Read favors | `processors/map_favors.py` | `skills/read_favors.md` |
| Turn-in | `processors/turnin.py`, `turnin_walk.py`, `turnin_reward.py` | `skills/turnin.md` |
| Map pan | `processors/map_pan.py`, `detectors/map_pan.py` | `skills/map_pan.md` |
| Whisper select | `processors/whisper_select.py` | `skills/whisper_select.md` |
| Waypoint teleport | `processors/waypoint_teleport.py`, `whisper_travel.py` | `skills/waypoint_teleport.md` |
| Travel to pin | `processors/travel.py`, `navigation.py` | `skills/travel.md` |
| Clear | `processors/clear.py`, `pursue.py`, `whisper_completion.py` | `skills/clear.md` |
| Combat | `processors/combat.py`, `combat/` | `skills/combat.md` |
| Helltide farm | `processors/helltide_farm.py`, `helltide_panel.py` | `skills/helltide_farm.md` |
| Minimap walls (offline) | `minimap_walls.py`, `scripts/diag_minimap_walls.py` | `skills/minimap_walls.md` |
