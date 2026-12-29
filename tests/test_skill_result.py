from types import SimpleNamespace

from d4_bot.skill_result import to_skill_result


def test_result_lookup_and_unmapped():
    child = SimpleNamespace(favors=5)
    result = to_skill_result("FAVORS", child, "favors_read", 2, 8, 1.5)
    assert (result.status, result.retryable, result.facts, result.evidence) == ("ok", False, {"favors": 5}, ())
    unknown = to_skill_result("TOWN", child, "new_outcome", 2, 8, 1.5)
    assert (unknown.status, unknown.retryable, unknown.facts) == ("failed", False, {"unmapped": True})


def test_survey_result_and_retryability(tmp_path):
    import json
    from d4_bot.skill_result import OUTCOMES

    evidence = tmp_path / "survey_1.jpg"
    child = SimpleNamespace(survey=[{"position_far": (1, 2), "accepted": True}], evidence_path=evidence)
    result = to_skill_result("SELECT", child, "surveyed", 1, 2, 0.1)
    assert result.status == "ok" and not result.retryable
    assert result.facts == {"candidates": [{"position_far": [1, 2], "accepted": True}]}
    assert result.evidence == (str(evidence),)
    json.dumps(result.facts, allow_nan=False)
    for stage, outcomes in OUTCOMES.items():
        for outcome, (status, retryable) in outcomes.items():
            assert retryable == ((outcome == "left_world" and stage in ("TRAVEL", "CLEAR"))
                                 or (status == "failed" and stage != "TURN_IN"))


def test_stage_facts_and_statuses_are_json_safe():
    import dataclasses
    import json

    child = SimpleNamespace(record={"whisper": {"title": "Cull", "expiry_minutes": 12, "travel_mode": "walk"},
                                    "waypoint": {"travel_title": "Town"}, "seed_bearing": (1.0, 2.0)},
                            select=SimpleNamespace(visits=2, rejects=[{"reason": "expiry_unread"}]))
    result = to_skill_result("SELECT", child, "walk", 1, 4, 2.0)
    assert result.facts == {"whisper_title": "Cull", "expiry_minutes": 12, "travel_mode": "walk",
                            "travel_title": "Town", "seed_bearing": [1.0, 2.0], "visits": 2,
                            "reject_count": 1, "rejects": [{"reason": "expiry_unread", "expiry_minutes": None}]}
    json.dumps(dataclasses.asdict(result), allow_nan=False)
    assert to_skill_result("TRAVEL", child, "left_world", 1, 2, 1).status == "aborted"
    assert to_skill_result("TRAVEL", child, "left_world", 1, 2, 1).retryable
    assert not to_skill_result("TURN_IN", child, "timeout", 1, 2, 1).retryable
    assert not to_skill_result("TOWN", child, "in_town", 1, 2, 1).retryable
    assert to_skill_result("SELECT", child, "unknown", 1, 2, 1).facts == {"unmapped": True}


def test_farm_outcomes_and_facts():
    child = SimpleNamespace(cinders_start=100, cinders_end=500, deaths=2, town_outcome="in_town")
    for outcome, status in (("cinder_target", "ok"), ("time_cap", "ok"), ("helltide_over", "ok"),
                            ("no_progress", "failed"), ("too_many_deaths", "failed"),
                            ("revive_failed", "failed"), ("left_world", "aborted")):
        result = to_skill_result("FARM", child, outcome, 1, 2, 1)
        assert result.status == status
        assert result.facts == {"cinders_start": 100, "cinders_end": 500, "deaths": 2, "town_outcome": "in_town"}


def test_processor_outcomes_are_mapped():
    import ast
    from pathlib import Path

    from d4_bot.skill_result import OUTCOMES

    root = Path(__file__).resolve().parents[1] / "src" / "d4_bot"
    modules = {
        "processors/town_teleport.py": ("TOWN", "TURN_IN"),
        "processors/map_favors.py": ("FAVORS", "TURN_IN"),
        "processors/turnin.py": ("TURN_IN",),
        "processors/whisper_select.py": ("SELECT",),
        "processors/waypoint_teleport.py": ("SELECT",),
        "processors/whisper_travel.py": ("SELECT",),
        "processors/travel.py": ("TRAVEL", "CLEAR"),
        "processors/navigation.py": ("TRAVEL", "CLEAR"),
        "processors/clear.py": ("CLEAR",),
        "processors/helltide_farm.py": ("FARM",),
        "processors/combat.py": ("TRAVEL", "CLEAR"),
        "recovery.py": ("TRAVEL", "CLEAR"),
    }

    def strings(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value
        elif isinstance(node, ast.IfExp):
            yield from strings(node.body)
            yield from strings(node.orelse)

    missing = []
    for filename, stages in modules.items():
        tree = ast.parse((root / filename).read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            values = []
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in ("_finish", "_terminate"):
                    values.extend(node.args)
                values.extend(keyword.value for keyword in node.keywords if keyword.arg == "terminal_status")
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any((isinstance(target, ast.Name) and target.id in ("outcome", "_terminal_status")) or
                       (isinstance(target, ast.Attribute) and target.attr in ("outcome", "_terminal_status"))
                       for target in targets):
                    values.append(node.value)
            for value in values:
                for outcome in strings(value):
                    missing.extend((filename, stage, outcome) for stage in stages if outcome not in OUTCOMES[stage])
    assert not missing, missing