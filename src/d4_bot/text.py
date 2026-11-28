from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from difflib import SequenceMatcher
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from framework.contrib.config import load_layered_config
from framework.contrib.detection import DebouncedFlag
from framework.contrib.text import (
    Profile,
    ReadPolicy,
    ReadStatus,
    TextEngine,
    TextReader,
    TextRegion,
    TextResult,
    validate_profile,
)

from d4_bot.state import GameState


@dataclass(frozen=True, slots=True)
class PresenceGateConfig:
    presence_field: str
    frame_id_field: str
    enter_evaluations: int
    exit_evaluations: int

    def __post_init__(self) -> None:
        state_fields = {field.name for field in fields(GameState)}
        for name in ("presence_field", "frame_id_field"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value not in state_fields:
                raise ValueError(f"{name} must name a GameState field")
        DebouncedFlag(self.enter_evaluations, self.exit_evaluations)


@dataclass(frozen=True, slots=True)
class TextConfig:
    policy: ReadPolicy
    vocabulary_match_threshold: float
    profiles: Mapping[str, Profile]
    regions: Mapping[str, TextRegion]
    gates: Mapping[str, PresenceGateConfig]


def _mapping(value: Any, key: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"text config '{key}' must be a mapping")
    return value


def _required(mapping: Mapping[str, Any], key: str, parent: str) -> Any:
    if key not in mapping:
        raise ValueError(f"text config '{parent}' missing required key '{key}'")
    return mapping[key]


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_text_config(config_dir: str | Path, season: str) -> TextConfig:
    config_dir = Path(config_dir)
    merged = load_layered_config(config_dir / "text.yaml", config_dir / "seasons" / season / "overrides.yaml")
    override = _mapping(merged.get("text", {}), "text")
    values = _merge(merged, override)
    policy_data = _mapping(_required(values, "policy", "root"), "policy")
    policy = ReadPolicy(
        max_reads_per_second=_required(policy_data, "max_reads_per_second", "policy"),
        stall_budget_ms=_required(policy_data, "stall_budget_ms", "policy"),
    )
    threshold = _required(values, "vocabulary_match_threshold", "root")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("text config 'vocabulary_match_threshold' must be a finite number between 0 and 1")
    profiles_data = _mapping(_required(values, "profiles", "root"), "profiles")
    if not profiles_data:
        raise ValueError("text config 'profiles' must not be empty")
    profiles: dict[str, Profile] = {}
    for name, steps in profiles_data.items():
        if not isinstance(name, str) or not name or not isinstance(steps, list):
            raise ValueError(f"text config 'profiles.{name}' must be a named list")
        parsed = []
        for index, step in enumerate(steps):
            label = f"profiles.{name}[{index}]"
            step_data = _mapping(step, label)
            step_name = _required(step_data, "name", label)
            params = _required(step_data, "params", label)
            if set(step_data) != {"name", "params"}:
                raise ValueError(f"text config '{label}' has unexpected keys")
            parsed.append((step_name, params))
        try:
            profiles[name] = validate_profile(tuple(parsed))
        except ValueError as exc:
            raise ValueError(f"text config 'profiles.{name}': {exc}") from exc
    regions_data = _mapping(_required(values, "regions", "root"), "regions")
    if not regions_data:
        raise ValueError("text config 'regions' must not be empty")
    regions: dict[str, TextRegion] = {}
    for name, raw in regions_data.items():
        label = f"regions.{name}"
        if not isinstance(name, str) or not name:
            raise ValueError(f"text config '{label}' has invalid name")
        region = _mapping(raw, label)
        roi = _required(region, "roi", label)
        if not isinstance(roi, list) or len(roi) != 4:
            raise ValueError(f"text config '{label}.roi' must be [x, y, w, h]")
        profile_name = _required(region, "profile", label)
        if not isinstance(profile_name, str) or profile_name not in profiles:
            raise ValueError(f"text config '{label}.profile' references unknown profile {profile_name!r}")
        try:
            regions[name] = TextRegion(name, tuple(roi), profiles[profile_name], region.get("allowlist"))
        except ValueError as exc:
            raise ValueError(f"text config '{label}': {exc}") from exc
    gates_data = _mapping(values.get("gates", {}), "gates")
    gates: dict[str, PresenceGateConfig] = {}
    for name, raw in gates_data.items():
        label = f"gates.{name}"
        if name not in regions:
            raise ValueError(f"text config '{label}' references unknown region")
        gate = _mapping(raw, label)
        try:
            gates[name] = PresenceGateConfig(
                presence_field=_required(gate, "presence_field", label),
                frame_id_field=_required(gate, "frame_id_field", label),
                enter_evaluations=_required(gate, "enter_evaluations", label),
                exit_evaluations=_required(gate, "exit_evaluations", label),
            )
        except ValueError as exc:
            raise ValueError(f"text config '{label}': {exc}") from exc
    return TextConfig(
        policy, float(threshold), MappingProxyType(profiles), MappingProxyType(regions), MappingProxyType(gates)
    )


def load_vocabulary(path: str | Path) -> tuple[str, ...]:
    path = Path(path)
    with path.open(encoding="utf-8-sig") as file:
        names = yaml.safe_load(file)
    if not isinstance(names, list) or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError(f"vocabulary '{path}' must be a list of non-empty names")
    return tuple(names)


def build_text_reader(
    config: TextConfig,
    engine: TextEngine,
    *,
    suppress: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    gates: Mapping[str, Callable[[], bool]] | None = None,
) -> TextReader:
    """Build the synchronous reader; text is at least three frames old when read.

    Actions add another three frames, and cached text can be older still.
    """
    return TextReader(engine, config.regions, config.policy, suppress=suppress, clock=clock, gates=gates)


def make_presence_gate(
    state_provider: Callable[[], GameState | None],
    presence_field: str,
    frame_id_field: str,
    flag: DebouncedFlag,
) -> Callable[[], bool]:
    def gate() -> bool:
        state = state_provider()
        if state is None:
            return flag.value
        return flag.update(getattr(state, presence_field), getattr(state, frame_id_field))

    return gate


def build_text_gates(
    config: TextConfig,
    state_provider: Callable[[], GameState | None],
) -> dict[str, Callable[[], bool]]:
    return {
        name: make_presence_gate(
            state_provider,
            gate.presence_field,
            gate.frame_id_field,
            DebouncedFlag(gate.enter_evaluations, gate.exit_evaluations),
        )
        for name, gate in config.gates.items()
    }


def _normalize(value: str) -> str:
    return " ".join(value.split()).casefold()


class VocabularyMatcher:
    def __init__(self, names: Sequence[str], threshold: float) -> None:
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("vocabulary threshold must be a finite number between 0 and 1")
        if isinstance(names, str) or any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("vocabulary names must be non-empty strings")
        self._names = tuple((name, _normalize(name)) for name in names)
        if len({normalized for _, normalized in self._names}) != len(self._names):
            raise ValueError("vocabulary names must be unique after normalization")
        self._threshold = threshold

    def match(self, text: str) -> str | None:
        normalized = _normalize(text)
        if not normalized:
            return None
        best: str | None = None
        best_score = -1.0
        for name, candidate in self._names:
            score = SequenceMatcher(None, normalized, candidate).ratio()
            if score > best_score:
                best, best_score = name, score
        return best if best_score >= self._threshold else None


@dataclass(frozen=True, slots=True)
class TargetBarReading:
    """Parsed OCR with its source frame; text is at least three frames old when read.

    Actions add another three frames, and cached text can be older still.
    """

    name: str | None
    affixes: tuple[str, ...]
    unmatched: tuple[str, ...]
    raw: str | None
    status: ReadStatus
    frame_id: int
    source_frame_id: int | None


def parse_target_bar(result: TextResult, affixes: VocabularyMatcher) -> TargetBarReading:
    lines = [line for line in (result.text or "").splitlines() if line.strip()]
    matched = []
    unmatched = []
    for line in lines[1:]:
        name = affixes.match(line)
        if name is None:
            unmatched.append(line)
        else:
            matched.append(name)
    return TargetBarReading(
        name=lines[0].strip() if lines else None,
        affixes=tuple(matched),
        unmatched=tuple(unmatched),
        raw=result.text,
        status=result.status,
        frame_id=result.frame_id,
        source_frame_id=result.source_frame_id,
    )


def make_health_suppressor(state_provider: Callable[[], GameState | None]) -> Callable[[], bool]:
    def suppress() -> bool:
        state = state_provider()
        return state is not None and state.health_status == "LOW"

    return suppress
