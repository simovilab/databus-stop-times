"""Builder logic without widgets: form strings -> an edited copy of an experiment dict.

The builder never rebuilds an experiment. It edits a deep copy of what the server sent,
so keys it has no field for (a ParamRange, a future setting) pass through untouched.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Sequence
from typing import Any

from stoptimes.studio.schemas import EXPERIMENT_NAME_PATTERN

NAME_RE = re.compile(EXPERIMENT_NAME_PATTERN)
FALLBACK_TARGET = "arrival_delay_s"

# Which form field shows a problem whose `loc` (relative to the experiment) starts like this.
_DATA_FIELDS = {
    "sources": "sources", "datasets": "datasets", "start_date": "start",
    "end_date": "end", "routes": "routes",
}  # fmt: skip
_SPLIT_FIELDS = {
    "kind": "kind", "train_fraction": "train_fraction",
    "test_fraction": "test_fraction", "n_folds": "n_folds",
}  # fmt: skip
_TOP_FIELDS = {"name", "target", "seed", "features", "baselines"}


def split_csv(text: str) -> list[str]:
    return [p for p in (s.strip() for s in text.split(",")) if p]


def field_for(loc: Sequence[str]) -> str | None:
    """The form field a problem belongs to, or None when it needs the general list."""
    if not loc:
        return None
    head, sub = loc[0], (loc[1] if len(loc) > 1 else None)
    if head in _TOP_FIELDS:
        return head
    if head == "data":
        return _DATA_FIELDS.get(sub or "")
    if head == "model":
        return None if sub is None else ("family" if sub == "family" else "params")
    if head == "split":
        return _SPLIT_FIELDS.get(sub or "", "kind")
    if head == "outputs" and sub == "tags":
        return "tags"
    return None


def sort_problems(
    problems: Iterable[tuple[tuple[str, ...], str]],
) -> tuple[dict[str, str], list[str]]:
    """Split server problems into (message per field, general lines)."""
    fields: dict[str, str] = {}
    general: list[str] = []
    for loc, msg in problems:
        name = field_for(loc)
        if name is None:
            general.append(f"{'.'.join(loc)}: {msg}" if loc else msg)
        else:
            fields[name] = f"{fields[name]}; {msg}" if name in fields else msg
    return fields, general


def is_scalar(value: Any) -> bool:
    return isinstance(value, bool | int | float | str)


def parse_param(text: str, default: Any) -> tuple[Any, str | None]:
    """A parameter's text -> (value, error). Empty means "leave it out"."""
    text = text.strip()
    if not text:
        return None, None
    try:
        if isinstance(default, bool) or (default is None and text.lower() in ("true", "false")):
            if text.lower() not in ("true", "false"):
                return None, "must be true or false"
            return text.lower() == "true", None
        if isinstance(default, int):
            return int(text), None
        if isinstance(default, float):
            return float(text), None
        if default is None:
            for cast in (int, float):
                try:
                    return cast(text), None
                except ValueError:
                    continue
    except ValueError:
        return None, f"must be a {type(default).__name__}"
    return text, None


def param_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def merge_selection(existing: list[str], chosen: set[str], known: list[str]) -> list[str]:
    """Keep the order of `existing`, drop what was unticked, keep names the form does not
    offer, then append new ticks in the offered order."""
    kept = [n for n in existing if n in chosen or n not in known]
    return kept + [n for n in known if n in chosen and n not in kept]


def new_experiment(target: str, baselines: list[str]) -> dict[str, Any]:
    """The starting point of a new experiment: only what the form always shows."""
    return {
        "name": "",
        "target": target,
        "data": {"sources": [], "datasets": []},
        "model": {"family": "", "params": {}},
        "features": [],
        "split": {"kind": "time", "train_fraction": 0.8, "test_fraction": 0.2},
        "seed": 42,
        "outputs": {"tags": []},
        "baselines": list(baselines),
    }


def _put(box: dict[str, Any], key: str, value: Any) -> None:
    """Set a key, or drop it when the field was emptied."""
    if value in (None, "", []):
        box.pop(key, None)
    else:
        box[key] = value


def _number(text: str, cast: type, label: str, errors: dict[str, str], field: str) -> Any:
    text = text.strip()
    if not text:
        return None
    try:
        return cast(text)
    except ValueError:
        errors[field] = f"{label} must be a {'whole number' if cast is int else 'number'}"
        return None


def apply_form(
    base: dict[str, Any],
    values: dict[str, Any],
    editable_params: dict[str, Any],
    known_features: list[str],
    known_baselines: list[str],
    *,
    reset_params: bool,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return (a copy of `base` with the form applied, local errors by field).

    `values` holds strings for inputs, sets for features/baselines and
    `params: {name: text}`. `editable_params` maps each parameter the form shows to its
    default; other keys of `model.params` are left exactly as they were.
    """
    out = copy.deepcopy(base)
    errors: dict[str, str] = {}
    name = values["name"].strip()
    if not NAME_RE.match(name):
        errors["name"] = "letters, digits and . _ = - only, starting with a letter or digit"
    out["name"] = name
    out["target"] = values["target"].strip()
    if not out["target"]:
        errors["target"] = "required"

    data = out.setdefault("data", {})
    for field, key in (("sources", "sources"), ("datasets", "datasets")):
        data[key] = split_csv(values[field])
    _put(data, "start_date", values["start"].strip())
    _put(data, "end_date", values["end"].strip())
    _put(data, "routes", split_csv(values["routes"]))
    if not data["sources"] and not data["datasets"]:
        errors["sources"] = "name at least one source or dataset"

    model = out.setdefault("model", {})
    family = values["family"]
    if not family:
        errors["family"] = "required"
    model["family"] = family
    params = {} if reset_params else dict(model.get("params") or {})
    for pname, text in values["params"].items():
        value, err = parse_param(text, editable_params.get(pname))
        if err:
            errors[f"param:{pname}"] = err
        elif value is None:
            params.pop(pname, None)
        else:
            params[pname] = value
    model["params"] = params

    out["features"] = merge_selection(
        list(base.get("features") or []), values["features"], known_features
    )
    out["baselines"] = merge_selection(
        list(base.get("baselines") or []), values["baselines"], known_baselines
    )

    split = out.setdefault("split", {})
    split["kind"] = values["kind"]
    train = _number(values["train_fraction"], float, "train fraction", errors, "train_fraction")
    test = _number(values["test_fraction"], float, "test fraction", errors, "test_fraction")
    folds = _number(values["n_folds"], int, "folds", errors, "n_folds")
    if values["kind"] == "kfold":
        split.pop("train_fraction", None)
        split.pop("test_fraction", None)
        _put(split, "n_folds", folds)
    else:
        split.pop("n_folds", None)
        _put(split, "train_fraction", train)
        _put(split, "test_fraction", test)
    seed = _number(values["seed"], int, "seed", errors, "seed")
    if seed is not None:
        out["seed"] = seed
    outputs = out.setdefault("outputs", {})
    outputs["tags"] = split_csv(values["tags"])
    return out, errors
