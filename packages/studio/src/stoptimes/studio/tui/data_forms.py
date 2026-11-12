"""Shared pieces of the Data forms: field rows, 422 mapping, local validation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import httpx
from pydantic import ValidationError
from stoptimes.studio.client import StudioError
from textual.app import ComposeResult
from textual.widget import Widget
from textual.widgets import Checkbox, Input, Select, Static

FieldErrors = dict[str, str]


def field_rows(prefix: str, name: str, hint: str = "", *, select: bool = False) -> ComposeResult:
    """Label, input (or select), error line: ids `P-name` and `eP-name`."""
    label = f"{name}  [dim]{hint}[/dim]" if hint else name
    yield Static(label, classes="field-label")
    if select:
        yield Select([], prompt="loading", id=f"{prefix}-{name}", allow_blank=True)
    else:
        yield Input(id=f"{prefix}-{name}")
    yield Static("", id=f"e{prefix}-{name}", classes="field-error")


def read_text(root: Widget, prefix: str, name: str) -> str:
    return root.query_one(f"#{prefix}-{name}", Input).value.strip()


def read_select(root: Widget, prefix: str, name: str) -> str:
    value = root.query_one(f"#{prefix}-{name}", Select).value
    return value if isinstance(value, str) else ""  # BLANK/NULL sentinels are not strings


def read_check(root: Widget, widget_id: str) -> bool:
    return root.query_one(f"#{widget_id}", Checkbox).value


def fill_select(root: Widget, widget_id: str, names: Iterable[str], empty: str) -> None:
    select = root.query_one(f"#{widget_id}", Select)
    options = [(n, n) for n in names]
    select.set_options(options)
    select.prompt = "choose" if options else empty


def show_errors(root: Widget, prefix: str, names: Iterable[str], errors: FieldErrors) -> None:
    for name in names:
        line = root.query_one(f"#e{prefix}-{name}", Static)
        line.update(errors.get(name, ""))


def model_errors(exc: ValidationError, names: Iterable[str]) -> FieldErrors:
    """A pydantic failure as ``{field: message}``; unknown locations are dropped."""
    known = set(names)
    out: FieldErrors = {}
    for item in exc.errors(include_url=False, include_context=False):
        loc = [str(p) for p in item.get("loc", ())]
        name = next((p for p in reversed(loc) if p in known), None)
        if name is not None:
            out[name] = _join(out.get(name), str(item.get("msg", "invalid")))
    return out


def _join(old: str | None, new: str) -> str:
    return new if old is None else f"{old}; {new}"


def http_errors(exc: BaseException, names: Iterable[str]) -> tuple[FieldErrors, str | None]:
    """Split a job-create 422 into per-field messages and a general line; (-, None) otherwise."""
    if not (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 422):
        return {}, None
    try:
        detail = exc.response.json().get("detail")
    except (ValueError, AttributeError):
        return {}, "the server rejected the job"
    if isinstance(detail, str):
        return {}, detail
    known = set(names)
    fields: FieldErrors = {}
    general: list[str] = []
    for item in detail if isinstance(detail, list) else []:
        msg = str(item.get("msg", "invalid")) if isinstance(item, dict) else str(item)
        loc = [str(p) for p in item.get("loc", [])] if isinstance(item, dict) else []
        name = next((p for p in reversed(loc) if p in known), None)
        if name is None:
            general.append(msg)
        else:
            fields[name] = _join(fields.get(name), msg)
    return fields, "; ".join(general) or (None if fields else "the server rejected the job")


def client_errors(exc: BaseException, names: Iterable[str]) -> tuple[FieldErrors, str | None]:
    """A refused request from the client (``StudioError`` 422) as field hints plus the message.

    The client flattens FastAPI's detail into one sentence, so a field is marked only when the
    sentence names it; the whole sentence is always returned for the status line.
    """
    if not (isinstance(exc, StudioError) and exc.status == 422):
        return {}, None
    text = str(exc)
    hits: Iterator[str] = (n for n in names if _mentions(text, n))
    return {n: text for n in hits}, text


def _mentions(text: str, name: str) -> bool:
    words = text.replace("'", " ").replace('"', " ").replace(",", " ").split()
    return name in words or name.replace("_", "-") in words


def put_if(config: dict[str, Any], key: str, value: Any) -> None:
    """Set ``config[key]`` only when the form value is not empty."""
    if value not in ("", None):
        config[key] = value
