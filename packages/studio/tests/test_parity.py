"""Parity manifest: every feature has a web page and a terminal screen, and the API is covered.

The web pages land in parallel with the API work, so a missing page is skipped with a message
unless STUDIO_PARITY_STRICT=1 (CI). The same goes for `tui_pending` features.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from stoptimes.studio.app import create_app

PACKAGE = Path(__file__).resolve().parents[1]
PAGES = PACKAGE.parents[1] / "web" / "app" / "pages"
STRICT = bool(os.environ.get("STUDIO_PARITY_STRICT"))
HTTP = {"get", "post", "put", "patch", "delete"}

MANIFEST: dict[str, Any] = yaml.safe_load((PACKAGE / "parity.yaml").read_text(encoding="utf-8"))
FEATURES: list[dict[str, Any]] = MANIFEST["features"]
IDS = [f["id"] for f in FEATURES]


@pytest.fixture(scope="module")
def operations() -> set[str]:
    schema = create_app().openapi()
    return {
        f"{method.upper()} {path}"
        for path, item in schema["paths"].items()
        for method in item
        if method in HTTP
    }


def web_candidates(web: str) -> list[Path]:
    """`x.vue` or `x/index.vue` for a manifest entry `x.vue` or `x/index.vue`."""
    stem = web.removesuffix("/index.vue").removesuffix(".vue")
    return [PAGES / f"{stem}.vue", PAGES / stem / "index.vue"]


def test_ids_are_unique() -> None:
    assert len(IDS) == len(set(IDS))


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_feature_has_both_uis(feature: dict[str, Any]) -> None:
    assert feature.get("web"), f"{feature['id']}: no web page"
    assert feature.get("tui"), f"{feature['id']}: no terminal screen"
    assert feature.get("title")
    assert isinstance(feature.get("api"), list)


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_web_page_exists(feature: dict[str, Any]) -> None:
    candidates = web_candidates(feature["web"])
    if any(p.is_file() for p in candidates):
        return
    message = f"{feature['id']}: web page missing ({' or '.join(str(p) for p in candidates)})"
    if STRICT:
        pytest.fail(message)
    pytest.skip(message + "; set STUDIO_PARITY_STRICT=1 to fail")


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_tui_screen_imports(feature: dict[str, Any]) -> None:
    module, _, name = feature["tui"].rpartition(".")
    try:
        screen = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError) as exc:
        message = f"{feature['id']}: {feature['tui']} does not import ({exc})"
        pending = feature.get("tui_pending")
        if pending and not STRICT:
            pytest.skip(f"{message}; pending: {pending}")
        pytest.fail(message)
    assert isinstance(screen, type)


@pytest.mark.parametrize("feature", FEATURES, ids=IDS)
def test_api_operations_exist(feature: dict[str, Any], operations: set[str]) -> None:
    missing = [op for op in feature["api"] if op not in operations]
    assert not missing, f"{feature['id']}: not in the OpenAPI schema: {missing}"


def test_every_api_operation_is_used(operations: set[str]) -> None:
    used = {op for f in FEATURES for op in f["api"]}
    allowed = {entry["op"] for entry in MANIFEST.get("unused_ok", [])}
    assert all(entry.get("reason") for entry in MANIFEST.get("unused_ok", []))
    api_ops = {op for op in operations if op.split(" ", 1)[1].startswith("/api/")}
    assert api_ops - used - allowed == set(), "operations used by no feature"
    assert not (allowed - api_ops), f"unused_ok lists unknown operations: {allowed - api_ops}"
    assert not (allowed & used), f"unused_ok lists used operations: {allowed & used}"
