"""The model card: facts, scores by horizon, the card's markdown, and promote."""

from __future__ import annotations

from typing import Any

from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import ModelDetail, RegistryInfo
from stoptimes.studio.tui import access, fmt
from stoptimes.studio.tui.screens_actions import PromoteModal
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.widgets import DataTable, Footer, Header, Markdown, Static

MAX_LISTED = 8


def _short(items: list[str], limit: int = MAX_LISTED) -> str:
    more = f" +{len(items) - limit} more" if len(items) > limit else ""
    return ", ".join(items[:limit]) + more if items else "-"


def _pairs(values: dict[str, Any], limit: int = MAX_LISTED) -> str:
    return _short([f"{k}={v}" for k, v in values.items()], limit)


def facts_text(d: ModelDetail) -> str:
    s = d.summary
    pinned = ", ".join(f"{p.source}:{p.pin}" for p in s.pinned_as) or "not pinned"
    return "\n".join(
        [
            f"[b]{s.artifact_id}[/b]   {s.family}   {fmt.routes_label(s.scope, s.routes)}",
            f"created {fmt.day(s.created)}   target {d.target}   format {d.format}   "
            f"test MAE {fmt.seconds(s.metric)} s",
            f"pinned as: {pinned}",
            f"data: {_pairs(d.data)}",
            f"features ({len(d.features)}): {_short(d.features)}",
            f"params: {_pairs(d.params)}",
            f"location: {d.location}",
        ]
    )


class ModelCardScreen(Screen):
    """One model in full. `p` promotes it for an operator."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("p", "promote", "Promote"),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(
        self, artifact_id: str, registry: RegistryInfo | None, source: str | None = None
    ) -> None:
        super().__init__()
        self.artifact_id = artifact_id
        self.registry = registry
        self.source = source
        self.detail: ModelDetail | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Static("loading...", id="card-facts", classes="panel")
            yield Static("", id="card-actions")
            yield Static("", id="card-curve")
            yield Static("SCORES BY HORIZON (MAE, seconds)", classes="micro-label")
            yield DataTable(id="scores-table", cursor_type="none", zebra_stripes=False)
            yield Markdown("", id="card-markdown")
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(DataTable).add_columns("Horizon", "n", "MAE s", "RMSE s", "Median s", "")
        self._show_actions()
        self.action_refresh()

    def action_refresh(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="card-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            detail = await self.app.client.get_model(self.artifact_id)  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            status.update(f"cannot load this model: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        status.update("")
        self.detail = detail
        self.query_one("#card-facts", Static).update(facts_text(detail))
        self._fill_scores(detail)
        await self._show_curve()
        text = detail.card or "_This model has no card._"
        await self.query_one(Markdown).update(text)

    async def _show_curve(self) -> None:
        try:
            curve = (await self.app.client.get_model_curve(self.artifact_id)).curve  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - the curve is a bonus; the card stands without it
            curve = None
        line = fmt.curve_line(curve)
        self.query_one("#card-curve", Static).update(f"training: {line}" if line else "")

    def _fill_scores(self, detail: ModelDetail) -> None:
        table = self.query_one(DataTable)
        table.clear()
        rows = detail.scores_by_horizon
        top = max((r.mae_s for r in rows), default=0.0)
        for r in rows:
            table.add_row(
                fmt.horizon_label(r.horizon_min_s, r.horizon_max_s), str(r.n), fmt.seconds(r.mae_s),
                fmt.seconds(r.rmse_s), fmt.seconds(r.median_ae_s), fmt.bar(r.mae_s, top),
            )  # fmt: skip
        if not rows:
            table.add_row("no scores recorded", "", "", "", "", "")

    # Promote -----------------------------------------------------------------

    def _block(self) -> str | None:
        return access.registry_block(self.app.me, self.registry)  # type: ignore[attr-defined]

    def _show_actions(self) -> None:
        reason = self._block()
        line = f"Promote (p): unavailable. {reason}" if reason else "Promote (p): pin this model."
        widget = self.query_one("#card-actions", Static)
        widget.update(line)
        widget.set_classes("status-warn" if reason else "")

    def action_promote(self) -> None:
        reason = self._block()
        if reason:
            self.notify(reason, severity="warning")
            return
        sources = self._known_sources()
        self.app.push_screen(
            PromoteModal(self.artifact_id, self.source or self._default_source(), sources),
            self._after_promote,
        )

    def _default_source(self) -> str | None:
        return self.detail.summary.source_id if self.detail else None

    def _known_sources(self) -> list[str]:
        return [self.source] if self.source else []

    def _after_promote(self, result: object | None) -> None:
        if result is not None:
            self.action_refresh()
