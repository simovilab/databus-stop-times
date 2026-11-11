"""Plan view and the run modal: what a run would do, and starting it."""

from __future__ import annotations

from typing import Any

from rich.markup import escape
from stoptimes.studio.client import describe_error
from stoptimes.studio.schemas import ExperimentPlan, JobKind, TrainOptions, TrainRunConfig
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Button, Checkbox, Footer, Header, Static


def _value(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(v) for v in value) or "-"
    return "-" if value is None else str(value)


def plan_text(plan: ExperimentPlan) -> str:
    """The plan as readable sections: one block per key, one line per setting."""
    lines: list[str] = []
    for key, section in plan.plan.items():
        if isinstance(section, dict):
            lines.append(f"[b]{escape(key.upper())}[/b]")
            lines += [f"  {escape(k)}: {escape(_value(v))}" for k, v in section.items()]
        else:
            lines.append(f"[b]{escape(key.upper())}[/b]  {escape(_value(section))}")
        lines.append("")
    return "\n".join(lines).rstrip()


def facts_text(plan: ExperimentPlan) -> str:
    lines = [f"artifact id  [b]{escape(plan.artifact_id)}[/b]"]
    if plan.artifact_exists:
        lines.append("[b]already exists[/b]: a run needs overwrite")
    lines.append(f"registry  {escape(plan.registry.uri)} ({plan.registry.kind})")
    lines.append("can run  yes" if plan.can_run else f"can run  no: {escape(plan.reason or '')}")
    return "\n".join(lines)


def checks_text(plan: ExperimentPlan) -> str:
    if not plan.datasets:
        return ""
    rows = [
        f"  {escape(d.name)}: " + (f"found in {escape(d.where or '?')}" if d.found else "not found")
        for d in plan.datasets
    ]
    return "[b]DATASET CHECKS[/b]\n" + "\n".join(rows)


def block_reason(plan: ExperimentPlan | None, options: TrainOptions | None) -> str | None:
    """Why a run cannot start at all, in one line, or None."""
    if options is not None and not options.available:
        return options.reason or "Training is not available on this server."
    if plan is not None and not plan.can_run:
        return plan.reason or "This server cannot run training."
    return None


class PlanScreen(Screen):
    """`train run --dry-run` for a saved experiment, plus what a run would touch."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("t", "run", "Run"),
        Binding("r", "refresh", "Refresh"),
    ]

    def __init__(self, name: str) -> None:
        super().__init__()
        self.exp = name
        self.plan: ExperimentPlan | None = None
        self.options: TrainOptions | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Static(f"PLAN  {escape(self.exp)}", classes="micro-label")
            yield Static("loading...", id="plan-facts", classes="panel")
            yield Static("", id="plan-checks")
            yield Static("", id="plan-body")
        yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.action_refresh()

    def action_refresh(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="plan-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        client = self.app.client  # type: ignore[attr-defined]
        try:
            self.plan = await client.plan_experiment(self.exp)
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self.query_one("#plan-facts", Static).update("")
            status.update(f"cannot plan {self.exp}: {describe_error(exc)}")
            status.set_classes("status-err")
            return
        try:
            self.options = await client.train_options()
        except Exception:  # noqa: BLE001 - options only refine the run gate
            self.options = None
        plan = self.plan
        self.query_one("#plan-facts", Static).update(facts_text(plan))
        self.query_one("#plan-checks", Static).update(checks_text(plan))
        self.query_one("#plan-body", Static).update(plan_text(plan))
        reason = block_reason(plan, self.options)
        status.update(reason or "t starts a run")
        status.set_classes("status-warn" if reason else "")

    def action_run(self) -> None:
        run_experiment(self.app, self.exp, self.plan, self.options)


class RunModal(ModalScreen[Any]):
    """Confirm a training run. Dismisses with the new job, or None."""

    BINDINGS = [Binding("escape", "close", "Close")]

    def __init__(self, name: str, plan: ExperimentPlan | None, options: TrainOptions | None):
        super().__init__()
        self.exp = name
        self.plan = plan
        self.options = options
        self._busy = False

    def compose(self) -> ComposeResult:
        with Vertical(id="action-box", classes="panel"):
            yield Static("RUN TRAINING", classes="micro-label")
            yield Static("loading...", id="run-facts")
            yield Checkbox("Overwrite the existing artifact", id="run-overwrite")
            yield Checkbox("Log to the tracking server", id="run-track")
            yield Static("", id="action-result")
            with Horizontal(id="action-buttons"):
                yield Button("Start run", id="run-start", variant="warning", disabled=True)
                yield Button("Cancel", id="close-button")

    def on_mount(self) -> None:
        self.query_one("#run-overwrite").display = False
        self.query_one("#run-track").display = False
        self.run_worker(self._load(), group="run-load")

    async def _load(self) -> None:
        client = self.app.client  # type: ignore[attr-defined]
        try:
            if self.plan is None:
                self.plan = await client.plan_experiment(self.exp)
            if self.options is None:
                self.options = await client.train_options()
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            out = self.query_one("#action-result", Static)
            out.update(f"Cannot prepare the run: {describe_error(exc)}")
            out.set_classes("status-err")
            return
        self.query_one("#run-overwrite").display = self.plan.artifact_exists
        self.query_one("#run-track").display = bool(self.options.tracking)
        self._refresh()

    @property
    def reason(self) -> str | None:
        """Why Start is disabled, or None when it is allowed."""
        block = block_reason(self.plan, self.options)
        if block or self.plan is None:
            return block or "loading"
        if self.plan.artifact_exists and not self.query_one("#run-overwrite", Checkbox).value:
            return f"{self.plan.artifact_id} already exists: tick overwrite to replace it."
        return None

    def _refresh(self) -> None:
        facts = [f"Experiment [b]{escape(self.exp)}[/b]"]
        if self.plan is not None:
            facts.append(f"Artifact [b]{escape(self.plan.artifact_id)}[/b]")
        reason = self.reason
        if reason and reason != "loading":
            facts.append(f"[b]{escape(reason)}[/b]")
        self.query_one("#run-facts", Static).update("\n".join(facts))
        self.query_one("#run-start", Button).disabled = bool(reason) or self._busy

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        event.stop()
        self._refresh()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if event.button.id == "run-start" and self.reason is None and not self._busy:
            self._busy = True
            self._refresh()
            self.run_worker(self._start(), group="run-start", exclusive=True)
        elif event.button.id == "close-button":
            self.action_close()

    async def _start(self) -> None:
        config = TrainRunConfig(
            experiment=self.exp,
            overwrite=self.query_one("#run-overwrite", Checkbox).value,
            track=self.query_one("#run-track", Checkbox).value,
        )
        try:
            job = await self.app.client.create_job(  # type: ignore[attr-defined]
                JobKind.TRAIN_RUN, config.model_dump(), f"train {self.exp}"
            )
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._busy = False
            out = self.query_one("#action-result", Static)
            out.update(f"Not started: {describe_error(exc)}")
            out.set_classes("status-err")
            self._refresh()
            return
        self.dismiss(job)

    def action_close(self) -> None:
        self.dismiss(None)


def run_experiment(
    app: App, name: str, plan: ExperimentPlan | None = None, options: TrainOptions | None = None
) -> None:
    """Open the run modal (operators only); on success show the new job."""
    if not app.require_operator():  # type: ignore[attr-defined]
        return

    def after(job: object | None) -> None:
        if job is not None:
            from stoptimes.studio.tui.screens_jobs import JobDetailScreen

            app.push_screen(JobDetailScreen(job))  # type: ignore[arg-type]

    app.push_screen(RunModal(name, plan, options), after)
