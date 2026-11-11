"""The experiment builder: a form over one saved experiment (port of `train ui`)."""

from __future__ import annotations

import copy
from typing import Any

from stoptimes.studio.client import ExperimentRejected, describe_error
from stoptimes.studio.schemas import FamilyOption, TrainOptions
from stoptimes.studio.tui import builder_form as bf
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import Screen
from textual.suggester import SuggestFromList
from textual.widgets import Footer, Header, Input, Select, SelectionList, Static

TEXT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("target", "target", "what to predict; pick a suggestion or type another"),
    ("sources", "sources", "comma-separated source ids"),
    ("datasets", "datasets", "comma-separated dataset names"),
    ("start", "start date", "YYYY-MM-DD, optional"),
    ("end", "end date", "YYYY-MM-DD, optional"),
    ("routes", "routes", "comma-separated, empty means all routes"),
)
SPLIT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("train_fraction", "train fraction", "time and trip splits"),
    ("test_fraction", "test fraction", "time and trip splits"),
    ("n_folds", "folds", "k-fold splits"),
)
ERROR_FIELDS = (
    "name", "target", "sources", "datasets", "start", "end", "routes", "family", "params",
    "features", "kind", "train_fraction", "test_fraction", "n_folds", "seed", "tags", "baselines",
)  # fmt: skip
GENERAL = "Ctrl+S saves   Esc back (unsaved changes are dropped)"


def _say(widget: Static, text: str, css: str = "") -> None:
    widget.update(text)
    widget.set_classes(css)


class BuilderScreen(Screen):
    """Edit or create one experiment. Ctrl+S saves with PUT; the server has the last word."""

    BINDINGS = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("ctrl+s", "save", "Save"),
    ]

    def __init__(self, name: str | None = None) -> None:
        super().__init__()
        self.exp = name
        self.options: TrainOptions | None = None
        self.base: dict[str, Any] = bf.new_experiment(bf.FALLBACK_TARGET, [])
        self._opened_family = ""
        self._families: dict[str, FamilyOption] = {}
        self._param_names: list[str] = []
        self._feature_groups: list[list[str]] = []
        self._known_features: list[str] = []
        self._known_baselines: list[str] = []
        self._loading = True
        self._params_family = ""
        self._saving = False

    # Layout ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll(id="create-form"):
            yield Static("EXPERIMENT" if self.exp else "NEW EXPERIMENT", classes="micro-label")
            yield Static("", id="builder-note")
            yield from self._label("name", "name", "file name and artifact id; fixed once saved")
            yield Input(id="f-name", max_length=128)
            yield Static("", id="e-name", classes="field-error")
            for key, label, hint in TEXT_FIELDS:
                yield from self._label(key, label, hint)
                yield Input(id=f"f-{key}")
                yield Static("", id=f"e-{key}", classes="field-error")
            yield from self._label("family", "model family", "its parameters appear below")
            yield Select([], prompt="loading families", id="f-family", allow_blank=True)
            yield Static("", id="e-family", classes="field-error")
            yield Vertical(id="params-box")
            yield Static("", id="e-params", classes="field-error")
            yield from self._label("features", "features", "grouped by tag")
            yield Vertical(id="features-box")
            yield Static("", id="e-features", classes="field-error")
            yield from self._label("kind", "split", "how the data is divided")
            yield Select(
                [(k, k) for k in ("time", "trip", "kfold")], id="f-kind", allow_blank=False
            )
            yield Static("", id="e-kind", classes="field-error")
            for key, label, hint in SPLIT_FIELDS:
                yield from self._label(key, label, hint)
                yield Input(id=f"f-{key}")
                yield Static("", id=f"e-{key}", classes="field-error")
            yield from self._label("seed", "seed", "integer")
            yield Input(id="f-seed", type="integer")
            yield Static("", id="e-seed", classes="field-error")
            yield from self._label("tags", "tags", "comma-separated, optional")
            yield Input(id="f-tags")
            yield Static("", id="e-tags", classes="field-error")
            yield from self._label("baselines", "baselines", "reported next to the model")
            yield SelectionList[str](id="f-baselines")
            yield Static("", id="e-baselines", classes="field-error")
            yield Static("", id="builder-problems", classes="field-error")
            yield Static(GENERAL, classes="micro-label")
        yield Static("", id="status-line")
        yield Footer()

    @staticmethod
    def _label(key: str, label: str, hint: str) -> ComposeResult:
        yield Static(f"{label}  [dim]{hint}[/dim]", classes="field-label")

    # Loading -----------------------------------------------------------------

    def on_mount(self) -> None:
        self.run_worker(self._load(), exclusive=True, group="builder-load")

    async def _load(self) -> None:
        status = self.query_one("#status-line", Static)
        try:
            self.options = await self.app.client.train_options()  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - the form still works with free text
            _say(status, f"options unavailable: {describe_error(exc)}", "status-warn")
        opts = self.options
        if self.exp:
            try:
                doc = await self.app.client.get_experiment(self.exp)  # type: ignore[attr-defined]
            except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
                _say(status, f"cannot open {self.exp}: {describe_error(exc)}", "status-err")
                return
            self.base = copy.deepcopy(doc.experiment)
        else:
            target = opts.targets[0].name if opts and opts.targets else bf.FALLBACK_TARGET
            self.base = bf.new_experiment(target, opts.default_baselines if opts else [])
        self._opened_family = str((self.base.get("model") or {}).get("family") or "")
        if opts is not None:
            note = opts.reason if not opts.available else None
            _say(self.query_one("#builder-note", Static), note or "", "status-warn")
        await self._fill()
        self._loading = False

    async def _fill(self) -> None:
        opts, base = self.options, self.base
        data, split = base.get("data") or {}, base.get("split") or {}
        self._families = {f.name: f for f in (opts.families if opts else [])}
        self.query_one("#f-name", Input).value = str(base.get("name") or "")
        self.query_one("#f-name", Input).disabled = bool(self.exp)
        target = self.query_one("#f-target", Input)
        target.suggester = SuggestFromList([t.name for t in opts.targets] if opts else [])
        target.value = str(base.get("target") or "")
        self._set("sources", ", ".join(data.get("sources") or []))
        self._set("datasets", ", ".join(data.get("datasets") or []))
        self._set("start", str(data.get("start_date") or ""))
        self._set("end", str(data.get("end_date") or ""))
        self._set("routes", ", ".join(data.get("routes") or []))
        names = list(self._families)
        if self._opened_family and self._opened_family not in names:
            names.append(self._opened_family)
        family = self.query_one("#f-family", Select)
        family.set_options([(n, n) for n in names])
        family.prompt = "choose a family" if names else "no families available"
        if self._opened_family:
            family.value = self._opened_family
        kinds = list(opts.split_kinds if opts else ["time", "trip", "kfold"])
        kind = str(split.get("kind") or kinds[0])
        if kind not in kinds:
            kinds.append(kind)
        kind_select = self.query_one("#f-kind", Select)
        kind_select.set_options([(k, k) for k in kinds])
        kind_select.value = kind
        for key in ("train_fraction", "test_fraction", "n_folds"):
            self._set(key, bf.param_text(split.get(key)))
        self._set("seed", str(base.get("seed", 42)))
        self._set("tags", ", ".join((base.get("outputs") or {}).get("tags") or []))
        await self._fill_params(self._opened_family, keep_existing=True)
        await self._fill_features()
        await self._fill_baselines()

    def _set(self, key: str, value: str) -> None:
        self.query_one(f"#f-{key}", Input).value = value

    # Parameters --------------------------------------------------------------

    async def _fill_params(self, family: str, *, keep_existing: bool) -> None:
        box = self.query_one("#params-box", Vertical)
        self._params_family = family
        await box.remove_children()
        self._param_names = []
        option = self._families.get(family)
        existing = (self.base.get("model") or {}).get("params") or {}
        if not keep_existing:
            existing = {}
        widgets: list[Static | Input] = []
        for param in option.params if option else []:
            # A parameter the file does not set stays unset (the family default applies); the
            # default is shown as the placeholder, never written.
            current = existing.get(param.name)
            if not bf.is_scalar(current) and current is not None:
                widgets.append(Static(f"{param.name}  [dim]{current} (kept as is)[/dim]"))
                continue
            hint = param.description or param.type_hint
            shown = f"  [dim]{hint}[/dim]" if hint else ""
            widgets.append(Static(f"  {param.name}{shown}", classes="field-label"))
            placeholder = (
                f"default {bf.param_text(param.default)}" if param.default is not None else ""
            )
            widgets.append(
                Input(
                    bf.param_text(current),
                    placeholder=placeholder,
                    id=f"p-{len(self._param_names)}",
                )
            )
            widgets.append(Static("", id=f"ep-{len(self._param_names)}", classes="field-error"))
            self._param_names.append(param.name)
        known = {p.name for p in option.params} if option else set()
        for key, value in existing.items():
            if key not in known:
                widgets.append(Static(f"  {key}  [dim]{value} (kept as is)[/dim]"))
        if widgets:
            await box.mount(*widgets)

    async def on_select_changed(self, event: Select.Changed) -> None:
        event.stop()
        if self._loading or event.select.id != "f-family" or event.value is Select.BLANK:
            return
        if str(event.value) == self._params_family:
            return
        await self._fill_params(str(event.value), keep_existing=event.value == self._opened_family)

    # Features and baselines --------------------------------------------------

    async def _fill_features(self) -> None:
        box = self.query_one("#features-box", Vertical)
        await box.remove_children()
        chosen = set(self.base.get("features") or [])
        groups: dict[str, list[str]] = {}
        for feature in self.options.features if self.options else []:
            groups.setdefault(sorted(feature.tags)[0] if feature.tags else "other", []).append(
                feature.name
            )
        self._known_features = [n for names in groups.values() for n in names]
        self._feature_groups = []
        widgets: list[Static | SelectionList[str]] = []
        for index, (tag, names) in enumerate(sorted(groups.items())):
            self._feature_groups.append(names)
            widgets.append(Static(tag, classes="micro-label"))
            lst = SelectionList[str](*[(n, n, n in chosen) for n in names], id=f"feat-{index}")
            lst.styles.height = min(len(names), 8) + 2
            widgets.append(lst)
        extra = [n for n in self.base.get("features") or [] if n not in self._known_features]
        if extra:
            widgets.append(Static(f"[dim]kept as is: {', '.join(extra)}[/dim]"))
        if not widgets:
            widgets.append(Static("[dim]no features offered by the server[/dim]"))
        await box.mount(*widgets)

    async def _fill_baselines(self) -> None:
        opts = self.options
        known = [b.name for b in opts.baselines] if opts else []
        chosen = set(self.base.get("baselines") or [])
        self._known_baselines = known
        lst = self.query_one("#f-baselines", SelectionList)
        lst.clear_options()
        lst.add_options([(n, n, n in chosen) for n in known])
        lst.styles.height = max(2, min(len(known), 6) + 2)

    # Collecting and saving ---------------------------------------------------

    def _values(self) -> dict[str, Any]:
        def text(key: str) -> str:
            return self.query_one(f"#f-{key}", Input).value

        family = self.query_one("#f-family", Select).value
        features: set[str] = set()
        for index in range(len(self._feature_groups)):
            features.update(self.query_one(f"#feat-{index}", SelectionList).selected)
        kind = self.query_one("#f-kind", Select).value
        return {
            **{k: text(k) for k in ("name", "target", "sources", "datasets", "start", "end")},
            **{k: text(k) for k in ("routes", "train_fraction", "test_fraction", "n_folds")},
            **{k: text(k) for k in ("seed", "tags")},
            "family": "" if family is Select.BLANK else str(family),
            "kind": "time" if kind is Select.BLANK else str(kind),
            "features": features,
            "baselines": set(self.query_one("#f-baselines", SelectionList).selected),
            "params": {
                name: self.query_one(f"#p-{i}", Input).value
                for i, name in enumerate(self._param_names)
            },
        }

    def _show(self, fields: dict[str, str], general: list[str]) -> None:
        for key in ERROR_FIELDS:
            _say(self.query_one(f"#e-{key}", Static), fields.get(key, ""), "field-error")
        for i, name in enumerate(self._param_names):
            _say(self.query_one(f"#ep-{i}", Static), fields.get(f"param:{name}", ""), "field-error")
        _say(self.query_one("#builder-problems", Static), "\n".join(general), "field-error")

    def action_save(self) -> None:
        if self._loading or self._saving or not self.app.require_operator():  # type: ignore[attr-defined]
            return
        values = self._values()
        reset = values["family"] != self._opened_family
        edited, errors = bf.apply_form(
            self.base, values, self._editable_params(values["family"]),
            self._known_features, self._known_baselines, reset_params=reset,
        )  # fmt: skip
        status = self.query_one("#status-line", Static)
        if errors:
            self._show(errors, [])
            _say(status, "fix the marked fields", "status-err")
            return
        self._saving = True
        _say(status, "saving", "")
        self.run_worker(self._put(edited), exclusive=True, group="builder-save")

    def _editable_params(self, family: str) -> dict[str, Any]:
        option = self._families.get(family)
        defaults = {p.name: p.default for p in option.params} if option else {}
        return {n: defaults.get(n) for n in self._param_names}

    async def _put(self, edited: dict[str, Any]) -> None:
        status = self.query_one("#status-line", Static)
        try:
            doc = await self.app.client.put_experiment(edited["name"], edited)  # type: ignore[attr-defined]
        except ExperimentRejected as exc:
            self._saving = False
            fields, general = bf.sort_problems(exc.problems)
            self._show(fields, general)
            _say(status, "the server did not accept it: fix the problems shown", "status-err")
            return
        except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
            self._saving = False
            _say(status, f"not saved: {describe_error(exc)}", "status-err")
            return
        self._saving = False
        self.exp = doc.name
        self.base = copy.deepcopy(doc.experiment)
        self._opened_family = str((self.base.get("model") or {}).get("family") or "")
        self.query_one("#f-name", Input).disabled = True
        self._show({}, [])
        _say(status, f"saved {doc.name}", "status-ok")
