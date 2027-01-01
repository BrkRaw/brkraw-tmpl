"""The "Templates" window of brkraw-viewer: list, open, register, export and import.

Only Tk lives here; what is shown and what is done with files is decided by
:mod:`brkraw_tmpl.window_model`. The viewer is used through ``app.viewer_api``;
``app.state.dataset.path`` is read to leave an open dataset without a chosen scan alone.
"""

from __future__ import annotations

import tkinter as tk
import weakref
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
from tkinter import font as tkfont
from typing import Any, Callable, List, Optional, Sequence

from . import window_model as model

_POLL_MS = 50
_PLANE_PIXELS = 220
_NIFTI = (("NIfTI images", "*.nii *.nii.gz"), ("All files", "*"))
_ALL = (("All files", "*"),)
_ZIP = (("Exported templates", "*.zip"), ("All files", "*"))
_COLUMNS = (
    ("name", "Name", 14), ("species", "Species", 9), ("version", "Version", 8),
    ("resolution", "Resolution (mm)", 20), ("atlases", "Atlases", 14),
)
_SEXES = ("", "male", "female", "mixed")
_CLOSED, _OPENED = "\u25b8", "\u25be"  # the arrows of the viewer's own foldable parts


class _Session:
    """What outlives the panel: the work, what was opened, the form and the folder."""

    def __init__(self) -> None:
        self.work = model.Work()
        self.opened: Optional[model.Opened] = None
        self.panel: Optional["TemplatePanel"] = None
        self.form: Optional["RegisterWindow"] = None
        self.adding: Optional["AddImageWindow"] = None
        self.folder: Optional[str] = None

    def run(self, widget: tk.Misc, label: str, work: Callable[[], Any], done: Callable) -> bool:
        """Start a work; its result is dropped when ``widget`` is closed by then."""
        root = widget.nametowidget(".")

        def finished(result: Any, error: Optional[BaseException]) -> None:
            if _exists(widget):
                done(result, error)

        def poll() -> None:
            if not self.work.poll():
                root.after(_POLL_MS, poll)

        if not self.work.start(label, work, finished):
            return False
        root.after(_POLL_MS, poll)
        return True

    def lost(self, opened: model.Opened) -> None:
        """The viewer closed or replaced the template; the panel may be closed by now."""
        if self.opened is not opened:
            return
        self.opened = None
        if self.panel is not None and _exists(self.panel):
            self.panel.template_gone(opened.data.title)


_SESSIONS: "weakref.WeakKeyDictionary[Any, _Session]" = weakref.WeakKeyDictionary()


def _exists(widget: tk.Misc) -> bool:
    try:
        return bool(widget.winfo_exists())
    except tk.TclError:
        return False


def _linespace(widget: tk.Misc) -> int:
    return tkfont.nametofont("TkDefaultFont", root=widget).metrics("linespace")


class _Tooltip:
    """The full text of a widget that may cut it."""

    def __init__(self, widget: tk.Misc, text: Callable[[Any], str]) -> None:
        self.widget, self.text = widget, text
        self.window: Optional[tk.Toplevel] = None
        self.shown = ""
        widget.tooltip = self  # type: ignore[attr-defined]
        widget.bind("<Motion>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<Destroy>", self.hide, add="+")

    def show(self, event: Any) -> None:
        text = self.text(event)
        if text == self.shown and self.window is not None:
            return
        self.hide()
        if not text:
            return
        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)
        tk.Label(
            self.window, text=text, justify="left", wraplength=500, background="#ffffe0",
            foreground="black", relief="solid", borderwidth=1,
        ).pack()
        self.window.wm_geometry(f"+{event.x_root + 12}+{event.y_root + 16}")
        self.shown = text

    def hide(self, _event: Any = None) -> None:
        window, self.window, self.shown = self.window, None, ""
        if window is not None:
            try:
                window.destroy()
            except tk.TclError:
                pass


def _wrapping(parent: tk.Misc, **options: Any) -> ttk.Label:
    """A label that wraps to the width it gets."""
    label = ttk.Label(parent, justify="left", anchor="w", wraplength=300, **options)

    def fit(event: Any) -> None:
        width = max(event.width - 6, 50)
        if int(str(label.cget("wraplength"))) != width:
            label.configure(wraplength=width)

    label.bind("<Configure>", fit)
    return label


def _show_end(entry: ttk.Entry, variable: tk.StringVar) -> None:
    """Keep the end of a path, the file name, in sight."""

    def end(editing: bool) -> None:
        if not _exists(entry):
            return
        # Somebody typing in the middle of the path keeps seeing the cursor.
        if editing and entry.focus_get() == entry and entry.index("insert") < entry.index("end"):
            return
        entry.xview_moveto(1.0)

    variable.trace_add("write", lambda *_: entry.after_idle(end, True))
    entry.bind("<Configure>", lambda _e: entry.after_idle(end, False), add="+")
    entry.bind("<FocusOut>", lambda _e: end(False), add="+")


def _fit_start(text: str, font: tkfont.Font, width: int) -> str:
    """``text`` cut at its start so that it is at most ``width`` pixels wide."""
    if width <= 1 or font.measure(text) <= width:
        return text
    low, high = 0, len(text)  # the number of characters kept at the end
    while low < high:
        middle = (low + high + 1) // 2
        if font.measure("..." + text[-middle:]) <= width:
            low = middle
        else:
            high = middle - 1
    return "..." + text[len(text) - low:]


def _fit_end(text: str, font: tkfont.Font, width: int) -> str:
    """``text`` cut at its end so that it is at most ``width`` pixels wide."""
    if width <= 1 or font.measure(text) <= width:
        return text
    low, high = 0, len(text)  # the number of characters kept at the start
    while low < high:
        middle = (low + high + 1) // 2
        if font.measure(text[:middle] + "...") <= width:
            low = middle
        else:
            high = middle - 1
    return text[:low] + "..."


class _Flow(ttk.Frame):
    """Children in equal columns, as many as fit into the width."""

    def __init__(self, parent: tk.Misc, sticky: str = "ew") -> None:
        super().__init__(parent)
        self.sticky = sticky
        self.items: List[tk.Misc] = []
        self._columns = 0
        self.bind("<Configure>", lambda event: self.arrange(event.width))

    def add(self, items: Sequence[tk.Misc]) -> None:
        self.items = list(items)
        self.arrange(self.winfo_width(), new=True)

    def arrange(self, width: int, new: bool = False) -> None:
        if not self.items:
            return
        cell = max(item.winfo_reqwidth() for item in self.items) + 6
        count = max(1, min(len(self.items), width // cell)) if width > 1 else 3
        if count == self._columns and not new:
            return
        for column in range(max(self._columns, count)):
            self.columnconfigure(column, uniform="flow" if column < count else "")
        self._columns = count
        for index, item in enumerate(self.items):
            item.grid(row=index // count, column=index % count, padx=3, pady=3, sticky=self.sticky)


class _Scrolled(ttk.Frame):
    """``body`` takes the width of the window and scrolls up and down."""

    def __init__(self, parent: tk.Misc, width: int, height: int) -> None:
        super().__init__(parent)
        background = ttk.Style(self).lookup("TFrame", "background")
        self.canvas = tk.Canvas(self, width=width, height=height, highlightthickness=0)
        if background:
            self.canvas.configure(background=background)
        bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = ttk.Frame(self.canvas, padding=6)
        item = self.canvas.create_window(0, 0, window=self.body, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(item, width=e.width))
        self.body.bind("<Configure>", self._region)

    def _region(self, _event: Any = None) -> None:
        self.canvas.configure(scrollregion=(0, 0, 0, self.body.winfo_reqheight()))

    def wheel(self) -> None:
        """Let the mouse wheel scroll over everything in the body but lists and texts."""
        widgets = [self.canvas, self.body]
        while widgets:
            widget = widgets.pop()
            widgets.extend(widget.winfo_children())
            if isinstance(widget, (tk.Text, tk.Listbox, ttk.Treeview, ttk.Combobox)):
                continue
            for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(sequence, self._turn)

    def _turn(self, event: Any) -> None:
        up = event.num == 4 or getattr(event, "delta", 0) > 0
        if self.body.winfo_reqheight() > self.canvas.winfo_height():
            self.canvas.yview_scroll(-3 if up else 3, "units")


class _Text(ttk.Frame):
    """Read-only wrapped text with a scroll bar; no room and no frame while it is empty.

    It is laid out with ``grid``.
    """

    def __init__(self, parent: tk.Misc, lines: int) -> None:
        super().__init__(parent)
        self.text = tk.Text(self, height=lines, width=20, wrap="word", font="TkDefaultFont")
        bar = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=bar.set, state="disabled")
        bar.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)

    def set(self, value: str) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", value)
        self.text.configure(state="disabled")
        self.grid() if value else self.grid_remove()

    def get(self) -> str:
        return self.text.get("1.0", "end-1c")


class _Busy(ttk.Frame):
    """A moving bar and what is being done; nothing while idle."""

    def __init__(self, parent: tk.Misc) -> None:
        super().__init__(parent)
        self.bar = ttk.Progressbar(self, mode="indeterminate", length=120)
        self.label = _wrapping(self)
        self.columnconfigure(1, weight=1)
        self.running = False

    def show(self, label: Optional[str]) -> None:
        if label is not None:
            self.label.configure(text=label)
            if not self.running:
                self.bar.grid(row=0, column=0, padx=(0, 6))
                self.label.grid(row=0, column=1, sticky="ew")
                self.bar.start(15)
        elif self.running:
            self.bar.stop()
            self.bar.grid_remove()
            self.label.grid_remove()
            self.configure(height=1)
        self.running = label is not None


def _enable(widget: ttk.Widget, enabled: bool) -> None:
    widget.state(["!disabled"] if enabled else ["disabled"])


class TemplatePanel(ttk.Frame):
    """The content of the "Templates" window."""

    def __init__(self, parent: tk.Misc, app: Any, session: _Session, root: Any = None) -> None:
        super().__init__(parent)
        self.app, self.api = app, app.viewer_api
        self.session, self.library = session, root
        self.rows: List[model.Row] = []
        self.shown: List[model.Row] = []
        self.selected: Optional[model.Row] = None
        self._want: Optional[tuple] = None
        self._refresh_wanted = True
        self._loaded = False
        self._choice_key: Optional[tuple] = None
        self._image_choices: List[str] = []
        session.panel = self
        self._build()
        session.work.listeners.append(self._work_changed)
        self.after_idle(self._work_changed)

    # ---- widgets ----

    def _build(self) -> None:
        self.scrolled = _Scrolled(self, width=730, height=470)
        self.scrolled.pack(fill="both", expand=True)
        body = self.scrolled.body
        body.columnconfigure(0, weight=1)

        top = ttk.Frame(body)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)
        ttk.Label(top, text="Filter:").grid(row=0, column=0, padx=(0, 4))
        self.filter = tk.StringVar(self)
        self.filter_entry = ttk.Entry(top, textvariable=self.filter, width=10)
        self.filter_entry.grid(row=0, column=1, sticky="ew")
        _Tooltip(self.filter_entry, lambda _e: self.filter.get())
        self.all_versions = tk.BooleanVar(self, False)
        ttk.Checkbutton(
            top, text="All versions", variable=self.all_versions, command=self.show_rows
        ).grid(row=0, column=2, padx=6)
        self.refresh_button = ttk.Button(top, text="Refresh", command=self.refresh)
        self.refresh_button.grid(row=0, column=3)
        self.filter.trace_add("write", lambda *_: self.show_rows())

        self.empty = _wrapping(body)
        self.empty.grid(row=1, column=0, sticky="ew")
        self.empty.grid_remove()

        table = ttk.Frame(body)
        table.grid(row=2, column=0, sticky="ew", pady=4)
        table.columnconfigure(0, weight=1)
        style = ttk.Style(self)
        style.configure("Tmpl.Treeview", rowheight=_linespace(self) + 6)
        self.tree = ttk.Treeview(
            table, columns=[key for key, _, _ in _COLUMNS], show="headings", height=4,
            selectmode="browse", style="Tmpl.Treeview",
        )
        unit = tkfont.nametofont("TkDefaultFont", root=self).measure("0")
        for key, title, chars in _COLUMNS:
            self.tree.heading(key, text=title, anchor="w")
            self.tree.column(key, width=chars * unit, minwidth=4 * unit, stretch=True)
        self.tree.tag_configure("bad", foreground="gray")
        across = ttk.Scrollbar(table, orient="horizontal", command=self.tree.xview)
        down = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(xscrollcommand=across.set, yscrollcommand=down.set)
        self.tree.grid(row=0, column=0, sticky="ew")
        down.grid(row=0, column=1, sticky="ns")
        across.grid(row=1, column=0, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._selection_changed())
        _Tooltip(self.tree, self._cell_text)

        self.buttons_row = _Flow(body)
        self.buttons_row.grid(row=3, column=0, sticky="ew")
        self.buttons = {}
        for key, text, command in (
            ("open", "Open", self.open), ("close", "Close", self.close_template),
            ("register", "Register...", self.open_form),
            ("add_image", "Add image...", self.open_add_image),
            ("export", "Export...", self.export),
            ("import", "Import...", self.import_file), ("verify", "Verify", self.verify),
            ("remove", "Remove", self.remove),
        ):
            self.buttons[key] = ttk.Button(self.buttons_row, text=text, command=command)
        self.buttons_row.add(list(self.buttons.values()))
        self.buttons["refresh"] = self.refresh_button
        for key, button in self.buttons.items():
            _Tooltip(button, lambda _e, key=key: self._need(key))

        choices = ttk.Frame(body)
        choices.grid(row=4, column=0, sticky="ew")
        choices.columnconfigure(1, weight=1)
        self.resolution_label = ttk.Label(choices, text="Resolution:")
        self.resolution = ttk.Combobox(choices, state="readonly", width=20)
        self.atlas_label = ttk.Label(choices, text="Atlas:")
        self.atlas = ttk.Combobox(choices, state="readonly", width=20)
        for row, (label, box) in enumerate(
            ((self.resolution_label, self.resolution), (self.atlas_label, self.atlas))
        ):
            label.grid(row=row, column=0, sticky="w", padx=(0, 4), pady=2)
            box.grid(row=row, column=1, sticky="ew", pady=2)
            _Tooltip(box, lambda _e, box=box: box.get())
        self.resolution.bind("<<ComboboxSelected>>", lambda _e: self._resolution_changed())
        self.atlas.bind("<<ComboboxSelected>>", lambda _e: self.change_atlas())
        ttk.Frame(choices, height=1).grid(row=2, column=0)

        self.busy = _Busy(body)
        self.busy.grid(row=5, column=0, sticky="ew")
        self.message = _Text(body, 3)
        self.message.grid(row=6, column=0, sticky="ew", pady=4)
        self.message.set("")
        self.details = _Text(body, 7)
        self.details.grid(row=7, column=0, sticky="ew")
        self.details.set("")
        self.scrolled.wheel()
        self._show_choices()

    def _cell_text(self, event: Any) -> str:
        item = self.tree.identify_row(event.y)
        column = self.tree.identify_column(event.x)
        if not item or not column:
            return ""
        return str(self.shown[int(item)].cells()[int(column[1:]) - 1])

    def _need(self, key: str) -> str:
        """What a gray button requires."""
        opened = self.session.opened is not None
        return model.button_needs(self.selected, self.session.work.busy, opened)[key]

    # ---- state ----

    def _work_changed(self) -> bool:
        if not _exists(self):
            return False
        self.busy.show(self.session.work.label)
        if self._refresh_wanted and not self.session.work.busy:
            self.refresh()
        self.update_buttons()
        return True

    def update_buttons(self) -> None:
        busy = self.session.work.busy
        states = model.button_states(self.selected, busy, self.session.opened is not None)
        for key, button in self.buttons.items():
            _enable(button, states[key])
        for box in (self.resolution, self.atlas):
            box.state(["disabled"] if busy else ["!disabled", "readonly"])

    def show_rows(self) -> None:
        self.shown = model.visible_rows(self.rows, self.filter.get(), self.all_versions.get())
        key = self.selected.key if self.selected else None
        self.tree.delete(*self.tree.get_children())
        for index, row in enumerate(self.shown):
            self.tree.insert(
                "", "end", iid=str(index), values=row.cells(), tags=("bad",) if row.error else ()
            )
        text = model.list_message(self.rows, self.shown) if self._loaded else ""
        self.empty.configure(text=text)
        self.empty.grid() if text else self.empty.grid_remove()
        self.selected = None
        if key is not None:
            self.choose(key)
        self._selection_changed()

    def choose(self, key: tuple) -> None:
        """Select the entry (species, name, version), or the newest version shown of the name."""
        found = [i for i, row in enumerate(self.shown) if row.key == key]
        found = found or [i for i, row in enumerate(self.shown) if row.key[:2] == key[:2]]
        if found:
            self.tree.selection_set(str(found[-1]))
            self.tree.see(str(found[-1]))
            self.selected = self.shown[found[-1]]

    def _selection_changed(self) -> None:
        chosen = self.tree.selection()
        row = self.shown[int(chosen[0])] if chosen else None
        self.selected = row
        self.details.set(model.details_text(row))
        choices = row.image_choices if row else []
        named = row is not None and row.metadata.get("underlays")
        self.resolution_label.configure(text="Image:" if named else "Resolution:")
        # choose() can set self.selected before the tree delivers its event.
        key = row.key if row else None
        if key != self._choice_key or choices != self._image_choices:
            self._choice_key, self._image_choices = key, choices
            self.resolution.configure(values=choices)
            if choices:
                self.resolution.current(0)
            else:
                self.resolution.set("")
        self._show_choices()
        self.update_buttons()

    def _show_choices(self) -> None:
        opened = self.session.opened
        atlases = list(opened.data.atlases) if opened else []
        if len(atlases) > 1:
            self.atlas.configure(values=atlases)
            self.atlas.set(opened.atlas or "")
        else:
            self.atlas.configure(values=[])
            self.atlas.set("")
        for shown, widgets in (
            (len(self._image_choices) > 1, (self.resolution_label, self.resolution)),
            (len(atlases) > 1, (self.atlas_label, self.atlas)),
        ):
            for widget in widgets:
                widget.grid() if shown else widget.grid_remove()

    def say(self, text: str) -> None:
        self.message.set(text)

    def template_gone(self, title: str) -> None:
        """Show that nothing is opened; a message about something else stays."""
        if self.message.get() in (f"Opened {title}.", model.COVERED_TEXT):
            self.say("")
        self._show_choices()
        self.update_buttons()

    def _run(self, label: str, work: Callable[[], Any], done: Callable[[Any], None],
             after_error: bool = False) -> None:
        def finished(result: Any, error: Optional[BaseException]) -> None:
            if error is None:
                done(result)
                return
            self.say(model.error_text(error))
            if after_error:
                self._refresh_wanted = True

        self.session.run(self, label, work, finished)

    # ---- actions ----

    def refresh(self) -> None:
        if self.session.work.busy:
            return
        self._refresh_wanted = False

        def done(rows: List[model.Row]) -> None:
            self.rows, self._loaded = rows, True
            wanted = next((r for r in rows if r.key == self._want), None)
            self._want = None
            if wanted is not None:  # show the new entry, whatever hides it
                self.selected = wanted
                if not wanted.newest:
                    self.all_versions.set(True)
                if not model.visible_rows([wanted], self.filter.get(), True):
                    self.filter.set("")
            self.show_rows()

        self._run("Reading the library...", lambda: model.read_library(self.library), done)

    def _reload(self, text: str, key: Optional[tuple] = None) -> None:
        self.say(text)
        self._want = key
        self._refresh_wanted = True

    def open(self) -> None:
        row = self.selected
        if row is None or row.error or not row.version:
            return
        order = row.image_order
        chosen = max(self.resolution.current(), 0)
        resolution = order[chosen] if chosen < len(order) else chosen
        self.say("")
        try:
            refusal = model.open_refusal(self.api, self.app.state.dataset.path)
        except Exception as exc:
            refusal = f"The viewer did not open the template: {model.error_text(exc)}"
        if refusal:
            self.say(refusal)
            return
        self._run(
            "Comparing and reading the files...",
            lambda: model.load_open(row, resolution, self.library), self._show,
        )

    def _show(self, data: model.OpenData) -> None:
        """Put the loaded template into the viewer, as the viewer is now."""
        try:
            refusal = model.open_refusal(self.api, self.app.state.dataset.path)
            if refusal:
                self.say(refusal)
                return
            foreign = model.foreign_external(self.api, self.session.opened)
            if foreign and not messagebox.askyesno(
                "Replace the image", model.replace_question(foreign), parent=self
            ):
                return
            self._close_shown()
            self.session.opened = model.open_in_viewer(
                self.api, data, self.app.state.dataset.path, replace=bool(foreign)
            )
            self.session.opened.on_lost = self.session.lost
            self.say(f"Opened {data.title}.")
        except Exception as exc:  # the viewer refuses with its own words
            self.say(f"The viewer did not open the template: {model.error_text(exc)}")
        self._show_choices()

    def _resolution_changed(self) -> None:
        opened = self.session.opened
        row = self.selected
        title = f"template {row.species}/{row.name} {row.version}" if row else ""
        if opened and opened.ours and opened.data.title == title:
            self.open()

    def change_atlas(self) -> None:
        opened = self.session.opened
        if opened is None or self.session.work.busy or not self.atlas.get():
            return
        try:
            model.set_atlas(self.api, opened, self.atlas.get())
        except Exception as exc:
            self.say(f"The viewer did not show the atlas: {model.error_text(exc)}")

    def _close_shown(self) -> None:
        opened, self.session.opened = self.session.opened, None
        if opened is not None:
            model.close_in_viewer(self.api, opened)

    def close_template(self) -> None:
        refusal = model.close_refusal(self.session.opened)
        if refusal:
            self.say(refusal)
            return
        try:
            self._close_shown()
            self.say("")
        except Exception as exc:
            self.say(f"The viewer did not close the template: {model.error_text(exc)}")
        self._show_choices()
        self.update_buttons()

    def open_form(self) -> None:
        form = self.session.form
        if form is not None and _exists(form):
            form.deiconify()
            form.lift()
            return
        self.session.form = RegisterWindow(self, self.session, self.library)

    def open_add_image(self) -> None:
        row = self.selected
        if row is None or row.error or not row.version:
            return
        window = self.session.adding
        if window is not None and _exists(window):
            window.deiconify()
            window.lift()
            return
        self.session.adding = AddImageWindow(
            self, self.session, row, model.next_version(self.rows, row), self.library
        )

    def added(self, key: tuple, text: str) -> None:
        if _exists(self):
            self._reload(text, key)
            self._work_changed()

    def registered(self, key: tuple) -> None:
        if _exists(self):
            self._reload(f"Registered {key[0]}/{key[1]} version {key[2]}.", key)
            self._work_changed()

    def _folder(self) -> dict:
        return {"initialdir": self.session.folder} if self.session.folder else {}

    def export(self) -> None:
        row = self.selected
        if row is None:
            return
        folder = filedialog.askdirectory(
            parent=self, title="Export to the folder", **self._folder()
        )
        if not folder:
            return
        self.session.folder = folder
        self.say("")
        self._run("Exporting...", lambda: model.run_export(row, folder, self.library), self.say)

    def import_file(self) -> None:
        source = filedialog.askopenfilename(
            parent=self, title="Import a template", filetypes=_ZIP, **self._folder()
        )
        if not source:
            return
        self.session.folder = _parent_folder(source)
        self.say("")
        self._run(
            "Importing...", lambda: model.run_import(source, self.library),
            lambda result: self._reload(result[1], result[0]),
        )

    def verify(self) -> None:
        row = self.selected
        if row is not None:
            self._run("Comparing the files...", lambda: model.run_verify(row, self.library), self.say)

    def remove(self) -> None:
        row = self.selected
        if row is None or row.error or not row.version or not messagebox.askyesno(
            "Remove template", model.remove_question(row), parent=self
        ):
            return
        self._run(
            "Removing...", lambda: model.run_remove(row, self.library), self._reload,
            after_error=True,
        )


def _parent_folder(path: str) -> str:
    return str(Path(path).parent)


class RegisterWindow(tk.Toplevel):
    """The registration form, in a window of its own."""

    # The argument of library.register, its label, an example.
    _DETAILS = (
        ("strain", "Strain", ""), ("age", "Age", "for example 12 weeks"),
        ("weight", "Weight", "for example 300 g"), ("sex", "Sex", ""), ("version", "Version", ""),
        ("source", "Source", ""), ("license", "License", ""),
        ("authors", "Authors", "one per line"), ("references", "References", "one per line"),
    )

    def __init__(self, panel: TemplatePanel, session: _Session, root: Any = None) -> None:
        super().__init__(panel.nametowidget("."))
        self.session, self.library = session, root
        self.form = model.Form()
        self.variables: dict = {}
        self.texts: dict = {}
        self.inputs: List[tk.Misc] = []
        self.atlas_rows: List[dict] = []
        self.details_open = False
        self._atlas_count = 0
        self._groups: List[ttk.Frame] = []  # the grids that share their columns
        self._bold = tkfont.nametofont("TkDefaultFont", root=self).copy()
        self._bold.configure(weight="bold")
        self.images: List[str] = []
        self.info: List[dict] = []  # what is entered for each image, beside its path
        self.row = 0  # the chosen image
        self.default = 0
        self._loading = False  # while the entries of the chosen image are written
        self._optional: dict = {}  # the widgets of the rows that are not always shown
        self._filled = model.Filled()  # the name of the template
        self._filling = False  # while the form itself writes an entry
        self._photos: List[tk.PhotoImage] = []
        self.title("Register a template")
        self.minsize(760, 480)
        self.geometry("760x640")
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._build()
        self._show_names()
        session.work.listeners.append(self._work_changed)
        self._work_changed()

    # ---- widgets ----

    def _build(self) -> None:
        session = self.session
        bottom = ttk.Frame(self, padding=6)
        bottom.pack(side="bottom", fill="x")
        bottom.columnconfigure(0, weight=1)
        self.busy = _Busy(bottom)
        self.busy.grid(row=0, column=0, sticky="ew")
        self.message = _Text(bottom, 2)
        self.message.grid(row=1, column=0, sticky="ew", pady=2)
        self.message.set("")
        self.requires = _wrapping(bottom)
        self.requires.grid(row=2, column=0, sticky="ew", pady=2)
        row = _Flow(bottom)
        row.grid(row=3, column=0, sticky="ew")
        self.check_button = ttk.Button(row, text="Check", command=self.check)
        self.register_button = ttk.Button(row, text="Register", command=self.submit)
        self.close_button = ttk.Button(row, text="Close", command=self.close)
        row.add([self.check_button, self.register_button, self.close_button])
        _Tooltip(self.check_button, lambda _e: self.form.check_need(session.work.busy))
        _Tooltip(
            self.register_button,
            lambda _e: self.form.register_need(session.work.busy, self._atlas_numbers()),
        )

        self.scrolled = _Scrolled(self, width=720, height=400)
        self.scrolled.pack(side="top", fill="both", expand=True)
        body = self.scrolled.body
        body.columnconfigure(0, weight=1)

        self._heading(body, 0, "Template")
        ttk.Label(body, text="* Required", foreground="gray").grid(row=0, column=0, sticky="e")
        fields = self.fields = self._group(body)
        fields.grid(row=1, column=0, sticky="ew")
        self._label(fields, 0, "Image *")
        self.image_list = tk.Listbox(
            fields, height=3, width=10, font="TkDefaultFont", exportselection=False
        )
        self.image_list.grid(row=0, column=1, rowspan=2, sticky="nsew", pady=2)
        _Tooltip(self.image_list, self._image_text)
        self.image_list.bind("<Configure>", lambda _e: self._list_images(), add="+")
        self.image_list.bind("<<ListboxSelect>>", lambda _e: self._choose_row())
        self._button(fields, 0, "Add...", self.add_images)
        self._button(fields, 1, "Remove", self.remove_image)
        # The modality, name and default of the chosen image.
        self._entry_row(fields, 2, "suffix", "Modality", "not a BIDS name")
        self._entry_row(fields, 3, "image_name", "Image name *")
        self.default_image = tk.BooleanVar(self, False)
        self.default_box = ttk.Checkbutton(
            fields, text="Default image, shown first", variable=self.default_image,
            command=self._set_default,
        )
        self.default_box.grid(row=4, column=1, sticky="w", pady=2)
        self._optional["default"] = (fields, 4, [self.default_box])
        self._path_row(fields, 5, "Mask", "mask", _NIFTI)
        self._entry_row(fields, 6, "name", "Name *")
        self._entry_row(fields, 7, "species", "Species *")

        self._heading(body, 2, "Atlases")
        self.atlas_frame = ttk.Frame(body)
        self.atlas_frame.grid(row=3, column=0, sticky="ew")
        self.atlas_frame.columnconfigure(0, weight=1)
        ttk.Frame(self.atlas_frame, height=1).grid(row=0, column=0)
        below = self._group(body)
        below.grid(row=4, column=0, sticky="ew")
        self.add_atlas_button = self._button(below, 0, "Add atlas", self.add_atlas)

        self.details_button = ttk.Button(body, command=self.toggle_details)
        self.details_button.grid(row=5, column=0, sticky="w", pady=(12, 2))
        details = self.details = self._group(body)
        details.grid(row=6, column=0, sticky="ew")
        for index, (key, label, example) in enumerate(self._DETAILS):
            self._entry_row(details, index, key, label, example)
        for index, (key, label) in enumerate(
            (("source", "Image source"), ("license", "Image license"),
             ("references", "Image references")), len(self._DETAILS)
        ):
            self._entry_row(details, index, f"image_{key}", label)
        self._align()
        details.grid_remove()
        self._watch(self._filled, "name", self.variables["name"])

        self.findings = _Text(body, 6)
        self.findings.grid(row=7, column=0, sticky="ew", pady=4)
        self.findings.set("")

        view = ttk.Frame(body)
        view.grid(row=8, column=0, sticky="ew", pady=(8, 0))
        view.columnconfigure(1, weight=1)
        self.preview_label = ttk.Label(view, text="Atlas shown:")
        self.preview_atlas = ttk.Combobox(view, state="readonly", width=20)
        self.preview_label.grid(row=0, column=0, padx=(0, 6))
        self.preview_atlas.grid(row=0, column=1, sticky="ew")
        self.preview_atlas.bind("<<ComboboxSelected>>", lambda _e: self.draw())
        _Tooltip(self.preview_atlas, lambda _e: self.preview_atlas.get())
        self.planes = _Flow(view, sticky="n")
        self.planes.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.confirm = tk.BooleanVar(self, False)
        self.confirm_box = ttk.Checkbutton(
            view, text="The orientation is right", variable=self.confirm, command=self._confirmed
        )
        self.confirm_box.grid(row=2, column=0, columnspan=2, sticky="w")
        _Tooltip(self.confirm_box, lambda _e: self.form.confirm_need(session.work.busy))
        self.scrolled.wheel()

    def _heading(self, body: ttk.Frame, row: int, text: str) -> None:
        """The small heading of a group, with a gap to the group above."""
        ttk.Label(body, text=text, font=self._bold).grid(
            row=row, column=0, sticky="w", pady=(12 if row else 0, 2)
        )

    def _group(self, parent: tk.Misc, framed: bool = False) -> ttk.Frame:
        """A grid of names, fields and buttons; the same inner edges with and without a frame."""
        group = ttk.Frame(
            parent, padding=8, borderwidth=1, relief="solid" if framed else "flat"
        )
        group.columnconfigure(1, weight=1)
        self._groups.append(group)
        return group

    @staticmethod
    def _label(group: ttk.Frame, row: int, text: str, sticky: str = "w") -> None:
        ttk.Label(group, text=text).grid(row=row, column=0, sticky=sticky, padx=(0, 6), pady=2)

    def _button(self, group: ttk.Frame, row: int, text: str, command: Callable) -> ttk.Button:
        button = ttk.Button(group, text=text, command=command)
        button.grid(row=row, column=2, sticky="ew", padx=(6, 0), pady=2)
        _Tooltip(button, lambda _e: "" if self.form.can_edit() else model.RUNNING_NEED)
        self.inputs.append(button)
        return button

    def _entry_row(
        self, group: ttk.Frame, row: int, key: str, label: str, note: str = ""
    ) -> None:
        """A name and its field; a gray note stands right of the field."""
        long = key.endswith(("authors", "references"))
        self._label(group, row, label, "nw" if long else "w")
        cell = ttk.Frame(group)
        cell.grid(row=row, column=1, sticky="ew", pady=2)
        cell.columnconfigure(0, weight=1)
        if long:
            widget: tk.Misc = tk.Text(cell, height=2, width=4, font="TkDefaultFont")
            widget.bind("<<Modified>>", self._text_changed)
            self.texts[key] = widget
            _Tooltip(widget, lambda _e: widget.get("1.0", "end-1c"))
        else:
            variable = self._variable(key, "T2w" if key == "suffix" else "")
            if key in ("sex", "suffix"):
                widget = ttk.Combobox(
                    cell, textvariable=variable, width=4,
                    state="readonly" if key == "sex" else "normal",
                    values=list(_SEXES if key == "sex" else model.CONTRASTS),
                )
                # The wheel scrolls the form; it would replace the entry by one of the list.
                for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                    widget.bind(sequence, self._wheel_over_choice)
            else:
                widget = ttk.Entry(cell, textvariable=variable, width=4)
            _Tooltip(widget, lambda _e: variable.get())
        widget.grid(row=0, column=0, sticky="ew")
        self.inputs.append(widget)
        if note:
            shown = ttk.Label(cell, text=note, foreground="gray")
            shown.grid(row=0, column=1, padx=(6, 0))
            if key == "suffix":  # its room is kept, so that the field does not move
                cell.columnconfigure(1, minsize=shown.winfo_reqwidth() + 6)
                self.contrast_note = shown
        if key.startswith("image_"):
            self._optional[key] = (group, row, list(group.grid_slaves(row=row)))

    def _wheel_over_choice(self, event: Any) -> str:
        self.scrolled._turn(event)
        return "break"

    def toggle_details(self) -> None:
        self.details_open = not self.details_open
        self.details.grid() if self.details_open else self.details.grid_remove()
        self._show_names()

    def _show_names(self) -> None:
        """The texts that follow the entries: titles of atlases and details, the note."""
        for number, record in enumerate(self.atlas_rows, 1):
            name = " ".join(self.variables[record["keys"][0]].get().split())
            record["title"] = f"Atlas {number}: {name}" if name else f"Atlas {number}"
            self._fit_title(record)
        arrow = _OPENED if self.details_open else _CLOSED
        title = model.details_title(self.entries(), self.details_open)
        self.details_button.configure(text=f"{arrow} {title}")
        self.contrast_note.configure(text=model.contrast_note(self.variables["suffix"].get()))

    def _fit_title(self, record: dict) -> None:
        label = record["label"]
        label.configure(text=_fit_end(record["title"], self._bold, label.winfo_width() - 2))

    def _variable(self, key: str, value: str = "") -> tk.StringVar:
        variable = tk.StringVar(self, value)
        self.variables[key] = variable
        variable.trace_add("write", lambda *_: self._changed())
        return variable

    def _watch(self, filled: model.Filled, key: str, variable: tk.StringVar) -> None:
        """Every change that the form does not make itself makes the entry the user's."""
        variable.trace_add("write", lambda *_: None if self._filling else filled.keep(key))

    def _write(self, variable: tk.StringVar, value: str) -> None:
        """The form fills an entry itself."""
        if value != variable.get():
            self._filling = True
            try:
                variable.set(value)
            finally:
                self._filling = False

    def _path_row(self, group: ttk.Frame, row: int, label: str, key: str, types: tuple) -> None:
        """A name, a path and "Browse..."."""
        variable = self._variable(key)
        self._label(group, row, label)
        entry = ttk.Entry(group, textvariable=variable, width=10)
        entry.grid(row=row, column=1, sticky="ew", pady=2)
        self.inputs.append(entry)
        self._button(group, row, "Browse...", lambda: self._browse(entry, variable, types))
        _Tooltip(entry, lambda _e: variable.get())
        _show_end(entry, variable)

    def _align(self) -> None:
        """One width of the label column and of the button column, one row distance everywhere."""
        for _, _, widgets in self._optional.values():  # their width counts while hidden too
            for widget in widgets:
                widget.grid()
        self.update_idletasks()
        for column in (0, 2):
            width = max(
                widget.winfo_reqwidth() + 6
                for group in self._groups
                for widget in group.grid_slaves(column=column)
            )
            for group in self._groups:
                group.columnconfigure(column, minsize=width)
        distance = self.add_atlas_button.winfo_reqheight() + 4
        for group in self._groups:
            for row in range(group.grid_size()[1]):
                group.rowconfigure(row, minsize=distance)
        self._distance = distance
        self._show_chosen()

    def _show_chosen(self) -> None:
        """The rows that only several images need; one image alone needs none of them."""
        self._sync()
        many = len(self.images) > 1
        asked = many and self._asked(self.row)
        for key, (group, row, widgets) in self._optional.items():
            shown = asked if key == "image_name" else many
            for widget in widgets:
                widget.grid() if shown else widget.grid_remove()
            group.rowconfigure(row, minsize=self._distance if shown else 0)
        self.default_image.set(many and self.row == self.default)

    def _asked(self, number: int) -> bool:
        wanted = self.info[number]["modality"].strip().lower()
        return sum(item["modality"].strip().lower() == wanted for item in self.info) > 1

    def _sync(self) -> None:
        """One record for each image; a new one has the modality that the field shows."""
        while len(self.info) < len(self.images):
            self.info.append({
                "modality": self.variables["suffix"].get(), "name": "", "source": "",
                "license": "", "references": "",
            })
        del self.info[len(self.images):]
        self.row = max(0, min(self.row, len(self.images) - 1))
        self.default = self.default if self.default < len(self.images) else 0

    def _store(self) -> None:
        """Keep what the entries of the chosen image hold."""
        if self._loading or not self.row < len(self.info):
            return
        self.info[self.row] = {
            "modality": self.variables["suffix"].get(),
            "name": self.variables["image_name"].get(),
            "source": self.variables["image_source"].get(),
            "license": self.variables["image_license"].get(),
            "references": self.texts["image_references"].get("1.0", "end-1c"),
        }

    def _load(self) -> None:
        """Show the entries of the chosen image."""
        if not self.row < len(self.info):
            return
        item = self.info[self.row]
        self._loading = True
        try:
            self.variables["suffix"].set(item["modality"])
            for key in ("name", "source", "license"):
                self.variables[f"image_{key}"].set(item[key])
            text = self.texts["image_references"]
            text.delete("1.0", "end")
            text.insert("1.0", item["references"])
        finally:
            self._loading = False

    def _choose_row(self) -> None:
        chosen = self.image_list.curselection()
        if not chosen or not self.form.can_edit() or int(chosen[-1]) == self.row:
            return
        self._store()
        self.row = int(chosen[-1])
        self._load()
        self._changed()

    def _select_row(self) -> None:
        self.image_list.selection_clear(0, "end")
        if self.images:
            self.image_list.selection_set(self.row)
            self.image_list.see(self.row)

    def _set_default(self) -> None:
        if self.default_image.get():
            self.default = self.row
        self._changed()

    def add_atlas(self) -> None:
        self._atlas_count += 1  # never used again, so that no box takes over old entries
        keys = [f"atlas{self._atlas_count}_{part}" for part in ("name", "image", "table")]
        box = self._group(self.atlas_frame, framed=True)
        box.grid(row=self._atlas_count, column=0, sticky="ew", pady=(0, 6))
        first = len(self.inputs)
        # A small wanted width: the title is cut to the room there is, a tooltip has it all.
        label = ttk.Label(box, font=self._bold, width=1)
        label.grid(row=0, column=0, columnspan=2, sticky="ew")
        record: dict = {"keys": keys, "box": box, "label": label, "title": ""}
        label.bind("<Configure>", lambda _e: self._fit_title(record))
        _Tooltip(label, lambda _e: record["title"])
        record["filled"] = model.Filled()
        self._path_row(box, 1, "Image *", keys[1], _NIFTI)
        self._path_row(box, 2, "Labels *", keys[2], _ALL)
        self._entry_row(box, 3, keys[0], "Name *")
        self._watch(record["filled"], "name", self.variables[keys[0]])
        self._watch(record["filled"], "table", self.variables[keys[2]])
        # Chosen or typed: the old table never stays with a new image.
        self.variables[keys[1]].trace_add("write", lambda *_: self._fill_atlas(record))
        self._button(box, 0, "Remove", lambda: self.remove_atlas(record))
        record["inputs"] = self.inputs[first:]
        self.atlas_rows.append(record)
        self._align()
        self.scrolled.wheel()
        self._changed()

    def remove_atlas(self, record: dict) -> None:
        for widget in record["inputs"]:
            self.inputs.remove(widget)
        self._groups.remove(record["box"])
        self.atlas_rows.remove(record)
        record["box"].destroy()
        for key in record["keys"]:
            del self.variables[key]
        self._changed()

    def _fill_atlas(self, record: dict) -> None:
        """The image of an atlas changed: its name and table follow, unless they are the user's."""
        name, image, table = (self.variables[key] for key in record["keys"])
        values = record["filled"].atlas(name.get(), image.get(), table.get())
        for variable, value in zip((name, table), values):
            self._write(variable, value)

    def _fill_name(self) -> None:
        """The images changed: the name of the template follows, unless it is the user's."""
        name = self.variables["name"]
        self._write(name, self._filled.name(name.get(), self.images))

    def _atlas_numbers(self) -> List[int]:
        """The numbers of the boxes that ``entries`` holds as atlases."""
        return [
            number for number, record in enumerate(self.atlas_rows, 1)
            if any(self.variables[key].get() for key in record["keys"])
        ]

    # ---- entries ----

    def _image_text(self, event: Any) -> str:
        if not self.images:
            return ""
        return self.images[min(max(self.image_list.nearest(event.y), 0), len(self.images) - 1)]

    def _list_images(self) -> None:
        """The image paths, each cut at its start where needed, so that the file name is seen."""
        box = self.image_list
        font = tkfont.nametofont("TkDefaultFont", root=self)
        edge = sum(box.winfo_pixels(box.cget(key)) for key in ("borderwidth", "highlightthickness"))
        room = box.winfo_width() - 2 * (edge + 2)
        chosen = box.curselection()
        state = box.cget("state")
        box.configure(state="normal")  # a locked list takes no insert, also not this one
        self._sync()
        box.delete(0, "end")
        for number, path in enumerate(self.images):
            prefix = ""
            if len(self.images) > 1:  # one image alone is shown as its path
                item = self.info[number]
                words = [item["modality"].strip()]
                if self._asked(number) and item["name"].strip():
                    words.append(item["name"].strip())
                if number == self.default:
                    words.append("(default)")
                prefix = " ".join(words) + ": "
            box.insert("end", prefix + _fit_start(path, font, room - font.measure(prefix)))
        if chosen and self.images:
            box.selection_set(self.row)
            box.see(self.row)
        box.configure(state=state)

    def _choose(self, dialog: Callable, **options: Any) -> Any:
        if self.session.folder:
            options["initialdir"] = self.session.folder
        chosen = dialog(parent=self, **options)
        if chosen:
            first = chosen if isinstance(chosen, str) else chosen[0]
            self.session.folder = _parent_folder(first)
        return chosen

    def _browse(self, entry: ttk.Entry, variable: tk.StringVar, types: tuple) -> None:
        chosen = self._choose(filedialog.askopenfilename, filetypes=types)
        if chosen:
            variable.set(chosen)
            entry.icursor("end")  # a choice is shown at its end, also in a focused field

    def add_images(self) -> None:
        chosen = self._choose(filedialog.askopenfilenames, filetypes=_NIFTI)
        if chosen:
            self._store()
            first = len(self.images)
            for path in self.tk.splitlist(chosen):
                self.images.append(str(path))
            self._sync()
            self.row = min(first, len(self.images) - 1)
            self._load()
            self._list_images()
            self._select_row()
            self._fill_name()
            self._changed()

    def remove_image(self) -> None:
        if not self.images:
            return
        self._store()
        self._sync()
        chosen = self.image_list.curselection()
        index = int(chosen[0]) if chosen else len(self.images) - 1
        del self.images[index]
        del self.info[index]
        if self.default == index:
            self.default = 0
        elif self.default > index:
            self.default -= 1
        self.row = min(index, max(len(self.images) - 1, 0))
        self._load()
        self.image_list.delete(index)
        self._list_images()
        self._select_row()
        self._fill_name()
        self._changed()

    def _text_changed(self, event: Any) -> None:
        if event.widget.edit_modified():
            event.widget.edit_modified(False)
            self._changed()

    def entries(self) -> model.Entries:
        self._sync()
        self._store()
        values = {
            key: self.variables[key].get() for key in model.TEXT_FIELDS if key in self.variables
        }
        for key, widget in self.texts.items():
            if key in model.TEXT_FIELDS:
                values[key] = widget.get("1.0", "end-1c")
        images = []
        for item in self.info:
            if len(self.info) == 1:  # the details of the template are those of its one image
                item = {"modality": item["modality"]}
            images.append(model.ImageInfo(**item))
        if self.info:
            values["suffix"] = self.info[self.default]["modality"]
        atlases = tuple(
            tuple(self.variables[key].get() for key in record["keys"]) for record in self.atlas_rows
        )
        return model.Entries(
            images=tuple(self.images), mask=self.variables["mask"].get(),
            atlases=tuple(a for a in atlases if any(a)), image_info=tuple(images),
            default_image=self.default, **values,
        )

    def _changed(self) -> None:
        # Called while the form is built, and while the entries of an image are written.
        if not hasattr(self, "confirm_box") or self._loading:
            return
        checked = self.form.result is not None
        self.form.set(self.entries())
        if checked and self.form.result is None:
            self.message.set("")
        self._show_names()
        self._show_chosen()
        self._list_images()
        self.update_state()

    # ---- state ----

    def _work_changed(self) -> bool:
        if not _exists(self):
            return False
        self.busy.show(self.session.work.label)
        self.update_state()
        return True

    def update_state(self) -> None:
        busy = self.session.work.busy
        self._lock(not self.form.can_edit())
        _enable(self.check_button, self.form.can_check(busy))
        _enable(self.register_button, self.form.can_register(busy))
        _enable(self.confirm_box, self.form.can_confirm() and not busy)
        self.confirm.set(self.form.orientation_ok)
        self.requires.configure(text=self.form.requires_text(self._atlas_numbers()))
        text = self.form.findings_text()
        if self.findings.get() != text:
            self.findings.set(text)
        if not self.form.can_confirm():
            self.draw()

    def _lock(self, locked: bool) -> None:
        """Every entry of the form: gray and unchangeable, or open again."""
        state = "disabled" if locked else "normal"
        self.image_list.configure(state=state)
        _enable(self.default_box, not locked)
        for widget in self.inputs:
            if isinstance(widget, tk.Text):
                widget.configure(state=state)
            else:
                _enable(widget, not locked)

    def _confirmed(self) -> None:
        self.form.orientation_ok = bool(self.confirm.get())
        self.update_state()

    def draw(self) -> None:
        """The three planes of the checked image on Tk canvases."""
        preview = self.form.result.preview if self.form.result else None
        atlases = list(preview.atlases) if preview else []
        if len(atlases) > 1:
            self.preview_atlas.configure(values=atlases)
            if self.preview_atlas.get() not in atlases:
                self.preview_atlas.current(0)
            self.preview_label.grid()
            self.preview_atlas.grid()
        else:
            self.preview_label.grid_remove()
            self.preview_atlas.grid_remove()
        for child in self.planes.winfo_children():
            child.destroy()
        self.planes.items = []
        self._photos = []
        if preview is None:
            self.planes.configure(height=1)
            return
        atlas = self.preview_atlas.get() if len(atlases) > 1 else (atlases[0] if atlases else None)
        margin = _linespace(self) + 4
        canvases = []
        for plane in model.planes(preview, atlas, _PLANE_PIXELS):
            height, width = plane.rgb.shape[:2]
            photo = tk.PhotoImage(
                master=self, format="PPM",
                data=b"P6 %d %d 255\n" % (width, height) + plane.rgb.tobytes(),
            )
            self._photos.append(photo)
            side = _PLANE_PIXELS + 2 * margin
            canvas = tk.Canvas(
                self.planes, width=side, height=side, background="black", highlightthickness=0
            )
            middle = side // 2
            canvas.create_image(middle, middle, image=photo)
            for text, x, y in (
                (plane.left, margin // 2, middle), (plane.right, side - margin // 2, middle),
                (plane.top, middle, margin // 2), (plane.bottom, middle, side - margin // 2),
            ):
                canvas.create_text(x, y, text=text, fill="white", font="TkDefaultFont")
            canvases.append(canvas)
        self.planes.add(canvases)
        self.scrolled.wheel()

    # ---- actions ----

    def check(self) -> None:
        self.form.start_check(self.entries())
        self.update_state()
        entries = self.form.entries

        def done(result: Any, error: Optional[BaseException]) -> None:
            if error is not None:
                self.message.set(model.error_text(error))
            elif self.form.checked(entries, result):
                self.message.set(
                    "Checked." if result.passed else "The check found errors; see the findings."
                )
                self.update_state()
                self.draw()

        self.message.set("")
        self.session.run(self, "Checking the files...", lambda: model.run_check(entries), done)

    def submit(self) -> None:
        self.form.set(self.entries())
        if not self.form.can_register(self.session.work.busy):
            return
        entries = self.form.entries

        def done(key: Any, error: Optional[BaseException]) -> None:
            self.form.registering = False
            if error is not None:
                self.update_state()
                self.message.set(model.error_text(error))
                return
            self._destroy()
            if self.session.panel is not None:
                self.session.panel.registered(key)

        self.message.set("")
        self.form.registering = True  # before the start, which updates the form
        self.session.run(
            self, "Registering...", lambda: model.run_register(entries, self.library), done
        )

    def close(self) -> None:
        refusal = self.form.close_refusal()
        if refusal:
            self.message.set(refusal)
            return
        self.form.set(self.entries())
        if self.form.dirty and not messagebox.askyesno(
            "Close the form", "Close the form and discard what was entered?", parent=self
        ):
            return
        self._destroy()

    def _destroy(self) -> None:
        if self.session.form is self:
            self.session.form = None
        self.destroy()


class AddImageWindow(tk.Toplevel):
    """One more image for the template of ``row``; a new version is made."""

    _FIELDS = (
        ("file", "Image *"), ("modality", "Modality"), ("name", "Image name *"),
        ("first_name", "Name of the present image *"), ("source", "Source"),
        ("license", "License"), ("references", "References"), ("version", "New version *"),
    )

    def __init__(
        self, panel: TemplatePanel, session: _Session, row: model.Row, version: str,
        root: Any = None,
    ) -> None:
        super().__init__(panel.nametowidget("."))
        self.session, self.entry, self.library = session, row, root
        self.adding = False
        self.variables: dict = {}
        self.widgets: dict = {}
        self.title(f"Add an image to {row.species}/{row.name} version {row.version}")
        self.minsize(520, 360)
        self.protocol("WM_DELETE_WINDOW", self.close)
        body = ttk.Frame(self, padding=8)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        for number, (key, label) in enumerate(self._FIELDS):
            shown = ttk.Label(body, text=label)
            shown.grid(row=number, column=0, sticky="nw", padx=(0, 6), pady=2)
            if key == "references":
                widget: tk.Misc = tk.Text(body, height=2, width=30, font="TkDefaultFont")
                widget.bind("<<Modified>>", self._text_changed)
            else:
                value = {"modality": "T2w", "version": version}.get(key, "")
                variable = self.variables[key] = tk.StringVar(self, value)
                variable.trace_add("write", lambda *_: self.update_state())
                if key == "modality":
                    widget = ttk.Combobox(body, textvariable=variable, values=list(model.CONTRASTS))
                else:
                    widget = ttk.Entry(body, textvariable=variable, width=30)
            widget.grid(row=number, column=1, sticky="ew", pady=2)
            self.widgets[key] = (shown, widget)
        self.browse_button = ttk.Button(body, text="Browse...", command=self._browse)
        self.browse_button.grid(row=0, column=2, padx=(6, 0))
        below = len(self._FIELDS)
        self.busy = _Busy(body)
        self.busy.grid(row=below, column=0, columnspan=3, sticky="ew")
        self.message = _Text(body, 3)
        self.message.grid(row=below + 1, column=0, columnspan=3, sticky="ew", pady=2)
        self.message.set("")
        self.requires = _wrapping(body)
        self.requires.grid(row=below + 2, column=0, columnspan=3, sticky="ew", pady=2)
        buttons = _Flow(body)
        buttons.grid(row=below + 3, column=0, columnspan=3, sticky="ew")
        self.add_button = ttk.Button(buttons, text="Add", command=self.submit)
        self.close_button = ttk.Button(buttons, text="Close", command=self.close)
        buttons.add([self.add_button, self.close_button])
        session.work.listeners.append(self._work_changed)
        self._work_changed()

    def addition(self) -> model.Addition:
        values = {key: variable.get() for key, variable in self.variables.items()}
        values["references"] = self.widgets["references"][1].get("1.0", "end-1c")
        return model.Addition(**values)

    def _browse(self) -> None:
        options = {"initialdir": self.session.folder} if self.session.folder else {}
        chosen = filedialog.askopenfilename(parent=self, filetypes=_NIFTI, **options)
        if chosen:
            self.session.folder = _parent_folder(chosen)
            self.variables["file"].set(chosen)

    def _text_changed(self, event: Any) -> None:
        if event.widget.edit_modified():
            event.widget.edit_modified(False)
            self.update_state()

    def _work_changed(self) -> bool:
        if not _exists(self):
            return False
        self.busy.show(self.session.work.label)
        self.update_state()
        return True

    def update_state(self) -> None:
        if not hasattr(self, "add_button"):
            return
        addition = self.addition()
        for key, asked in (
            ("name", addition.name_asked(self.entry)),
            ("first_name", addition.first_name_asked(self.entry)),
        ):
            for widget in self.widgets[key]:
                widget.grid() if asked else widget.grid_remove()
        missing = addition.missing(self.entry)
        self.requires.configure(text=f"Requires: {', '.join(missing)}" if missing else "")
        _enable(self.add_button, not missing and not self.session.work.busy)

    def submit(self) -> None:
        addition = self.addition()
        if addition.missing(self.entry) or self.session.work.busy:
            return

        def done(result: Any, error: Optional[BaseException]) -> None:
            self.adding = False
            if error is not None:
                self.message.set(model.error_text(error))
                return
            self._destroy()
            if self.session.panel is not None:
                self.session.panel.added(*result)

        self.message.set("")
        self.adding = True
        self.session.run(
            self, "Adding the image...",
            lambda: model.run_add_image(self.entry, addition, self.library), done,
        )

    def close(self) -> None:
        if self.adding:
            self.message.set("The image is being added; wait until it is done.")
            return
        self._destroy()

    def _destroy(self) -> None:
        if self.session.adding is self:
            self.session.adding = None
        self.destroy()


class TemplateHook:
    """The viewer hook "Templates"."""

    name = "Templates"
    needs_data = False

    def __init__(self, root: Any = None) -> None:
        self.root = root  # the library folder; None for the default

    def build_tab(self, parent: tk.Misc, app: Any) -> ttk.Frame:
        missing = model.missing_members(app)
        if missing:
            frame = ttk.Frame(parent, padding=8)
            ttk.Label(
                frame,
                text=f"This viewer lacks {', '.join(missing)}; install brkraw-viewer 0.6.0 or newer.",
                wraplength=500,
            ).pack()
            return frame
        session = _SESSIONS.get(app.viewer_api)
        if session is None:
            session = _SESSIONS[app.viewer_api] = _Session()
        try:
            parent.winfo_toplevel().minsize(760, 480)
        except (AttributeError, tk.TclError):
            pass
        return TemplatePanel(parent, app, session, self.root)
