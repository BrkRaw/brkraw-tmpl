"""Registration and layout of the "Templates" window, with real Tk inside brkraw-viewer."""

from __future__ import annotations
# A fixture imported from the helper is asked for by its name.
# ruff: noqa: F811

import threading
from tkinter import font as tkfont
from tkinter import ttk
from types import SimpleNamespace

import pytest

from brkraw_tmpl import window, window_model as model
from window_gui_common import _no_dialog, _open_ada, start, tk, two_atlases  # noqa: F401


def test_register_in_the_form(start, inputs, monkeypatch):
    gui = start()
    panel = gui.panel()
    panel.buttons["register"].invoke()
    form = gui.session.form
    monkeypatch.setattr(window.filedialog, "askopenfilenames", lambda **kw: (str(inputs["image"]),))
    assert form.check_button.instate(["disabled"])
    form.add_images()
    form.variables["mask"].set(str(inputs["mask"]))
    form.add_atlas()
    for key, value in zip(form.atlas_rows[0]["keys"], inputs["atlases"][0]):
        form.variables[key].set(str(value))
    form.variables["name"].set("ada")
    form.variables["species"].set("mouse")
    assert form.check_button.instate(["!disabled"])

    def check():
        form.check_button.invoke()
        assert form.check_button.instate(["disabled"])
        gui.idle()

    check()
    assert form.register_button.instate(["disabled"])
    assert len(form.planes.winfo_children()) == 3
    form.confirm_box.invoke()
    assert form.register_button.instate(["!disabled"])
    form.add_atlas()  # an empty atlas row is no entry
    assert form.register_button.instate(["!disabled"])
    form.remove_atlas(form.atlas_rows[-1])
    assert form.register_button.instate(["!disabled"])
    form.variables["strain"].set("C57")
    assert form.register_button.instate(["disabled"]) and not form.planes.winfo_children()
    check()
    form.confirm_box.invoke()
    form.register_button.invoke()
    gui.idle()
    assert not form.winfo_exists() and gui.session.form is None
    assert panel.selected.key == ("mouse", "ada", "1")

    panel.buttons["register"].invoke()  # the same name again is refused
    form = gui.session.form
    form.add_images()
    form.variables["name"].set("ada")
    form.variables["species"].set("mouse")
    check()
    form.confirm_box.invoke()
    form.register_button.invoke()
    gui.idle()
    assert "already registered" in form.message.get()
    assert form.variables["name"].get() == "ada" and form.images

    answers = [False, True]
    monkeypatch.setattr(window.messagebox, "askyesno", lambda *a, **kw: answers.pop(0))
    form.close_button.invoke()
    assert form.winfo_exists()
    form.close_button.invoke()
    assert not form.winfo_exists()


def test_a_failed_check_leaves_nothing_of_the_earlier_one(start, inputs, monkeypatch):
    real = model.run_check
    gui = start()
    gui.panel().buttons["register"].invoke()
    form = gui.session.form
    monkeypatch.setattr(window.filedialog, "askopenfilenames", lambda **kw: (str(inputs["image"]),))
    form.add_images()
    form.variables["name"].set("ada")
    form.variables["species"].set("mouse")

    def check():
        form.check_button.invoke()
        gui.idle()

    check()
    form.confirm_box.invoke()
    assert len(form.planes.winfo_children()) == 3
    assert form.register_button.instate(["!disabled"])

    def failing(entries):
        raise ValueError("the stand-in cannot read")

    monkeypatch.setattr(model, "run_check", failing)
    check()
    assert form.message.get() == "the stand-in cannot read"
    assert not form.planes.winfo_children()
    assert not form.confirm.get() and form.confirm_box.instate(["disabled"])
    assert form.register_button.instate(["disabled"])

    monkeypatch.setattr(model, "run_check", real)
    check()
    assert len(form.planes.winfo_children()) == 3
    assert form.register_button.instate(["disabled"])
    form.confirm_box.invoke()
    assert form.register_button.instate(["!disabled"])


def test_the_form_is_locked_while_it_registers(start, inputs, monkeypatch):
    real, gate, fail = model.run_register, threading.Event(), [True, False]

    def waiting(entries, root=None):
        assert gate.wait(30)
        if fail.pop(0):
            raise ValueError("the stand-in refuses")
        return real(entries, root)

    monkeypatch.setattr(model, "run_register", waiting)
    gui = start()
    gui.panel().buttons["register"].invoke()
    form = gui.session.form
    monkeypatch.setattr(window.filedialog, "askopenfilenames", lambda **kw: (str(inputs["image"]),))
    form.add_images()
    form.add_atlas()
    for key, value in zip(form.atlas_rows[0]["keys"], inputs["atlases"][0]):
        form.variables[key].set(str(value))
    form.variables["name"].set("ada")
    form.variables["species"].set("mouse")
    form.texts["authors"].insert("1.0", "A. Author")
    gui.root.update()
    form.check_button.invoke()
    assert all(w.instate(["!disabled"]) for w in form.inputs if not isinstance(w, tk.Text))
    gui.idle()
    form.confirm_box.invoke()
    monkeypatch.setattr(window.filedialog, "askopenfilenames", _no_dialog)
    before = form.entries()

    def try_to_change():
        form.register_button.invoke()
        gui.root.update()
        assert gui.session.work.busy
        for widget in form.inputs:
            if isinstance(widget, tk.Text):
                assert str(widget.cget("state")) == "disabled"
                widget.insert("end", "lost")
                continue
            assert widget.instate(["disabled"]), widget
            if isinstance(widget, ttk.Button):
                widget.invoke()  # Add..., Remove, Browse..., Add atlas
            else:
                widget.insert("end", "lost")
        assert str(form.image_list.cget("state")) == "disabled"
        form.image_list.delete(0, "end")
        form._list_images()  # a resize still draws the locked list
        assert form.image_list.size() == 1
        for button in (form.check_button, form.register_button, form.confirm_box):
            assert button.instate(["disabled"])
        for close in (form.close_button.invoke, form.close):
            close()
            gui.root.update()
            assert form.winfo_exists() and gui.session.form is form
            assert form.message.get() == model.REGISTERING_TEXT
        assert form.entries() == before and len(form.atlas_rows) == 1
        gate.set()
        gui.idle()
        gate.clear()

    try_to_change()
    assert form.message.get() == "the stand-in refuses"
    assert form.entries() == before
    for widget in form.inputs:
        if isinstance(widget, tk.Text):
            assert str(widget.cget("state")) == "normal"
        else:
            assert widget.instate(["!disabled"]), widget
    assert str(form.image_list.cget("state")) == "normal"
    assert form.register_button.instate(["!disabled"]) and form.check_button.instate(["!disabled"])
    form.register_button.invoke()
    assert gui.session.work.busy
    gate.set()
    gui.idle()
    assert not form.winfo_exists() and gui.session.form is None
    assert gui.session.panel.selected.key == ("mouse", "ada", "1")


def test_export_remove_and_import(start, two_atlases, monkeypatch):
    gui = start()
    panel = gui.panel()
    panel.choose(("mouse", "ada", "1"))
    gui.root.update()
    monkeypatch.setattr(window.filedialog, "askdirectory", lambda **kw: str(gui.tmp_path))
    panel.buttons["export"].invoke()
    gui.idle()
    assert "no license is recorded" in panel.message.get()
    monkeypatch.setattr(window.messagebox, "askyesno", lambda *a, **kw: True)
    panel.buttons["remove"].invoke()
    gui.idle()
    assert panel.rows == []
    archive = str(gui.tmp_path / "mouse_ada_1.zip")
    monkeypatch.setattr(window.filedialog, "askopenfilename", lambda **kw: archive)
    panel.filter.set("no such entry")  # the imported entry is shown all the same
    panel.buttons["import"].invoke()
    gui.idle()
    assert panel.selected.key == ("mouse", "ada", "1")
    assert gui.session.folder == str(gui.tmp_path)


def test_work_of_a_closed_window_is_dropped(start, two_atlases, monkeypatch):
    gui = start()
    panel = gui.panel()
    gate, load = threading.Event(), model.load_open

    def slow(*args):
        gate.wait(20)
        return load(*args)

    monkeypatch.setattr(model, "load_open", slow)
    _open_ada(gui, panel)
    gui.main.extensions.close("Templates")
    gate.set()
    gui.pump(lambda: not gui.session.work.busy)
    assert not gui.api.external_mode and gui.session.opened is None


def test_labels_examples_and_the_choice_of_sex(start):
    gui = start()
    panel = gui.panel()
    titles = [panel.tree.heading(key, "text") for key in panel.tree["columns"]]
    assert titles == ["Name", "Species", "Version", "Resolution (mm)", "Atlases"]
    panel.buttons["register"].invoke()
    form = gui.session.form
    form.add_atlas()

    def labels(frame):
        found = {}
        for w in frame.winfo_children():
            if isinstance(w, ttk.Label):
                found[str(w.cget("text"))] = w
            found.update(labels(w))
        return found

    assert {"Image *", "Mask", "Name *", "Species *", "Modality"} <= set(labels(form.fields))
    assert {"Image *", "Labels *", "Name *"} <= set(labels(form.atlas_rows[0]["box"]))
    details = labels(form.details)
    assert "Strain" in details and "Name *" not in details
    for text in ("for example 12 weeks", "for example 300 g", "one per line"):
        assert str(details[text].cget("foreground")) == "gray"
    (sex,) = [w for w in form.inputs
              if isinstance(w, ttk.Combobox) and str(w.cget("textvariable")) == str(form.variables["sex"])]
    assert list(sex.cget("values")) == ["", "male", "female", "mixed"] and sex.instate(["readonly"])


def test_empty_text_areas_take_no_room(start, two_atlases):
    gui = start()
    panel = gui.panel()
    gui.root.update()
    for area in (panel.message, panel.details, panel.empty):
        assert not area.winfo_ismapped()
    panel.choose(("mouse", "ada", "1"))
    gui.root.update()
    assert panel.details.winfo_ismapped() and not panel.message.winfo_ismapped()
    panel.say("x")
    gui.root.update()
    assert panel.message.winfo_ismapped()
    panel.buttons["register"].invoke()
    form = gui.session.form
    gui.root.update()
    assert not form.message.winfo_ismapped()


def test_paths_show_their_end(start, tmp_path):
    gui = start()
    gui.panel().buttons["register"].invoke()
    form = gui.session.form
    form.add_atlas()
    long = str(tmp_path / ("a very long folder name " * 8) / "the_file.nii.gz")
    keys = ["mask"] + form.atlas_rows[0]["keys"][1:]
    entries = [w for w in form.inputs if isinstance(w, ttk.Entry)
               and str(w.cget("textvariable")) in [str(form.variables[key]) for key in keys]]
    assert len(entries) == 3
    for key in keys:
        form.variables[key].set(long)
    for width in (760, 1100, 760):
        form.geometry(f"{width}x640")
        _settle(gui)
        for entry in entries:
            first, last = entry.xview()
            assert first > 0 and last == 1.0
            assert entry.tooltip.text(None) == long
    form.images = [long, "short.nii"]
    form._list_images()
    _settle(gui)
    shown = form.image_list.get(0)
    assert shown.startswith("T2w (default): ...") and shown.endswith("the_file.nii.gz")
    font = tkfont.nametofont("TkDefaultFont", root=form)
    assert font.measure(shown) <= form.image_list.winfo_width()
    assert form.image_list.get(1).endswith(": short.nii")
    assert form._image_text(SimpleNamespace(y=0)) == long


def test_a_chosen_path_and_a_left_field_show_the_end(start, tmp_path, monkeypatch):
    gui = start()
    gui.panel().buttons["register"].invoke()
    form = gui.session.form
    (entry,) = [w for w in form.inputs if isinstance(w, ttk.Entry)
                and str(w.cget("textvariable")) == str(form.variables["mask"])]
    (browse,) = form.fields.grid_slaves(row=int(entry.grid_info()["row"]), column=2)
    form.variables["mask"].set(str(tmp_path / ("a very long folder name " * 8) / "the_file.nii.gz"))
    _settle(gui)

    def edit_at_the_start():
        entry.focus_force()
        gui.pump(lambda: entry.focus_get() == entry)
        entry.icursor(0)
        entry.xview_moveto(0.0)
        _settle(gui)
        assert entry.xview()[1] < 1.0

    edit_at_the_start()
    entry.insert("insert", "x")  # typing does not move the field
    _settle(gui)
    assert entry.xview()[0] == 0.0
    form.close_button.focus_set()  # the field is left
    gui.pump(lambda: entry.focus_get() != entry)
    _settle(gui)
    assert entry.xview()[1] == 1.0

    edit_at_the_start()
    chosen = str(tmp_path / ("another long folder name " * 8) / "chosen.nii.gz")
    monkeypatch.setattr(window.filedialog, "askopenfilename", lambda **kw: chosen)
    browse.invoke()
    _settle(gui)
    assert entry.get() == chosen and entry.xview()[1] == 1.0


def _layout_problems(widget, found):
    children = [c for c in widget.winfo_children() if c.winfo_ismapped()]
    boxes = [
        (c, c.winfo_x(), c.winfo_y(), c.winfo_x() + c.winfo_width(), c.winfo_y() + c.winfo_height())
        for c in children if c.winfo_manager() in ("grid", "pack")
    ]
    for index, (child, left, top, right, bottom) in enumerate(boxes):
        for other, l2, t2, r2, b2 in boxes[index + 1:]:
            if left < r2 and l2 < right and top < b2 and t2 < bottom:
                found.append(f"overlap: {child} {other}")
        if right > widget.winfo_width() + 1 or bottom > widget.winfo_height() + 1:
            found.append(f"outside: {child}")
        if isinstance(child, (ttk.Button, ttk.Checkbutton, ttk.Label, ttk.Entry)):
            if (child.winfo_width() < child.winfo_reqwidth() - 1
                    or child.winfo_height() < child.winfo_reqheight() - 1):
                found.append(f"cut: {child}")
    for child in children:
        if not isinstance(child, (tk.Toplevel, ttk.Combobox, ttk.Scrollbar)):
            _layout_problems(child, found)
    return found


def _settle(gui):
    for _ in range(10):
        gui.root.update()


@pytest.mark.parametrize("scale", [1.0, 1.5, 2.0])
def test_nothing_overlaps_or_is_cut_at_the_smallest_size(start, inputs, two_atlases, monkeypatch, scale):
    gui = start(scale)
    panel = gui.panel()
    gui.top.geometry("760x480")
    _open_ada(gui, panel)
    gui.idle()
    _settle(gui)
    assert panel.atlas.winfo_ismapped()
    assert panel.winfo_width() <= 760
    assert _layout_problems(panel, []) == []

    panel.buttons["register"].invoke()
    form = gui.session.form
    form.geometry("760x480")
    monkeypatch.setattr(window.filedialog, "askopenfilenames", lambda **kw: (str(inputs["image"]),))
    form.add_images()
    form.variables["mask"].set(str(inputs["mask"]))
    long = "a long text that does not fit into a field " * 5
    form.details_button.invoke()
    for name in ("first " + long, "second " + long):
        form.add_atlas()
        values = (name,) + tuple(inputs["atlases"][0][1:])
        for key, value in zip(form.atlas_rows[-1]["keys"], values):
            form.variables[key].set(str(value))
    form.check_button.invoke()
    gui.idle()
    _settle(gui)
    assert form.preview_atlas.winfo_ismapped()
    assert _layout_problems(form, []) == []
    for key in ("name", "species", "strain", "age", "weight", "version", "source", "license"):
        form.variables[key].set(long)
    for widget in form.texts.values():
        widget.insert("1.0", long)
    _settle(gui)
    assert _layout_problems(form, []) == []
    entries = [w for w in form.inputs if isinstance(w, (ttk.Entry, tk.Text))]
    assert len(entries) == 1 + 3 * 2 + 16  # four of them are of the chosen image
    for widget in entries:
        if isinstance(widget, tk.Text):
            content = widget.get("1.0", "end-1c")
        else:
            content = widget.get()
        assert widget.tooltip.text(None) == content, widget

    shown = [w for w in form.inputs if w.winfo_ismapped()]
    fields = {w.winfo_rootx() for w in shown if isinstance(w, (ttk.Entry, tk.Text))}
    buttons = {w.winfo_rootx() for w in shown if isinstance(w, ttk.Button)}
    assert len(fields) == 1 and len(buttons) == 1, (fields, buttons)
    labels = {
        w.winfo_rootx() for group in form._groups for w in group.grid_slaves(column=0)
        if w.winfo_ismapped()
    }
    assert len(labels) == 1, labels


def _form(start, scale=1.0):
    gui = start(scale)
    gui.panel().buttons["register"].invoke()
    _settle(gui)
    return gui, gui.session.form


def _entry_of(form, key):
    (entry,) = [w for w in form.inputs if isinstance(w, ttk.Entry)
                and str(w.cget("textvariable")) == str(form.variables[key])]
    return entry


def _browse_of(record):
    """The "Browse..." button of the image of an atlas."""
    (button,) = record["box"].grid_slaves(row=1, column=2)
    return button


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_many_incomplete_atlases_leave_the_buttons_in_the_window(start, scale):
    gui, form = _form(start, scale)
    form.geometry("760x480")
    for number in range(30):
        form.add_atlas()
        form.variables[form.atlas_rows[-1]["keys"][0]].set(f"atlas {number}")
    _settle(gui)
    assert (form.winfo_width(), form.winfo_height()) == (760, 480)
    assert str(form.requires.cget("text")) == "Requires: image, name, species and 60 more"
    assert form.register_button.tooltip.text(None) == str(form.requires.cget("text"))
    for button in (form.check_button, form.register_button, form.close_button):
        assert button.winfo_ismapped() and button.winfo_height() >= button.winfo_reqheight()
        left = button.winfo_rootx() - form.winfo_rootx()
        top = button.winfo_rooty() - form.winfo_rooty()
        assert left >= 0 and left + button.winfo_width() <= 760
        assert top >= 0 and top + button.winfo_height() <= 480
    # The last box is below the visible part and is reached by scrolling.
    canvas, body = form.scrolled.canvas, form.scrolled.body
    box = form.atlas_rows[-1]["box"]
    assert canvas.winfo_height() > 50
    assert box.winfo_rooty() > canvas.winfo_rooty() + canvas.winfo_height()
    canvas.yview_moveto((box.winfo_rooty() - body.winfo_rooty()) / body.winfo_height())
    _settle(gui)
    top = box.winfo_rooty() - canvas.winfo_rooty()
    assert -2 <= top < canvas.winfo_height()


def test_removing_an_atlas_leaves_the_entries_of_the_others(start):
    gui, form = _form(start)
    for name in ("first", "second", "third"):
        form.add_atlas()
        for key, part in zip(form.atlas_rows[-1]["keys"], ("", "/image.nii", "/table.txt")):
            form.variables[key].set(name + part)
    _settle(gui)
    titles = [str(record["label"].cget("text")) for record in form.atlas_rows]
    assert titles == ["Atlas 1: first", "Atlas 2: second", "Atlas 3: third"]
    before = form.entries().atlases
    (drop,) = form.atlas_rows[0]["box"].grid_slaves(row=0, column=2)
    assert str(drop.cget("text")) == "Remove"
    drop.invoke()
    _settle(gui)
    assert form.entries().atlases == before[1:]
    titles = [str(record["label"].cget("text")) for record in form.atlas_rows]
    assert titles == ["Atlas 1: second", "Atlas 2: third"]
    for record, values in zip(form.atlas_rows, before[1:]):
        assert tuple(_entry_of(form, key).get() for key in record["keys"]) == values
    form.add_atlas()
    assert form.entries().atlases == before[1:]
    assert str(form.atlas_rows[-1]["label"].cget("text")) == "Atlas 3"
    _settle(gui)
    tops = [record["box"].winfo_rooty() for record in form.atlas_rows]
    assert tops == sorted(tops) and tops[-1] < form.add_atlas_button.winfo_rooty()


def test_a_chosen_atlas_image_fills_only_what_is_empty(start, inputs, monkeypatch):
    gui, form = _form(start)
    folder = inputs["folder"]
    table = folder / "atlas.txt"
    table.write_text('1 255 0 0 1 1 1 "cortex"\n', encoding="utf-8")
    image = str(inputs["atlases"][0][1])
    monkeypatch.setattr(window.filedialog, "askopenfilename", lambda **kw: image)
    form.add_atlas()
    _browse_of(form.atlas_rows[0]).invoke()
    form.add_atlas()
    name, _, labels = form.atlas_rows[1]["keys"]
    form.variables[name].set("mine")
    form.variables[labels].set("my.txt")
    _browse_of(form.atlas_rows[1]).invoke()
    assert form.entries().atlases == (("atlas", image, str(table)), ("mine", image, "my.txt"))

    monkeypatch.setattr(window.filedialog, "askopenfilenames", lambda **kw: (str(inputs["image"]),))
    form.add_images()
    assert form.variables["name"].get() == "image"
    form.variables["name"].set("ada")
    form.add_images()
    assert form.variables["name"].get() == "ada"


def test_another_image_leaves_nothing_of_the_old_one(start, tmp_path, monkeypatch):
    gui, form = _form(start)
    for stem in "abc":
        (tmp_path / f"{stem}.nii").touch()
    for stem in "ab":
        (tmp_path / f"{stem}.txt").write_text('1 255 0 0 1 1 1 "cortex"\n', encoding="utf-8")
    a, b, c = (str(tmp_path / f"{stem}.nii") for stem in "abc")
    a_table, b_table = str(tmp_path / "a.txt"), str(tmp_path / "b.txt")

    def choose(record, path, row=1):
        monkeypatch.setattr(window.filedialog, "askopenfilename", lambda **kw: path)
        record["box"].grid_slaves(row=row, column=2)[0].invoke()

    form.add_atlas()
    form.add_atlas()
    first, second = form.atlas_rows
    choose(first, a)
    choose(second, a)
    choose(second, a_table, row=2)  # chosen, so it is the user's
    form.variables[second["keys"][0]].set("mine")
    assert form.entries().atlases == (("a", a, a_table), ("mine", a, a_table))
    choose(first, b)
    choose(second, b)
    assert form.entries().atlases == (("b", b, b_table), ("mine", b, a_table))
    choose(first, c)
    assert form.entries().atlases[0] == ("c", c, "")
    choose(first, a)
    entry = _entry_of(form, first["keys"][1])  # typed instead of chosen
    entry.delete(0, "end")
    entry.insert(0, b)
    assert form.entries().atlases[0] == ("b", b, b_table)
    form.remove_atlas(first)
    assert form.entries().atlases == (("mine", b, a_table),)

    monkeypatch.setattr(window.filedialog, "askopenfilenames", lambda **kw: (a, b))
    form.add_images()
    assert form.variables["name"].get() == "a"
    form.image_list.selection_set(0)
    form.remove_image()
    assert form.images == [b] and form.variables["name"].get() == "b"
    form.remove_image()
    assert form.variables["name"].get() == ""
    form.add_images()
    form.variables["name"].set("ada")
    form.image_list.selection_set(0)
    form.remove_image()
    assert form.variables["name"].get() == "ada"


def test_an_entry_typed_again_as_it_was_filled_is_the_users(start, tmp_path, monkeypatch):
    gui, form = _form(start)
    for stem in "ab":
        (tmp_path / f"{stem}.nii").touch()
        (tmp_path / f"{stem}.txt").write_text('1 255 0 0 1 1 1 "cortex"\n', encoding="utf-8")
    a, b = (str(tmp_path / f"{stem}.nii") for stem in "ab")
    a_table, b_table = str(tmp_path / "a.txt"), str(tmp_path / "b.txt")

    def again(key):
        entry = _entry_of(form, key)
        text = entry.get()
        entry.delete(0, "end")
        for letter in text:
            entry.insert("end", letter)

    form.add_atlas()
    name, image, table = form.atlas_rows[0]["keys"]
    form.variables[image].set(a)
    assert form.entries().atlases == (("a", a, a_table),)
    again(name)
    form.variables[image].set(b)
    assert form.entries().atlases == (("a", b, b_table),)
    again(table)
    form.variables[image].set(a)
    assert form.entries().atlases == (("a", a, b_table),)
    _entry_of(form, name).delete(0, "end")  # left empty: the next image fills it
    _entry_of(form, table).delete(0, "end")
    form.variables[image].set(b)
    assert form.entries().atlases == (("b", b, b_table),)

    monkeypatch.setattr(window.filedialog, "askopenfilenames", lambda **kw: (a, b))
    form.add_images()
    assert form.variables["name"].get() == "a"
    again("name")
    form.image_list.selection_set(0)
    form.remove_image()
    assert form.images == [b] and form.variables["name"].get() == "a"


def test_the_details_are_closed_at_first_and_count_what_is_filled(start):
    gui, form = _form(start)
    assert not form.details.winfo_ismapped()
    assert "Details (optional)" in str(form.details_button.cget("text"))
    form.details_button.invoke()
    _settle(gui)
    assert form.details.winfo_ismapped()
    form.variables["strain"].set("C57")
    form.texts["authors"].insert("1.0", "A. Author")
    _settle(gui)
    form.details_button.invoke()
    _settle(gui)
    assert not form.details.winfo_ismapped()
    assert "Details (2 filled)" in str(form.details_button.cget("text"))
    assert form.entries().strain == "C57" and form.entries().authors == "A. Author"


def test_a_contrast_is_typed_and_the_line_says_what_is_missing(start, inputs, library, monkeypatch):
    gui, form = _form(start)
    box = _entry_of(form, "suffix")
    assert box.get() == "T2w" and box.cget("values")[0] == "T2w"
    assert str(form.requires.cget("text")) == "Requires: image, name, species"
    assert form.check_button.tooltip.text(None) == "Requires: image"
    box.delete(0, "end")
    box.insert(0, "SOR DINO")
    assert str(form.requires.cget("text")) == "Requires: image, name, species and 1 more"
    box.delete(3)
    assert str(form.contrast_note.cget("text")) == "not a BIDS name"
    for event in ({"num": 4}, {"num": 5}):  # the wheel changes no entry
        box.event_generate(f"<Button-{event['num']}>")
    gui.root.update()
    assert box.get() == "SORDINO"
    monkeypatch.setattr(window.filedialog, "askopenfilenames", lambda **kw: (str(inputs["image"]),))
    form.add_images()
    form.add_atlas()  # an empty box asks for nothing
    assert str(form.requires.cget("text")) == "Requires: species"
    box.insert(3, " ")
    assert str(form.requires.cget("text")) == "Requires: species, contrast (letters and digits)"
    box.delete(3)
    form.add_atlas()
    form.variables[form.atlas_rows[1]["keys"][0]].set("x")
    assert str(form.requires.cget("text")) == "Requires: species, atlas 2 image, atlas 2 labels"
    form.remove_atlas(form.atlas_rows[1])
    form.variables["species"].set("mouse")
    assert str(form.requires.cget("text")) == ""
    assert form.findings.get().startswith("Not checked yet")
    form.check_button.invoke()
    gui.idle()
    assert "orientation" in form.register_button.tooltip.text(None)
    form.confirm_box.invoke()
    assert form.register_button.tooltip.text(None) == ""
    form.register_button.invoke()
    gui.idle()
    assert gui.session.panel.selected.metadata["suffix"] == "SORDINO"


def test_each_image_has_its_modality_and_name(start, inputs, library, monkeypatch):
    gui, form = _form(start)
    image = str(inputs["image"])
    monkeypatch.setattr(window.filedialog, "askopenfilenames", lambda **kw: (image,))
    form.add_images()
    _settle(gui)
    assert not form.default_box.winfo_ismapped()
    assert not _entry_of(form, "image_name").winfo_ismapped()
    form.add_images()
    _settle(gui)
    assert form.default_box.winfo_ismapped() and _entry_of(form, "image_name").winfo_ismapped()
    form.variables["suffix"].set("T1w")  # the chosen, second image
    _settle(gui)
    assert not _entry_of(form, "image_name").winfo_ismapped()
    form.default_box.invoke()
    assert form.entries().default_image == 1
    assert [form.entries().modality(i) for i in range(2)] == ["T2w", "T1w"]
    assert form.image_list.get(1).startswith("T1w (default): ")
    form.variables["species"].set("mouse")
    form.variables["name"].set("ada")
    form.check_button.invoke()
    gui.idle()
    form.confirm_box.invoke()
    form.register_button.invoke()
    gui.idle()
    panel = gui.session.panel
    assert list(panel.resolution.cget("values")) == ["T1w", "T2w"]

    panel.buttons["add_image"].invoke()
    adding = gui.session.adding
    adding.variables["file"].set(image)
    _settle(gui)
    assert adding.add_button.instate(["disabled"])  # T2w is there: two names are needed
    adding.variables["name"].set("new")
    adding.variables["first_name"].set("old")
    adding.add_button.invoke()
    gui.idle()
    assert gui.session.adding is None and panel.selected.key == ("mouse", "ada", "2")
    assert list(panel.resolution.cget("values")) == ["T1w", "T2w: old", "T2w: new"]
