"""The "Templates" window with real Tk inside the released brkraw-viewer."""

from __future__ import annotations
# A fixture imported from the helper is asked for by its name.
# ruff: noqa: F811

import logging
import re
from importlib import metadata
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from brkraw_tmpl import AtlasSource, register, window, window_model as model
from conftest import write_image
from window_gui_common import _open_ada, start, two_atlases  # noqa: F401


def test_the_viewer_under_test_is_the_released_one_or_later():
    numbers = re.match(r"(\d+)\.(\d+)", metadata.version("brkraw-viewer"))
    assert (int(numbers[1]), int(numbers[2])) >= (0, 6)


def test_viewer_without_the_calls_shows_one_line(start):
    gui = start()
    frame = window.TemplateHook().build_tab(gui.root, SimpleNamespace())
    (label,) = frame.winfo_children()
    assert "viewer_api" in str(label.cget("text"))


def test_hook_lists_and_says_what_an_empty_library_needs(start):
    gui = start()
    assert "Templates" in gui.main.extensions.names()
    assert window.TemplateHook.needs_data is False
    panel = gui.panel()
    assert str(panel.empty.cget("text")) == "No templates yet"
    assert panel.buttons["open"].tooltip.text(None).startswith("Requires: ")
    assert panel.buttons["register"].tooltip.text(None) == ""
    for key in ("open", "close", "export", "verify", "remove"):
        assert panel.buttons[key].instate(["disabled"]), key
    for key in ("register", "import", "refresh"):
        assert panel.buttons[key].instate(["!disabled"]), key


def test_open_and_close_without_a_dataset(start, two_atlases):
    gui = start()
    panel = gui.panel()
    _open_ada(gui, panel)
    assert panel.buttons["open"].instate(["disabled"]) and panel.busy.running
    gui.idle()
    assert gui.api.external_mode
    first, other = list(two_atlases.atlases)
    assert gui.layers()[1:] == ["mask", first]
    table = gui.api.label_table(gui.api.layers.list_layers()[-1].id)
    assert table[1]["name"] == "cortex" and table[2]["name"] == "thalamus"
    assert panel.atlas.winfo_ismapped()
    panel.atlas.set(other)
    panel.change_atlas()
    assert gui.layers()[1:] == ["mask", other]
    panel.buttons["close"].invoke()
    assert not gui.api.external_mode and panel.buttons["close"].instate(["disabled"])


def test_open_over_a_dataset_keeps_it(start, two_atlases, monkeypatch):
    gui = start()
    gui.load_scan(monkeypatch)
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    assert gui.api.derived_name == "template mouse/ada 1" and not gui.api.external_mode
    assert gui.ctrl.state.dataset.path == gui.tmp_path / "study"
    assert gui.layers()[1:] == ["mask", list(two_atlases.atlases)[0]]
    data, affine = gui.api.layers.get_image()
    gui.api.layers.add_overlay(np.ones(data.shape[:3], np.uint8), affine, name="mine", kind="label")
    panel.buttons["close"].invoke()
    gui.root.update()
    assert gui.api.derived_name is None
    assert gui.layers()[1:] == ["mine"]


@pytest.mark.parametrize("scan", [False, True])
def test_open_puts_the_crosshair_in_the_middle_of_the_mask(
    start, library, tmp_path, monkeypatch, scan
):
    image = write_image(tmp_path / "i.nii.gz", np.ones((12, 10, 8), np.float32))
    values = np.zeros((12, 10, 8), np.uint8)
    values[7:12, 0:3, 4:7] = 1  # off the middle, toward a corner
    mask = write_image(tmp_path / "m.nii.gz", values)
    register("ada", "mouse", image, mask=mask, root=library)
    gui = start()
    if scan:
        gui.load_scan(monkeypatch)
        gui.api.view.crosshair = (0, 0, 0)
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    shown, affine = gui.api.layers.get_image()
    assert shown.shape[:3] == (12, 10, 8)
    world = affine @ np.array([*gui.api.view.crosshair, 1.0])
    source = nib.load(str(mask)).affine
    np.testing.assert_allclose(world, source @ np.array([9.0, 1.0, 5.0, 1.0]))


def test_dataset_without_a_chosen_scan_stays(start, two_atlases):
    gui = start()
    panel = gui.panel()
    study = gui.tmp_path / "study"

    def refused():
        assert panel.message.get() == model.CHOOSE_SCAN_TEXT
        assert gui.ctrl.state.dataset.path == study
        assert not gui.api.external_mode and gui.api.derived_name is None
        assert gui.session.opened is None

    gui.ctrl.state.dataset.path = study
    gui.ctrl.state.dataset.is_open = True
    _open_ada(gui, panel)
    assert not gui.session.work.busy  # refused before a file is read
    gui.root.update()
    refused()

    gui.ctrl.state.dataset.path = None  # the dataset opens while the files are read
    gui.ctrl.state.dataset.is_open = False
    _open_ada(gui, panel)
    assert gui.session.work.busy
    gui.ctrl.state.dataset.path = study
    gui.ctrl.state.dataset.is_open = True
    gui.idle()
    refused()


def test_an_external_image_of_somebody_else_is_replaced_after_a_question(
    start, two_atlases, monkeypatch
):
    gui = start()
    panel = gui.panel()
    gui.api.open_external(np.zeros((4, 4, 4)), np.eye(4), name="theirs")
    answers, asked = [False, True], []

    def ask(title, question, **kwargs):
        asked.append(question)
        return answers.pop(0)

    monkeypatch.setattr(window.messagebox, "askyesno", ask)
    _open_ada(gui, panel)
    gui.idle()
    assert gui.api.scan_identity()["external"] == "theirs" and gui.session.opened is None
    _open_ada(gui, panel)
    gui.idle()
    assert gui.api.scan_identity()["external"] == "template mouse/ada 1"
    assert asked == [model.replace_question("theirs")] * 2
    _open_ada(gui, panel)  # its own image is replaced without a question
    gui.idle()
    assert len(asked) == 2 and gui.session.opened is not None


def test_somebody_elses_image_under_the_same_title_is_foreign(start, two_atlases, monkeypatch):
    gui = start()
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    title = "template mouse/ada 1"
    gui.api.open_external(np.zeros((4, 4, 4)), np.eye(4), name=title)  # somebody else
    asked = []

    def ask(heading, question, **kwargs):
        asked.append(question)
        return False

    monkeypatch.setattr(window.messagebox, "askyesno", ask)
    _open_ada(gui, panel)
    gui.idle()
    assert asked == [model.replace_question(title)]
    assert gui.api.layers.get_image()[0].shape == (4, 4, 4)
    panel.buttons["close"].invoke()
    gui.root.update()
    assert gui.api.external_mode and gui.api.layers.get_image()[0].shape == (4, 4, 4)


def test_close_leaves_a_template_that_another_image_covers(start, two_atlases):
    gui = start()
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    title = "template mouse/ada 1"
    data, affine = gui.api.layers.get_image()
    gui.api.show_derived(data, affine, name="theirs")  # somebody else
    gui.root.update()
    opened = gui.session.opened
    layers, tokens = gui.layers(), list(opened.tokens)
    assert panel.message.get() == f"Opened {title}."
    assert panel.buttons["close"].instate(["!disabled"]) and panel.atlas.get()
    panel.buttons["close"].invoke()
    gui.root.update()
    assert panel.message.get() == model.COVERED_TEXT
    assert gui.api.derived_name == "theirs" and gui.api.scan_identity()["external"] == title
    assert gui.layers() == layers
    assert gui.session.opened is opened and opened.tokens == tokens
    gui.api.close_derived()
    gui.root.update()
    panel.buttons["close"].invoke()
    gui.root.update()
    assert not gui.api.external_mode and gui.session.opened is None
    assert panel.message.get() == "" and panel.buttons["close"].instate(["disabled"])


@pytest.mark.parametrize("scan, loss", [
    (True, "close_derived"), (True, "show_derived"),
    (False, "close_external"), (False, "open_external"),
])
def test_template_layers_go_with_its_image(start, two_atlases, monkeypatch, caplog, scan, loss):
    gui = start()
    errors = []
    gui.root.report_callback_exception = lambda *error: errors.append(error)
    monkeypatch.setattr(window.messagebox, "askyesno", lambda *a, **kw: True)
    if scan:
        gui.load_scan(monkeypatch)
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    first = list(two_atlases.atlases)[0]
    opened = gui.session.opened
    assert gui.layers()[1:] == ["mask", first]

    def add_mine():
        data, affine = gui.api.layers.get_image()
        values = np.ones(data.shape[:3], np.uint8)
        gui.api.layers.add_overlay(values, affine, name="mine", kind="label")

    if scan:
        add_mine()
    other = (np.zeros((4, 4, 4)), np.eye(4))
    if loss == "close_derived":
        gui.api.close_derived()
    elif loss == "show_derived":
        gui.api.show_derived(*other, name="theirs")
    elif loss == "close_external":
        gui.api.close_external()
    else:
        gui.api.open_external(*other, name="theirs")
        add_mine()  # the viewer itself drops every layer of the image it replaces
    gui.root.update()
    kept = [] if loss == "close_external" else ["mine"]  # no image, no layer
    assert gui.layers()[1:] == kept
    assert opened.tokens == [] and opened.mask_id is None and opened.atlas_id is None

    shown = (gui.api.derived_name, gui.api.external_mode)
    panel.buttons["close"].invoke()
    gui.root.update()
    assert gui.session.opened is None and (gui.api.derived_name, gui.api.external_mode) == shown
    assert gui.layers()[1:] == kept

    _open_ada(gui, panel)
    gui.idle()
    assert gui.layers()[1:] == (kept if scan else []) + ["mask", first]
    assert errors == []
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


def _lose(gui, loss):
    """The viewer closes or replaces the image by the call ``loss``, not through the panel."""
    if loss.startswith("close_"):
        getattr(gui.api, loss)()
    else:
        getattr(gui.api, loss)(np.zeros((4, 4, 4)), np.eye(4), name="theirs")
    gui.root.update()


def _watch_errors(gui):
    errors = []
    gui.root.report_callback_exception = lambda *error: errors.append(error)
    return errors


def _no_errors(errors, caplog):
    assert errors == []
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


def _shows_nothing_opened(gui, panel):
    assert gui.session.opened is None
    assert panel.buttons["close"].instate(["disabled"])
    assert panel.atlas.get() == "" and not panel.atlas.cget("values")
    assert not panel.atlas.winfo_ismapped()


LOSSES = [
    (True, "close_derived"), (True, "show_derived"),
    (False, "close_external"), (False, "open_external"),
]


@pytest.mark.parametrize("scan, loss", LOSSES)
def test_the_panel_follows_when_the_viewer_closes_the_template(
    start, two_atlases, monkeypatch, caplog, scan, loss
):
    gui = start()
    errors = _watch_errors(gui)
    if scan:
        gui.load_scan(monkeypatch)
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    assert panel.message.get() == "Opened template mouse/ada 1."
    assert panel.buttons["close"].instate(["!disabled"]) and panel.atlas.get()
    _lose(gui, loss)
    assert panel.message.get() == ""
    _shows_nothing_opened(gui, panel)

    monkeypatch.setattr(window.messagebox, "askyesno", lambda *a, **kw: True)
    _open_ada(gui, panel)
    gui.idle()
    assert panel.message.get() == "Opened template mouse/ada 1."
    assert panel.buttons["close"].instate(["!disabled"]) and panel.atlas.get()
    _no_errors(errors, caplog)


@pytest.mark.parametrize("scan, loss", LOSSES)
def test_another_message_stays_when_the_template_goes(
    start, two_atlases, monkeypatch, caplog, scan, loss
):
    gui = start()
    errors = _watch_errors(gui)
    if scan:
        gui.load_scan(monkeypatch)
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    panel.say("Exported to the folder.")
    _lose(gui, loss)
    assert panel.message.get() == "Exported to the folder."
    _shows_nothing_opened(gui, panel)
    _no_errors(errors, caplog)


def test_the_covered_message_goes_with_the_template(start, two_atlases, caplog):
    gui = start()
    errors = _watch_errors(gui)
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    data, affine = gui.api.layers.get_image()
    gui.api.show_derived(data, affine, name="theirs")  # somebody else
    gui.root.update()
    panel.buttons["close"].invoke()
    gui.root.update()
    assert panel.message.get() == model.COVERED_TEXT
    _lose(gui, "close_external")
    assert panel.message.get() == ""
    _shows_nothing_opened(gui, panel)
    _no_errors(errors, caplog)


@pytest.mark.parametrize("scan, loss", [(True, "close_derived"), (False, "close_external")])
def test_the_template_goes_while_the_panel_is_closed(
    start, two_atlases, monkeypatch, caplog, scan, loss
):
    gui = start()
    errors = _watch_errors(gui)
    if scan:
        gui.load_scan(monkeypatch)
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    gui.main.extensions.close("Templates")
    gui.root.update()
    _lose(gui, loss)
    assert gui.session.opened is None
    panel = gui.panel()
    _shows_nothing_opened(gui, panel)
    _open_ada(gui, panel)
    gui.idle()
    assert panel.buttons["close"].instate(["!disabled"]) and panel.atlas.get()
    _no_errors(errors, caplog)


@pytest.mark.parametrize("scan", [False, True])
def test_the_own_close_and_open_of_the_panel_are_no_loss(
    start, two_atlases, monkeypatch, caplog, scan
):
    gui = start()
    errors = _watch_errors(gui)
    if scan:
        gui.load_scan(monkeypatch)
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    _open_ada(gui, panel)  # replaces its own image
    gui.idle()
    assert gui.session.opened is not None and panel.message.get() == "Opened template mouse/ada 1."
    assert panel.buttons["close"].instate(["!disabled"]) and panel.atlas.get()
    panel.buttons["close"].invoke()
    gui.root.update()
    assert panel.message.get() == ""
    _shows_nothing_opened(gui, panel)
    _no_errors(errors, caplog)


def test_the_chosen_resolution_is_opened(start, inputs, library, tmp_path):
    fine = write_image(
        tmp_path / "fine.nii.gz", np.arange(16**3, dtype=np.float32).reshape(16, 16, 16), voxel=0.5
    )
    register(
        "ada", "mouse", [inputs["image"], fine], mask=inputs["mask"],
        atlases=[AtlasSource(*inputs["atlases"][0])], root=library,
    )
    gui = start()
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    assert panel.resolution.winfo_ismapped() and not panel.atlas.winfo_ismapped()
    assert gui.api.layers.get_image()[0].shape == (8, 8, 8)
    panel.resolution.current(1)
    panel.resolution.event_generate("<<ComboboxSelected>>")
    gui.idle()
    assert gui.api.layers.get_image()[0].shape == (16, 16, 16)
    assert gui.layers()[1:] == ["mask", "regions"]


def test_versions_filter_refresh_and_a_damaged_entry(start, inputs, library):
    register("ada", "mouse", inputs["image"], root=library)
    register("ada", "mouse", inputs["image"], version="2", root=library)
    bob = register("bob", "rat", inputs["image"], root=library)
    (bob.path / "template.yaml").write_text("[", encoding="utf-8")
    gui = start()
    panel = gui.panel()

    def names():
        gui.root.update()
        return [tuple(str(v) for v in panel.tree.item(i, "values"))[:3] for i in panel.tree.get_children()]

    assert names() == [("ada", "mouse", "2"), ("bob", "rat", "1")]
    bad = panel.tree.get_children()[1]
    assert "bad" in panel.tree.item(bad, "tags") and "damaged" in panel.tree.item(bad, "values")[3]
    panel.tree.selection_set(bad)
    gui.root.update()
    for key in ("open", "export", "verify", "remove"):
        assert panel.buttons[key].instate(["disabled"]), key
    assert str(panel.tree.tag_configure("bad", "foreground")) == "gray"
    panel.all_versions.set(True)
    panel.show_rows()
    assert [row[2] for row in names()] == ["1", "2", "1"]
    panel.filter.set("rat")
    assert names() == [("bob", "rat", "1")]
    panel.filter.set("")
    register("cy", "mouse", inputs["image"], root=library)
    panel.buttons["refresh"].invoke()
    gui.idle()
    assert [row[0] for row in names()] == ["ada", "ada", "cy", "bob"]


def test_a_chosen_folder_is_offered_again(start, inputs, monkeypatch):
    gui = start()
    gui.panel().buttons["register"].invoke()
    form = gui.session.form
    offered = []

    def choose(answer):
        def dialog(**kwargs):
            offered.append(kwargs.get("initialdir"))
            return answer

        return dialog

    image = str(inputs["image"])
    monkeypatch.setattr(window.filedialog, "askopenfilenames", choose((image,)))
    monkeypatch.setattr(window.filedialog, "askopenfilename", choose(""))
    form.add_images()
    mask = form.variables["mask"]
    entry = next(w for w in form.inputs if w.winfo_class() == "TEntry" and str(w.cget("textvariable")) == str(mask))
    form._browse(entry, mask, window._NIFTI)
    assert offered == [None, str(inputs["folder"])]


def test_changed_file_is_named_and_nothing_opens(start, two_atlases):
    with two_atlases.image_path.open("ab") as handle:
        handle.write(b"x")
    gui = start()
    panel = gui.panel()
    _open_ada(gui, panel)
    gui.idle()
    assert two_atlases.image_path.name in panel.message.get()
    assert not gui.api.external_mode
