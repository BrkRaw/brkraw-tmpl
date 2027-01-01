"""The template window without Tk: list, form, orientation planes, opening and work thread."""

from __future__ import annotations

import csv
import subprocess
import sys
import threading
import time
import warnings
from dataclasses import replace
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from brkraw_tmpl import AtlasSource, window_model as model
from brkraw_tmpl.errors import TemplateError
from conftest import write_image


def register(inputs, root, name="ada", **keywords):
    keywords.setdefault("mask", inputs["mask"])
    keywords.setdefault("atlases", [AtlasSource(*item) for item in inputs["atlases"]])
    return model.library.register(name, "mouse", inputs["image"], root=root, **keywords)


def entries(inputs, **keywords):
    values = dict(
        images=(str(inputs["image"]),), mask=str(inputs["mask"]),
        atlases=tuple(tuple(str(part) for part in item) for item in inputs["atlases"]),
        name="ada", species="mouse",
    )
    values.update(keywords)
    return model.Entries(**values)


def test_import_loads_no_tk():
    code = (
        "import sys, brkraw_tmpl, brkraw_tmpl.window_model\n"
        "sys.exit('tkinter' in sys.modules or 'brkraw_viewer' in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_empty_library_says_what_to_do(library):
    rows = model.read_library(library)
    assert rows == [] and model.list_message(rows, []) == "No templates yet"


def test_rows_versions_filter_and_details(inputs, library):
    register(inputs, library, license="CC0", authors=["A B", "C D"], strain="C57")
    register(inputs, library, version="2")
    register(inputs, library, name="bob", mask=None, atlases=[])
    rows = model.read_library(library)
    assert [row.key for row in rows] == [
        ("mouse", "ada", "1"), ("mouse", "ada", "2"), ("mouse", "bob", "1")
    ]
    assert [row.version for row in model.visible_rows(rows)] == ["2", "1"]
    assert len(model.visible_rows(rows, all_versions=True)) == 3
    assert [row.name for row in model.visible_rows(rows, "MOU bo")] == ["bob"]
    assert model.list_message(rows, model.visible_rows(rows, "zzz")) == model.NO_MATCH_TEXT
    assert rows[0].resolution == "1 x 1 x 1 mm" and rows[0].atlases == ["regions"]
    assert len(rows[0].cells()) == 5
    listed = [(t.species, t.name, str(t.version)) for t in model.library.list_templates(root=library)]
    assert [row.key for row in model.visible_rows(rows)] == listed
    text = model.details_text(rows[0])
    assert "Strain: C57" in text and "Authors: A B; C D" in text and "License: CC0" in text
    assert "no license recorded" in model.details_text(rows[1])


def test_unreadable_entry_is_listed_with_its_reason(inputs, library):
    template = register(inputs, library)
    register(inputs, library, name="bob")
    (template.path / "template.yaml").write_text("[", encoding="utf-8")
    rows = model.read_library(library)
    assert [bool(row.error) for row in rows] == [True, False]
    assert "damaged" in rows[0].cells()[3]
    states = model.button_states(rows[0], busy=False, opened=False)
    assert not any(states[key] for key in ("open", "export", "verify", "remove"))
    assert states["register"] and states["refresh"]


def test_buttons_are_gray_while_work_runs(inputs, library):
    register(inputs, library)
    row = model.read_library(library)[0]
    assert not any(model.button_states(row, busy=True, opened=True).values())
    states = model.button_states(None, busy=False, opened=False)
    assert states["register"] and states["import"] and not states["open"] and not states["close"]


def test_form_needs_a_check_and_the_orientation(inputs):
    form = model.Form()
    assert not form.dirty and not form.can_check(False)
    form.set(entries(inputs))
    assert form.dirty and form.can_check(False) and not form.can_register(False)
    assert form.checked(form.entries, model.run_check(form.entries))
    assert not form.can_register(False)
    form.orientation_ok = True
    assert form.can_register(False) and not form.can_register(True)
    checked = form.entries
    form.set(entries(inputs, strain="x"))
    assert form.result is None and not form.orientation_ok and not form.can_register(False)
    assert not form.checked(checked, model.run_check(checked))


def test_the_start_of_a_check_voids_the_earlier_result(inputs):
    form = model.Form()
    form.set(entries(inputs))
    assert form.checked(form.entries, model.run_check(form.entries))
    form.orientation_ok = True
    assert form.can_register(False)
    form.start_check(entries(inputs))  # the same entries
    assert form.result is None and not form.orientation_ok
    assert not form.can_confirm() and not form.can_register(False)
    assert form.findings_text().startswith("Not checked yet")
    form.start_check(entries(inputs, strain="x"))
    assert form.entries == entries(inputs, strain="x")


def test_form_is_locked_and_stays_while_it_registers():
    form = model.Form()
    assert form.can_edit() and form.close_refusal() == ""
    form.registering = True
    assert not form.can_edit() and form.close_refusal() == model.REGISTERING_TEXT
    form.registering = False
    assert form.can_edit() and form.close_refusal() == ""


def test_missing_name_keeps_register_off(inputs):
    form = model.Form()
    form.set(entries(inputs, name=" "))
    form.checked(form.entries, model.run_check(form.entries))
    form.orientation_ok = True
    assert form.entries.missing() == ["name"] and not form.can_register(False)


def test_findings_have_errors_first_and_stop_the_preview(inputs, tmp_path):
    values = entries(inputs, mask=str(tmp_path / "none.nii"))
    result = model.run_check(values)
    levels = [finding.level for finding in result.findings]
    assert levels == sorted(levels, key=lambda level: level != "error")
    assert not result.passed and result.preview is None
    form = model.Form()
    form.set(values)
    form.checked(form.entries, result)
    assert "no such file" in form.findings_text() and not form.can_confirm()
    assert form.findings_text() == "\n".join(str(finding) for finding in result.findings)


def test_planes_follow_the_affine(tmp_path):
    data = np.zeros((20, 30, 10), np.float32)
    data[:4] = 100  # low first index: the right side, as the affine says
    affine = np.diag([-1.0, 1.0, 2.0, 1.0])
    affine[:3, 3] = [10, -15, -10]
    image = write_image(tmp_path / "las.nii.gz", data, affine=affine)
    result = model.run_check(model.Entries(images=(str(image),)))
    axial, coronal, sagittal = model.planes(result.preview, side=1000)
    assert (axial.left, axial.right, axial.top, axial.bottom) == ("L", "R", "A", "P")
    assert (coronal.top, coronal.bottom) == ("S", "I")
    assert (sagittal.left, sagittal.right) == ("P", "A")
    for plane in (axial, coronal, sagittal):
        assert max(plane.rgb.shape[:2]) <= 256
    assert axial.rgb[:, -1].mean() > 200 and axial.rgb[:, 0].mean() < 50
    # 30 mm along A, 20 mm along R
    assert axial.rgb.shape[:2] == (256, 171)


def test_planes_show_atlas_colors_and_mask_outline(inputs):
    preview = model.run_check(entries(inputs)).preview
    axial = model.planes(preview, "regions", side=64)[0].rgb
    colors = {tuple(int(v) for v in pixel) for pixel in axial.reshape(-1, 3)}
    assert model.MASK_COLOR in colors
    assert any(len(set(color)) > 1 and color != model.MASK_COLOR for color in colors)


def test_outline_is_the_surface_of_the_mask():
    mask = np.zeros((7, 7, 7), bool)
    mask[1:6, 1:6, 1:6] = True
    edge = model.outline(mask)
    assert edge.sum() == 5**3 - 3**3 and not edge[3, 3, 3]


def test_register_passes_the_entries_and_refuses_word_for_word(inputs, library):
    values = entries(inputs, authors="A\n\nB ", license="CC0", version="3")
    assert model.run_register(values, library) == ("mouse", "ada", "3")
    metadata = model.read_library(library)[0].metadata
    assert metadata["authors"] == ["A", "B"] and metadata["license"] == "CC0"
    with pytest.raises(TemplateError, match="already has version 3") as refused:
        model.run_register(values, library)
    assert model.error_text(refused.value) == str(refused.value)


def test_export_import_verify_and_remove(inputs, library, tmp_path):
    register(inputs, library)
    row = model.read_library(library)[0]
    assert "warning: no license is recorded" in model.run_export(row, str(tmp_path), library)
    other = tmp_path / "other"
    archive = str(tmp_path / "mouse_ada_1.zip")
    key, text = model.run_import(archive, other)
    assert key == ("mouse", "ada", "1") and text.startswith("Imported")
    assert "already there" in model.run_import(archive, other)[1]
    assert "as registered" in model.run_verify(row, library)
    question = model.remove_question(row)
    assert "mouse/ada version 1" in question and "originals stay" in question
    model.run_remove(row, library)
    assert model.read_library(library) == [] and inputs["image"].is_file()


def test_changed_file_is_named_and_nothing_is_loaded(inputs, library):
    template = register(inputs, library)
    with template.mask_path.open("ab") as handle:
        handle.write(b"x")
    row = model.read_library(library)[0]
    with pytest.raises(TemplateError, match=template.mask_path.name):
        model.load_open(row, root=library)


class FakeEvents:
    def __init__(self):
        self.subscribers, self.count = {}, 0

    def subscribe(self, name, callback):
        self.count += 1
        self.subscribers[self.count] = (name, callback)
        return self.count

    def unsubscribe(self, token):
        del self.subscribers[token]

    def emit(self, name):
        for event, callback in list(self.subscribers.values()):
            if event == name:
                callback(name="x")


class FakeViewer:
    """The calls of viewer_api used to open a template; images are shown as RAS."""

    def __init__(self, scan=False):
        self.scan = scan
        self.derived_name = self.external = None
        self.shown = None
        self.overlays, self.names, self.colors = {}, {}, {}
        self.layers = self
        self.events = FakeEvents()
        self.declines = False
        self.view = SimpleNamespace(crosshair=(0, 0, 0))

    def scan_identity(self):
        if self.external:
            return {"external": self.external}
        return {"dataset_path": "study"} if self.scan else None

    def _show(self, data, affine):
        orientation = nib.orientations.io_orientation(affine)
        inverse = nib.orientations.inv_ornt_aff(orientation, data.shape[:3])
        self.shown = (nib.orientations.apply_orientation(data, orientation), affine @ inverse)

    def show_derived(self, data, affine, *, name):
        self._show(data, affine)
        self.derived_name = name
        self.events.emit("derived_shown")

    def close_derived(self):
        if self.derived_name is not None:
            self.derived_name = None
            self.events.emit("derived_closed")

    def open_external(self, data, affine, *, name):
        if self.declines:
            return
        self.close_derived()
        self.close_external()
        self._show(data, affine)
        self.external = name
        self.events.emit("external_opened")

    def close_external(self):
        if self.external is not None:
            self.external = None
            self.events.emit("external_closed")

    def get_image(self, copy=True):
        return self.shown

    def add_overlay(self, data, affine, *, name, kind, alpha, layer_id):
        assert data.shape == self.shown[0].shape[:3] and np.allclose(affine, self.shown[1])
        self.overlays[layer_id] = (name, data)
        return layer_id

    def remove_overlay(self, layer_id):
        if layer_id not in self.overlays:
            raise ValueError("layer_id: unknown")
        del self.overlays[layer_id]

    def set_label_name(self, layer_id, index, name):
        self.names[(self.overlays[layer_id][0], index)] = name

    def set_label_color(self, layer_id, index, rgb):
        self.colors[(self.overlays[layer_id][0], index)] = rgb


@pytest.mark.parametrize("scan", [False, True])
def test_open_change_atlas_and_close(inputs, library, scan):
    second = ("other",) + tuple(inputs["atlases"][0][1:])
    register(inputs, library, atlases=[AtlasSource(*inputs["atlases"][0]), AtlasSource(*second)])
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer(scan)
    api.overlays["theirs"] = ("theirs", None)
    path = "study" if scan else None
    opened = model.open_in_viewer(api, data, path)
    assert opened.mode == ("derived" if scan else "external")
    # atlas order is that of the record
    first, other = list(data.atlases)
    assert [name for name, _ in api.overlays.values()] == ["theirs", "mask", first]
    assert api.names[(first, 1)] == "cortex" and api.names[(first, 2)] == "thalamus"
    assert len(api.colors[(first, 1)]) == 3
    model.set_atlas(api, opened, other)
    assert [name for name, _ in api.overlays.values()] == ["theirs", "mask", other]
    model.close_in_viewer(api, opened)
    assert list(api.overlays) == ["theirs"]
    assert api.derived_name is None and api.external is None
    assert not api.events.subscribers


def test_region_names_reach_the_viewer_as_the_library_gives_them(inputs, library):
    table = inputs["folder"] / "names.csv"
    table.write_text('index,name\n1,deep  layer\n2,"left\tcortex"\n', encoding="utf-8")
    name, image, _ = inputs["atlases"][0]
    register(inputs, library, atlases=[AtlasSource(name, image, table)])
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer()
    opened = model.open_in_viewer(api, data, None)
    assert api.names[(name, 1)] == "deep  layer"
    assert api.names[(name, 2)] == "left cortex"
    values, affine, labels = data.atlases[name]
    data.atlases[name] = (values, affine, [replace(labels[0], name="a  b\tc\r\nd\ne")])
    model.set_atlas(api, opened, name)
    assert api.names[(name, 1)] == "a  b c d e"


class _RefusingView:
    @property
    def crosshair(self):
        return (0, 0, 0)

    @crosshair.setter
    def crosshair(self, xyz):
        raise ValueError("crosshair: refused")


@pytest.mark.parametrize("scan", [False, True])
def test_the_crosshair_goes_to_the_middle_of_the_template(tmp_path, library, scan):
    image = write_image(tmp_path / "i.nii.gz", np.ones((8, 10, 12), np.float32))
    values = np.zeros((8, 10, 12), np.uint8)
    values[5:8, 0:3, 8:11] = 1  # near a corner
    mask = write_image(tmp_path / "m.nii.gz", values)
    path = "study" if scan else None
    cases = (("masked", mask, (6, 1, 9)), ("plain", None, (4, 5, 6)))
    for name, chosen, expected in cases:
        model.library.register(name, "mouse", image, mask=chosen, root=library)
        row = next(r for r in model.read_library(library) if r.name == name)
        data = model.load_open(row, root=library)
        api = FakeViewer(scan)
        model.open_in_viewer(api, data, path)
        assert api.view.crosshair == expected, name

    api = FakeViewer(scan)
    api.view = _RefusingView()
    opened = model.open_in_viewer(api, data, path)  # nothing is raised
    assert opened.ours and (api.derived_name if scan else api.external) == data.title


def test_atlas_lands_at_its_world_position_in_a_flipped_image(tmp_path, library):
    affine = np.diag([-1.0, 1.0, 1.0, 1.0])
    values = np.zeros((6, 6, 6), np.int16)
    values[0, 1, 2] = 1
    image = write_image(tmp_path / "i.nii.gz", values.astype(np.float32) + 1, affine=affine)
    atlas = write_image(tmp_path / "a.nii.gz", values, affine=affine)
    table = tmp_path / "t.json"
    table.write_text('{"1": "dot"}', encoding="utf-8")
    model.library.register("flip", "rat", image, atlases=[AtlasSource("a", atlas, table)], root=library)
    api = FakeViewer()
    model.open_in_viewer(api, model.load_open(model.read_library(library)[0], root=library))
    (_, shown), = api.overlays.values()
    assert np.argwhere(shown).tolist() == [[5, 1, 2]]


def test_dataset_without_a_chosen_scan_is_refused(inputs, library):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer()  # no scan is shown: scan_identity() is None
    assert model.open_refusal(api, "study") == model.CHOOSE_SCAN_TEXT
    assert model.open_refusal(api, None) == ""
    for replace in (False, True):
        with pytest.raises(TemplateError, match="Choose a scan first"):
            model.open_in_viewer(api, data, "study", replace=replace)
    assert api.external is None and api.derived_name is None and not api.overlays


def test_an_external_image_of_somebody_else_needs_a_yes(inputs, library):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer()
    assert model.foreign_external(api, None) == ""
    opened = model.open_in_viewer(api, data)
    assert model.foreign_external(api, opened) == ""
    api.external = "theirs"
    assert model.foreign_external(api, opened) == "theirs"
    assert "'theirs'" in model.replace_question("theirs")
    with pytest.raises(TemplateError, match="did not open"):
        model.open_in_viewer(api, data)
    assert api.external == "theirs"
    model.open_in_viewer(api, data, replace=True)
    assert api.external == data.title


def test_the_same_title_does_not_make_an_image_ours(inputs, library):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer()
    opened = model.open_in_viewer(api, data)
    assert opened.ours and model.foreign_external(api, opened) == ""
    api.open_external(data.image, data.affine, name=data.title)  # somebody else
    assert model.foreign_external(api, opened) == data.title
    with pytest.raises(TemplateError, match="not shown any more"):
        model.set_atlas(api, opened, "regions")
    model.close_in_viewer(api, opened)
    assert api.external == data.title and not api.events.subscribers


@pytest.mark.parametrize("scan", [False, True])
def test_a_derived_image_of_somebody_else_stays(inputs, library, scan):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer(scan)
    opened = model.open_in_viewer(api, data, "study" if scan else None)
    api.show_derived(data.image, data.affine, name=data.title)  # somebody else
    assert not opened.ours
    model.close_in_viewer(api, opened)
    assert api.derived_name == data.title


def test_an_external_image_is_ours_again_when_the_derived_one_on_it_is_closed(inputs, library):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer()
    opened = model.open_in_viewer(api, data)
    api.show_derived(data.image, data.affine, name="theirs")
    assert model.foreign_external(api, opened) == data.title
    api.close_derived()
    assert opened.ours and model.foreign_external(api, opened) == ""
    model.close_in_viewer(api, opened)
    assert api.external is None


def test_close_is_refused_while_another_image_covers_the_external_template(inputs, library):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer()
    assert model.close_refusal(None) == ""
    opened = model.open_in_viewer(api, data)
    assert model.close_refusal(opened) == ""
    api.show_derived(data.image, data.affine, name="theirs")
    assert model.close_refusal(opened) == model.COVERED_TEXT
    api.close_derived()
    assert model.close_refusal(opened) == ""
    api.open_external(data.image, data.affine, name="theirs")  # the template is gone
    api.show_derived(data.image, data.affine, name="theirs too")
    assert model.close_refusal(opened) == ""
    model.close_in_viewer(api, opened)
    assert api.external == "theirs" and api.derived_name == "theirs too"


def test_close_is_not_refused_for_a_template_shown_over_a_dataset(inputs, library):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer(scan=True)
    opened = model.open_in_viewer(api, data, "study")
    api.show_derived(data.image, data.affine, name="theirs")
    assert model.close_refusal(opened) == ""


def _open_beside_a_foreign_layer(library, scan):
    """A template opened over a scan or alone, next to a layer of somebody else."""
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer(scan)
    api.overlays["theirs"] = ("theirs", None)
    opened = model.open_in_viewer(api, data, "study" if scan else None)
    assert len(api.overlays) == 3  # theirs, mask, atlas
    return api, data, opened


@pytest.mark.parametrize("scan, loss", [
    (True, "close_derived"), (True, "show_derived"),
    (False, "close_external"), (False, "open_external"), (False, "covered, then open_external"),
])
def test_the_layers_go_with_the_template_image(inputs, library, scan, loss):
    register(inputs, library)
    api, data, opened = _open_beside_a_foreign_layer(library, scan)
    if loss.startswith("close_"):
        getattr(api, loss)()
    else:
        if loss.startswith("covered"):
            api.show_derived(data.image, data.affine, name="cover")
        show = api.show_derived if loss == "show_derived" else api.open_external
        show(data.image, data.affine, name="theirs")
    assert set(api.overlays) == {"theirs"} and not api.events.subscribers
    assert not opened.ours and opened.mask_id is None and opened.atlas_id is None
    shown = (api.derived_name, api.external)
    assert model.close_refusal(opened) == ""
    model.close_in_viewer(api, opened)
    assert (api.derived_name, api.external) == shown and set(api.overlays) == {"theirs"}
    again = model.open_in_viewer(api, data, "study" if scan else None, replace=True)
    assert again.ours and len(api.overlays) == 3
    model.close_in_viewer(api, again)
    assert set(api.overlays) == {"theirs"} and not api.events.subscribers


@pytest.mark.parametrize("scan, loss", [
    (True, "close_derived"), (True, "show_derived"),
    (False, "close_external"), (False, "open_external"),
])
def test_the_loss_of_the_template_is_told_once(inputs, library, scan, loss):
    register(inputs, library)
    api, data, opened = _open_beside_a_foreign_layer(library, scan)
    told = []
    opened.on_lost = lambda gone: told.append((gone, gone.lost, set(api.overlays)))
    if loss.startswith("close_"):
        getattr(api, loss)()
    else:
        getattr(api, loss)(data.image, data.affine, name="theirs")
    api.close_derived()
    api.close_external()
    assert told == [(opened, True, {"theirs"})]


@pytest.mark.parametrize("scan", [False, True])
def test_a_cover_and_the_own_close_are_not_told_as_a_loss(inputs, library, scan):
    register(inputs, library)
    api, data, opened = _open_beside_a_foreign_layer(library, scan)
    told = []
    opened.on_lost = told.append
    if not scan:
        api.show_derived(data.image, data.affine, name="cover")
        api.close_derived()
    model.close_in_viewer(api, opened)
    assert told == [] and not opened.lost


def test_a_cover_leaves_the_layers_of_an_external_template(inputs, library):
    register(inputs, library)
    api, data, opened = _open_beside_a_foreign_layer(library, False)
    layers = set(api.overlays)
    api.show_derived(data.image, data.affine, name="cover")
    assert set(api.overlays) == layers
    api.close_derived()
    assert opened.ours and set(api.overlays) == layers
    api.close_external()
    assert set(api.overlays) == {"theirs"} and not api.events.subscribers


def test_an_image_the_viewer_declined_is_not_opened(inputs, library):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer()
    api.declines = True
    with pytest.raises(TemplateError, match="kept what it shows"):
        model.open_in_viewer(api, data)
    assert api.external is None and not api.overlays and not api.events.subscribers


def test_an_entry_without_a_known_version_is_left_alone(inputs, library, monkeypatch):
    register(inputs, library)
    register(inputs, library, version="2")

    def refused(folder):
        raise PermissionError("not allowed")

    with monkeypatch.context() as patch:
        patch.setattr(model.library, "_versions", refused)
        (row,) = model.read_library(library)
    states = model.button_states(row, busy=False, opened=False)
    assert not any(states[key] for key in ("open", "export", "verify", "remove"))
    with pytest.raises(TemplateError, match="nothing was removed"):
        model.run_remove(row, library)
    assert [r.version for r in model.read_library(library)] == ["1", "2"]


def test_remove_takes_only_the_version_of_the_question(inputs, library):
    register(inputs, library)
    register(inputs, library, version="2")
    row = model.read_library(library)[1]
    assert "version 2" in model.remove_question(row)
    model.run_remove(row, library)
    assert [r.version for r in model.read_library(library)] == ["1"]


def test_missing_file_is_named_and_nothing_is_loaded(inputs, library):
    template = register(inputs, library)
    row = model.read_library(library)[0]
    template.mask_path.unlink()
    with pytest.raises(TemplateError, match=template.mask_path.name + " is missing"):
        model.load_open(row, root=library)


def two_resolutions(inputs, library, tmp_path):
    """The image at 1 and 0.5 mm; two atlases at 1 mm with red and blue in their tables."""
    fine = write_image(
        tmp_path / "fine.nii.gz", np.arange(16**3, dtype=np.float32).reshape(16, 16, 16), voxel=0.5
    )
    atlas = inputs["atlases"][0][1]
    atlases = []
    for name, color in (("red", "#ff0000"), ("blue", "#0000ff")):
        table = tmp_path / f"{name}.tsv"
        table.write_text(
            f"index\tname\tcolor\n1\t{name} one\t{color}\n2\t{name} two\t{color}\n",
            encoding="utf-8",
        )
        atlases.append((name, str(atlas), str(table)))
    model.library.register(
        "ada", "mouse", [inputs["image"], fine], mask=inputs["mask"],
        atlases=[AtlasSource(*item) for item in atlases], root=library,
    )
    return fine, atlases


def test_choosing_among_resolutions_and_atlases(inputs, library, tmp_path):
    two_resolutions(inputs, library, tmp_path)
    row = model.read_library(library)[0]
    assert row.resolutions == ["1 x 1 x 1 mm", "0.5 x 0.5 x 0.5 mm"]
    assert row.atlases == ["red", "blue"]
    for index, side in enumerate((8, 16)):
        data = model.load_open(row, index, root=library)
        assert data.image.shape == (side, side, side)
        api = FakeViewer()
        opened = model.open_in_viewer(api, data)
        assert opened.atlas == "red"
        for name, color in (("red", (255, 0, 0)), ("blue", (0, 0, 255))):
            model.set_atlas(api, opened, name)
            (_, mask), (shown_name, shown) = api.overlays.values()
            assert shown_name == name and shown.shape == mask.shape == data.image.shape
            assert set(np.unique(shown).tolist()) == {0, 1, 2}
            assert api.colors[(name, 1)] == color and api.names[(name, 2)] == f"{name} two"
        model.close_in_viewer(api, opened)
        assert not api.overlays and api.external is None


def test_preview_of_each_atlas_on_another_resolution(inputs, tmp_path, library):
    fine, atlases = two_resolutions(inputs, library, tmp_path)
    result = model.run_check(
        entries(inputs, images=(str(fine), str(inputs["image"])), atlases=tuple(atlases))
    )
    assert result.passed, result.findings
    preview = result.preview
    assert preview.mask.shape == preview.atlases["red"].shape == (16, 16, 16)
    for name, channel, other in (("red", 0, 2), ("blue", 2, 0)):
        rgb = model.planes(preview, name, side=64)[0].rgb.astype(int)
        assert (rgb[..., channel] - rgb[..., other]).max() > 100
        yellow = (rgb == model.MASK_COLOR).all(axis=2)
        assert yellow.any() and (rgb[..., other] - rgb[..., channel])[~yellow].max() <= 0


def test_an_entry_that_cannot_be_listed_does_not_hide_the_others(inputs, library, monkeypatch):
    register(inputs, library)
    register(inputs, library, name="bob")
    versions = model.library._versions

    def refused(folder):
        if folder.name == "ada":
            raise PermissionError("not allowed to read ada")
        return versions(folder)

    monkeypatch.setattr(model.library, "_versions", refused)
    rows = model.read_library(library)
    assert [(row.name, row.error) for row in rows] == [("ada", "not allowed to read ada"), ("bob", "")]


def test_missing_members():
    dataset = SimpleNamespace(path=None)
    app = SimpleNamespace(viewer_api=FakeViewer(), state=SimpleNamespace(dataset=dataset))
    assert model.missing_members(app) == []
    assert model.missing_members(SimpleNamespace(viewer_api=FakeViewer())) == ["state.dataset.path"]
    assert model.missing_members(SimpleNamespace()) == ["viewer_api", "state.dataset.path"]


def test_missing_calls():
    assert model.missing_calls(None) == ["viewer_api"]
    lacking = model.missing_calls(SimpleNamespace(layers=SimpleNamespace()))
    assert "show_derived" in lacking and "layers.add_overlay" in lacking
    assert model.missing_calls(FakeViewer()) == []


def test_one_work_at_a_time_and_the_result_by_poll():
    work, gate, taken, seen = model.Work(), threading.Event(), [], []
    work.listeners.append(lambda: seen.append(work.busy))
    assert work.start("waiting", lambda: gate.wait(10) and 7, lambda *a: taken.append(a))
    assert work.busy and not work.start("second", lambda: 1, lambda *a: None)
    assert not work.poll() and taken == []
    gate.set()
    end = time.monotonic() + 10
    while not work.poll():
        assert time.monotonic() < end
        time.sleep(0.01)
    assert taken == [(7, None)] and seen == [True, False]
    work.listeners.append(lambda: False)
    work.start("failing", lambda: 1 / 0, lambda *a: taken.append(a))
    while not work.poll():
        time.sleep(0.01)
    assert isinstance(taken[-1][1], ZeroDivisionError) and len(work.listeners) == 1


def test_warnings_alone_let_register_be_enabled(inputs, tmp_path):
    values = np.zeros((8, 8, 8), np.uint8)
    values[1:7, 1:7, 1:7] = 2  # not 0 and 1: a warning
    mask = write_image(tmp_path / "two.nii", values)
    form = model.Form()
    form.set(entries(inputs, mask=str(mask)))
    result = model.run_check(form.entries)
    assert result.findings and {finding.level for finding in result.findings} == {"warning"}
    assert form.checked(form.entries, result) and result.passed
    assert not form.can_register(False)
    form.orientation_ok = True
    assert form.can_register(False)


def test_mixed_findings_are_errors_first_in_the_order_of_the_package(inputs, tmp_path):
    values = np.zeros((8, 8, 8), np.uint8)
    values[1:7, 1:7, 1:7] = 2
    mask = write_image(tmp_path / "two.nii", values)
    table = tmp_path / "short.json"
    table.write_text('{"1": "cortex", "9": "nowhere"}', encoding="utf-8")
    image = str(inputs["atlases"][0][1])
    atlases = (("one", image, str(table)), ("two", image, str(table)))
    values = entries(inputs, mask=str(mask), atlases=atlases)
    given = model.inspect(list(values.images), values.mask, values.atlas_sources()).findings
    errors = [str(finding) for finding in given if finding.level == "error"]
    warned = [str(finding) for finding in given if finding.level != "error"]
    assert len(errors) >= 2 and len(warned) >= 2
    assert [str(finding) for finding in given] != errors + warned  # there is something to sort
    result = model.run_check(values)
    assert [str(finding) for finding in result.findings] == errors + warned
    form = model.Form()
    form.set(values)
    form.checked(values, result)
    assert form.findings_text() == "\n".join(errors + warned)


def test_form_texts_and_an_unchanged_set(inputs):
    form = model.Form()
    assert form.findings_text() == ""  # what is missing is said instead
    assert model.Entries().missing() == ["image", "name", "species"]
    assert model.Entries(atlases=(("", " ", ""),)).atlas_sources() == []
    values = entries(inputs)
    form.set(values)
    assert form.findings_text().startswith("Not checked yet") and form.requires_text() == ""
    result = model.CheckResult([], None)
    form.checked(values, result)
    assert form.findings_text() == "No findings."
    form.set(entries(inputs))  # the same entries: the check holds
    assert form.result is result


def test_planes_of_a_four_dimensional_image_without_finite_values(tmp_path):
    data = np.full((6, 6, 6, 2), np.nan, np.float32)
    image = write_image(tmp_path / "nan.nii.gz", data)
    preview = model.run_check(model.Entries(images=(str(image),))).preview
    assert preview.image.shape == (6, 6, 6) and preview.window == (0.0, 1.0)
    empty = replace(preview, mask=np.zeros((6, 6, 6), bool))
    assert not any(plane.rgb.any() for plane in model.planes(empty, side=12))


def test_list_and_details_of_nothing_and_of_an_unreadable_entry(inputs, library):
    register(inputs, library)
    rows = model.read_library(library)
    assert model.list_message(rows, rows) == "" and model.details_text(None) == ""
    broken = replace(rows[0], error="damaged record")
    assert model.details_text(broken).splitlines()[1:] == ["cannot be read: damaged record"]
    assert model.error_text(KeyError()) == "KeyError"


def test_what_is_no_entry_is_passed_over(inputs, library):
    register(inputs, library)
    (library / "notes.txt").write_text("x", encoding="utf-8")
    (library / ".hidden").mkdir()
    (library / "mouse" / ".partial").mkdir()
    (library / "mouse" / "readme.txt").write_text("x", encoding="utf-8")
    (library / "mouse" / "empty").mkdir()
    assert [(row.species, row.name) for row in model.read_library(library)] == [("mouse", "ada")]


def test_a_species_folder_that_cannot_be_read_is_listed(inputs, library, monkeypatch):
    register(inputs, library)
    (library / "rat").mkdir()
    iterdir = type(library).iterdir

    def refused(folder):
        if folder.name == "rat":
            raise PermissionError("not allowed to read rat")
        return iterdir(folder)

    monkeypatch.setattr(type(library), "iterdir", refused)
    rows = model.read_library(library)
    assert [(row.species, row.name, row.error) for row in rows] == [
        ("mouse", "ada", ""), ("rat", "", "not allowed to read rat")
    ]


def test_a_record_without_an_image_is_unreadable(inputs, library):
    template = register(inputs, library)
    record = template.path / "template.yaml"
    content = model.library.yaml.safe_load(record.read_text(encoding="utf-8"))
    content["images"] = []
    record.write_text(model.library.yaml.safe_dump(content), encoding="utf-8")
    (row,) = model.read_library(library)
    assert row.error == "the record names no image"


def test_a_file_that_was_not_registered_is_named_but_stops_nothing(inputs, library):
    template = register(inputs, library)
    (template.path / "extra.txt").write_text("x", encoding="utf-8")
    row = model.read_library(library)[0]
    assert "extra.txt was not registered" in model.run_verify(row, library)
    assert model.load_open(row, root=library).image.shape == (8, 8, 8)


def test_export_passes_on_only_user_warnings(inputs, library, monkeypatch):
    register(inputs, library)

    def export(*args, **kwargs):
        warnings.warn("for the user", UserWarning)
        warnings.warn("for a developer", DeprecationWarning)
        return "out.zip"

    monkeypatch.setattr(model.package, "export_template", export)
    text = model.run_export(model.read_library(library)[0], "folder", library)
    assert text == "Exported to out.zip\nwarning: for the user"


def test_a_result_that_starts_the_next_work_and_a_listener_that_leaves():
    work = model.Work()
    assert work.poll()  # nothing runs

    def leave():
        work.listeners.remove(leave)
        return False

    work.listeners.append(leave)
    work.changed()
    assert work.listeners == []

    seen = []
    second = lambda result, error: seen.append(result)
    work.start("first", lambda: 1, lambda *a: work.start("second", lambda: 2, second))
    end = time.monotonic() + 10
    while not work.poll():  # False also in the poll that starts the second work
        assert time.monotonic() < end
        time.sleep(0.01)
    assert seen == [2]


def test_only_names_of_shown_labels_are_set_and_a_missing_color_is_gray(inputs, library):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    name = next(iter(data.atlases))
    values, affine, labels = data.atlases[name]
    absent = replace(labels[0], number=9, name="nowhere")
    data.atlases[name] = (values, affine, [replace(labels[0], color=None), absent])
    data.mask = data.mask[..., None]  # a fourth axis of one is taken off
    api = FakeViewer()
    model.open_in_viewer(api, data)
    assert set(api.names) == {("mask", 1), (name, 1)}
    assert api.colors[(name, 1)] == (128, 128, 128)


def test_an_empty_mask_gets_a_layer_without_a_label_name(inputs, library):
    register(inputs, library, atlases=[])
    data = model.load_open(model.read_library(library)[0], root=library)
    data.mask = np.zeros_like(data.mask)
    api = FakeViewer()
    opened = model.open_in_viewer(api, data)
    assert opened.mask_id in api.overlays and not api.names


def test_a_layer_that_cannot_be_added_takes_everything_away_again(inputs, library):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer()
    add = api.add_overlay

    def refuse_the_atlas(values, affine, **keywords):
        if keywords["name"] != "mask":
            raise ValueError("no more layers")
        return add(values, affine, **keywords)

    api.add_overlay = refuse_the_atlas
    with pytest.raises(ValueError, match="no more layers"):
        model.open_in_viewer(api, data)
    assert api.external is None and not api.overlays and not api.events.subscribers


@pytest.mark.parametrize("scan", [False, True])
def test_close_copes_with_what_changed_without_an_event(inputs, library, scan):
    register(inputs, library)
    data = model.load_open(model.read_library(library)[0], root=library)
    api = FakeViewer(scan)
    opened = model.open_in_viewer(api, data, "study" if scan else None)
    api.overlays.clear()  # the viewer dropped the layers
    if scan:
        api.derived_name = "theirs"
    else:
        api.external = "theirs"
    model.close_in_viewer(api, opened)
    assert (api.derived_name if scan else api.external) == "theirs"
    assert not api.events.subscribers


def test_what_is_missing_is_one_line_made_from_the_entries(inputs):
    form = model.Form()
    assert form.requires_text() == "Requires: image, name, species"
    form.set(entries(inputs, species="", suffix="T2 w"))
    assert form.requires_text() == "Requires: species, contrast (letters and digits)"
    form.set(entries(inputs, atlases=(("a", "", "t"), (" ", "", ""), ("", "i", ""))))
    assert form.requires_text() == "Requires: atlas 1 image, atlas 3 labels, atlas 3 name"
    # The form leaves out a box without any entry; the numbers are those of its boxes.
    form.set(entries(inputs, atlases=(("a", "i", ""),)))
    assert form.requires_text([2]) == "Requires: atlas 2 labels"
    form.set(entries(inputs))
    assert form.requires_text() == ""


@pytest.mark.parametrize("changes, text", [
    ({}, ""),
    ({"images": (), "name": "", "species": ""}, "Requires: image, name, species"),
    ({"images": (), "name": "", "species": "", "suffix": ""},
     "Requires: image, name, species and 1 more"),
    ({"atlases": (("a", "", ""),) * 30},
     "Requires: atlas 1 image, atlas 1 labels, atlas 2 image and 57 more"),
], ids=["0", "3", "4", "60"])
def test_the_line_names_at_most_three_missing_things(inputs, changes, text):
    form = model.Form()
    form.set(entries(inputs, **changes))
    assert form.requires_text() == text
    assert form.register_need(False) == (text or "Requires: a check without errors")


@pytest.mark.parametrize("contrast", ["T2 w", "T2_w", "T2-w", "T2/w", "T2.w", "", " "])
def test_a_contrast_that_is_no_name_keeps_register_off(inputs, library, contrast):
    form = model.Form()
    form.set(entries(inputs, suffix=contrast))
    form.checked(form.entries, model.run_check(form.entries))
    form.orientation_ok = True
    assert not form.can_register(False) and "contrast" in form.register_need(False)
    assert model.contrast_note(contrast) == ""
    with pytest.raises(TemplateError, match="letters and digits only"):
        model.run_register(form.entries, library)


def test_a_contrast_of_ones_own_is_registered_and_noted(inputs, library):
    assert model.CONTRASTS[0] == "T2w" and set(model.CONTRASTS) == set(model.library.SUFFIXES)
    assert len(model.CONTRASTS) == len(model.library.SUFFIXES)
    assert model.contrast_note("SORDINO") == "not a BIDS name"
    assert not any(model.contrast_note(name) for name in model.CONTRASTS)
    model.run_register(entries(inputs, suffix="SORDINO"), library)
    (row,) = model.read_library(library)
    assert row.metadata["suffix"] == "SORDINO"
    assert model.load_open(row, root=library).image.shape == (8, 8, 8)


def test_gray_buttons_say_what_they_require(inputs, library):
    form = model.Form()
    assert form.check_need(False) == "Requires: image"
    assert form.register_need(False) == form.requires_text()
    form.set(entries(inputs))
    assert form.check_need(False) == "" and form.check_need(True) == model.RUNNING_NEED
    assert form.register_need(False) == form.confirm_need(False) == "Requires: a check without errors"
    form.checked(form.entries, model.run_check(form.entries))
    assert form.confirm_need(False) == "" and "orientation" in form.register_need(False)
    form.orientation_ok = True
    assert form.register_need(False) == "" and form.register_need(True) == model.RUNNING_NEED

    register(inputs, library)
    (row,) = model.read_library(library)
    for case in ((None, False, False), (row, False, False), (row, True, True),
                 (replace(row, error="x"), False, True)):
        states, needs = model.button_states(*case), model.button_needs(*case)
        assert {key: not text for key, text in needs.items()} == states
        assert all(text == "" or text.startswith("Requires: ") for text in needs.values())


def test_the_details_name_how_many_are_filled():
    assert model.details_title(model.Entries(), False) == "Details (optional)"
    filled = model.Entries(name="ada", species="mouse", strain="C57", authors="A\nB", age=" ")
    assert model.details_title(filled, False) == "Details (2 filled)"
    assert model.details_title(filled, True) == "Details (optional)"


@pytest.mark.parametrize("file, name", [
    ("Allen_2017-v3.nii.gz", "Allen2017v3"), ("a.b.nii", "ab"), ("X.NII.GZ", "X"),
    ("con.nii", ""), ("___.nii.gz", ""), (".nii.gz", ""), ("plain", "plain"),
])
def test_a_name_from_the_file_name(tmp_path, file, name):
    assert model.suggested_name(str(tmp_path / file)) == name


def test_the_one_table_beside_an_atlas_image_is_taken(tmp_path):
    table = '{"1": "cortex"}'
    image = str(tmp_path / "atlas.v2.nii.gz")
    for other in ("atlas.txt", "atlas.v2b.txt", "atlas.v20.csv", "xatlas.v2.txt"):
        (tmp_path / other).write_text(table, encoding="utf-8")
    (tmp_path / "atlas.v2.nii").write_text(table, encoding="utf-8")  # an image by its name
    (tmp_path / "atlas.v2.d").mkdir()
    assert model.label_table_beside(image) == ""
    first = tmp_path / "atlas.v2.label"
    first.write_text('1 255 0 0 1 1 1 "cortex"\n', encoding="utf-8")
    assert model.label_table_beside(image) == str(first)
    (tmp_path / "atlas.v2.nii.gz").touch()
    assert model.Filled().atlas("", image, "") == ("atlasv2", str(first))
    assert model.Filled().atlas("mine", image, "my.txt") == ("mine", "my.txt")
    (tmp_path / "atlas.v2.csv").write_text("index,name\n1,cortex\n", encoding="utf-8")
    assert model.Filled().atlas("", image, "") == ("atlasv2", "")  # two: none is guessed
    assert model.Filled().atlas("", "", "") == ("", "")
    assert model.label_table_beside(str(tmp_path / "gone" / "a.nii")) == ""


@pytest.mark.parametrize("stem", ["a", "a.v2"])
@pytest.mark.parametrize("ending", [".txt", ".tsv", ".json", ".xyz", ""])
@pytest.mark.parametrize(
    "kind", ["table", "no table", "metadata", "too large", "long field", "not text", "gone"]
)
def test_a_table_is_taken_only_when_it_is_the_one_other_file(tmp_path, stem, ending, kind):
    image, line = str(tmp_path / f"{stem}.nii"), '1 255 0 0 1 1 1 "cortex"\n'
    other = tmp_path / f"{stem}{ending}"
    if kind == "gone":  # a link whose content is not here
        other.symlink_to(tmp_path / "gone.file")
    else:
        other.write_bytes({
            "table": line.encode(),
            "no table": b"notes about the atlas\n",
            "metadata": b'{"License": "CC0"}',
            "too large": line.encode() + b"#" * model._LARGEST_TABLE + b"\n",
            "long field": b"index\tname\n1\t" + b"x" * (csv.field_size_limit() + 1) + b"\n",
            "not text": line.encode("utf-16"),
        }[kind])
    assert model.label_table_beside(image) == (str(other) if kind == "table" else "")

    (tmp_path / f"{stem}.csv").write_text("index,name\n1,cortex\n", encoding="utf-8")
    assert model.label_table_beside(image) == ""


def test_images_of_the_same_stem_are_no_possible_tables(tmp_path):
    small = tmp_path / "a.csv"
    small.write_text("index,name\n1,cortex\n", encoding="utf-8")
    for ending in (".nii", ".nii.gz", ".img", ".HDR"):
        (tmp_path / f"a{ending}").write_bytes(b"\xff" * (model._LARGEST_TABLE + 1))
    assert model.label_table_beside(str(tmp_path / "a.nii")) == str(small)


@pytest.fixture
def three_images(tmp_path):
    """The images a and b, each with its table, and c without one."""
    for stem in "abc":
        (tmp_path / f"{stem}.nii").touch()
    for stem in "ab":
        (tmp_path / f"{stem}.txt").write_text('1 255 0 0 1 1 1 "cortex"\n', encoding="utf-8")
    return tmp_path


def test_another_atlas_image_brings_its_own_name_and_table(three_images):
    folder, filled = three_images, model.Filled()
    name = labels = ""
    for stem, table in (("a", "a.txt"), ("b", "b.txt"), ("c", ""), ("a", "a.txt")):
        name, labels = filled.atlas(name, str(folder / f"{stem}.nii"), labels)
        assert (name, labels) == (stem, str(folder / table) if table else "")
    # A path without a file, and no path: nothing of the old image is left.
    assert filled.atlas(name, str(folder / "a.ni"), labels) == ("", "")
    assert filled.atlas("", str(folder / "b.nii"), "") == ("b", str(folder / "b.txt"))
    assert filled.atlas("b", "", str(folder / "b.txt")) == ("", "")


def test_a_typed_name_and_a_chosen_table_stay_with_another_atlas_image(three_images):
    folder, filled = three_images, model.Filled()
    a, b, c = (str(folder / f"{stem}.nii") for stem in "abc")
    name, table = filled.atlas("", a, "")
    filled.keep("name")
    assert filled.atlas("mine", b, table) == ("mine", str(folder / "b.txt"))
    filled.keep("table")
    assert filled.atlas("mine", c, "my.txt") == ("mine", "my.txt")

    filled = model.Filled()
    name, table = filled.atlas("", a, "")
    filled.keep("name")  # deleted and typed again as it was
    assert filled.atlas(name, b, table) == ("a", str(folder / "b.txt"))
    filled.keep("name")  # deleted and left empty
    assert filled.atlas("", b, str(folder / "b.txt")) == ("b", str(folder / "b.txt"))

    filled = model.Filled()
    name, table = filled.atlas("", a, "")
    filled.keep("table")  # the user chose the very table that stood there
    assert filled.atlas(name, b, table) == ("b", table)


def test_the_name_of_the_template_follows_the_first_image():
    filled = model.Filled()
    assert filled.name("", ["/x/a.nii"]) == "a"
    assert filled.name("a", ["/x/a.nii", "/x/b.nii"]) == "a"
    assert filled.name("a", ["/x/b.nii"]) == "b"
    assert filled.name("b", []) == ""
    assert filled.name("", ["/x/c.nii"]) == "c"
    filled.keep("name")
    assert filled.name("mine", ["/x/b.nii"]) == "mine"
    assert filled.name("mine", []) == "mine"
    filled.keep("name")  # typed again as the form would fill it
    assert filled.name("b", ["/x/b.nii"]) == "b"
    assert filled.name("b", ["/x/c.nii"]) == "b"


def test_the_form_asks_a_name_only_where_a_modality_occurs_twice(inputs, library):
    image = str(inputs["image"])
    info = (model.ImageInfo("T2starw"), model.ImageInfo("T1w"))
    two = entries(inputs, images=(image, image), image_info=info, default_image=1)
    assert two.missing() == [] and not two.name_asked(0)
    assert two.keywords()["suffix"] == "T1w"
    assert two.keywords()["images"] == [
        {"file": image, "contrast": "T1w"}, {"file": image, "contrast": "T2starw"},
    ]
    info = (model.ImageInfo("T2starw", name="a"), model.ImageInfo("T1w"), model.ImageInfo("T2starw"))
    three = entries(inputs, images=(image,) * 3, image_info=info)
    assert three.missing() == ["name of image 3 (T2starw)"]
    one = entries(inputs, suffix="T1w")
    assert one.keywords()["images"] is None and one.keywords()["image"] == [image]
    plain = entries(inputs, images=(image, image))
    assert plain.name_asked(0) and plain.name_asked(1)  # the fields are shown
    assert plain.missing() == [] and plain.keywords()["images"] is None
    (finding,) = [f for f in model.run_check(plain).findings if f.level == "error"]
    assert "a name is missing; give each of the images of the modality T2w a name" in finding.message
    assert model.run_check(two).passed
    model.run_register(two, library)
    (row,) = model.read_library(library)
    assert row.image_choices == ["T1w", "T2starw"]


def test_the_images_are_listed_by_modality_and_one_is_added(inputs, library):
    image = str(inputs["image"])
    images = [{"file": image, "contrast": "T2w", "name": "a"}, {"file": image, "contrast": "T1w"},
              {"file": image, "contrast": "T2w", "name": "b"}]
    model.library.register("ada", "mouse", images=images, root=library)
    (row,) = model.read_library(library)
    assert row.image_choices == ["T2w: a", "T2w: b", "T1w"] and row.image_order == [0, 2, 1]
    assert "  T2w: a (default), b" in model.details_text(row)
    addition = model.Addition(file=image, modality="T1w", version=model.next_version([row], row))
    assert addition.name_asked(row) and addition.first_name_asked(row)
    assert addition.missing(row) == ["name of the new T1w image", "name of the present T1w image"]
    addition = replace(addition, name="new", first_name="old")
    key, text = model.run_add_image(row, addition, library)
    assert key == ("mouse", "ada", "2") and "version 2" in text
    row = model.read_library(library)[1]
    assert row.image_choices == ["T2w: a", "T2w: b", "T1w: old", "T1w: new"]
