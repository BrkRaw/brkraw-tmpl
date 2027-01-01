"""Portable named images, including the viewer's order and grid rules."""

import gzip
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from unittest.mock import Mock

import nibabel as nib
import numpy as np
import pytest
import yaml
from conftest import write_image

import brkraw_tmpl as tmpl
from brkraw_tmpl import cli, window_model


def assert_portable(data: bytes) -> None:
    """Check all text for the input directory and absolute paths."""
    text = data.decode("utf-8")
    assert "privateuser" not in text
    assert not re.search(r"""(?:^|[\s"'])(?:/|[A-Za-z]:[\\/]|~[/\\]|\\\\)""", text)


def test_three_images_move_and_open(tmp_path: Path, inputs: dict, library: Path) -> None:
    folder = tmp_path / "privateuser"
    folder.mkdir()
    images = []
    for value, name in enumerate(("first", "second", "third"), 1):
        path = write_image(folder / f"{name}.nii", np.full((8, 8, 8), value, np.float32))
        images.append({
            "name": name, "file": path.name, "contrast": "T1w" if value == 1 else "T2w",
            "source": f"study {value}", "license": "CC0", "references": [f"doi:10.1/{value}"],
        })
    spec = folder / "inputs.yaml"
    spec.write_text(yaml.safe_dump({
        "name": "Brain", "species": "mouse", "images": images, "default_image": "second",
        "mask": str(inputs["mask"]), "authors": ["Team"], "references": ["study"], "license": "CC0",
        "atlases": [{"name": name, "image": str(image), "labels": str(labels)}
                    for name, image, labels in inputs["atlases"]],
    }))
    options = ["--from", str(spec), "--library", str(library)]
    assert cli.main(["check"] + options) == 0 and not library.exists()
    assert cli.main(["add"] + options) == 0
    template = tmpl.load("Brain", root=library)
    assert template.image_names == ["second", "first", "third"]
    assert template.image.get_fdata()[0, 0, 0] == 2
    assert template.path == library / "mouse" / "Brain" / "1" / "tpl-Brain"
    assert "originals" not in template.metadata
    assert (template.path / "template_description.json").is_file()
    for item, path in zip(template.metadata["underlays"], template.image_paths):
        source = next(image for image in images if image["name"] == item["name"])
        assert path.parent == template.path
        desc = "" if source["contrast"] == "T1w" else f"desc-{item['name']}_"
        assert path.name == f"tpl-Brain_{desc}{source['contrast']}.nii.gz"
        sidecar = json.loads(path.with_name(path.name[:-7] + ".json").read_text())
        assert sidecar["Source"] == source["source"]
        assert sidecar["License"] == source["license"]
        assert sidecar["ReferencesAndLinks"] == source["references"]
        digest = hashlib.sha256((folder / source["file"]).read_bytes()).hexdigest()
        assert item["sha256"] == sidecar["SourceSHA256"] == digest
    for path in library.rglob("*"):
        if path.is_file() and path.suffix != ".gz":
            assert_portable(path.read_bytes())
    archive = tmpl.export_template("Brain", tmp_path, root=library)
    with zipfile.ZipFile(archive) as zipped:
        expected = {f"tpl-Brain/{name}" for name in template.paths}
        assert set(zipped.namelist()) == expected | {"package.json"}
        for name in zipped.namelist():
            assert_portable(name.encode())
            if not name.endswith(".gz"):
                assert_portable(zipped.read(name))
    for original in (library, folder, inputs["folder"]):
        shutil.rmtree(original)
    other = tmp_path / "other"
    tmpl.import_template(archive, root=other)
    moved = other.rename(tmp_path / "moved")
    assert tmpl.verify("Brain", root=moved) == []
    row, = window_model.read_library(moved)
    assert row.image_choices == ["T2w: second", "T2w: third", "T1w: first"]
    assert row.image_order == [0, 2, 1]
    for index, value in enumerate((2, 1, 3)):
        opened = window_model.load_open(row, index, root=moved)
        assert np.all(opened.image == value)
        assert opened.mask is not None and "regions" in opened.atlases


@pytest.mark.parametrize("selected", [0, 1])
def test_open_only_reads_selected_underlay(
    inputs: dict, library: Path, selected: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    images = [{"name": name, "file": inputs["image"]} for name in ("T1w", "T2w")]
    template = tmpl.register("Demo", "mouse", images=images, default_image="T2w",
                             mask=inputs["mask"], atlases=inputs["atlases"], root=library)
    row, = window_model.read_library(library)
    other = template.image_paths[1 - selected]
    with other.open("ab") as handle:
        handle.write(b"changed")

    checksum = Mock(wraps=window_model.library._sha256)
    load = Mock(wraps=nib.load)
    with monkeypatch.context() as patch:
        patch.setattr(window_model.library, "_sha256", checksum)
        patch.setattr(nib, "load", load)
        opened = window_model.load_open(row, selected, root=library)
    atlas = template.atlases["regions"]
    checked = [call.args[0] for call in checksum.call_args_list]
    assert checked == [template.image_paths[selected], template.mask_path, atlas.image_path, atlas.labels_path]
    load.assert_called_once_with(str(template.image_paths[selected]))
    np.testing.assert_array_equal(opened.mask, template.mask.dataobj)
    np.testing.assert_array_equal(opened.atlases["regions"][0], template.atlases["regions"].image.dataobj)
    assert other.name in window_model.run_verify(row, library)
    with pytest.raises(tmpl.TemplateError, match="has changed"):
        window_model.load_open(row, 1 - selected, root=library)


def test_open_refuses_a_readable_changed_label(inputs: dict, library: Path) -> None:
    template = tmpl.register("Demo", "mouse", inputs["image"], atlases=inputs["atlases"], root=library)
    row, = window_model.read_library(library)
    table = template.atlases["regions"].labels_path
    table.write_bytes(table.read_bytes().replace(b"cortex", b"striatum"))
    assert tmpl.read_labels(table)[0].name == "striatum"
    with pytest.raises(tmpl.TemplateError, match=re.escape(table.name) + " has changed"):
        window_model.load_open(row, root=library)


def test_choosing_another_template_resets_the_image() -> None:
    """Two rows can have identical choices even after an import or refresh."""
    pytest.importorskip("tkinter")
    from brkraw_tmpl.window import TemplatePanel

    metadata = {"underlays": [{"name": "T2w"}, {"name": "T1w"}]}
    panel = Mock()
    panel.shown = [window_model.Row("mouse", name, "1", metadata=metadata) for name in ("A", "B")]
    panel._choice_key = None
    panel.tree.selection.side_effect = [("0",), ("0",), ("1",)]
    TemplatePanel.choose(panel, panel.shown[0].key)
    TemplatePanel._selection_changed(panel)
    panel.resolution.configure.assert_called_once_with(values=["T2w", "T1w"])
    panel.resolution.current.assert_called_once_with(0)
    panel.resolution.current(1)
    panel.resolution.current.reset_mock()
    TemplatePanel._selection_changed(panel)
    panel.resolution.current.assert_not_called()
    TemplatePanel.choose(panel, panel.shown[1].key)
    TemplatePanel._selection_changed(panel)
    panel.resolution.current.assert_called_once_with(0)


@pytest.mark.parametrize("voxel", [1.0, 2.0])
def test_named_images_require_one_grid(inputs: dict, library: Path, voxel: float) -> None:
    other = write_image(inputs["folder"] / "other.nii", np.ones((4, 4, 4), np.float32), voxel=voxel)
    images = [{"name": "one", "file": inputs["image"]}, {"name": "two", "file": other}]
    with pytest.raises(tmpl.CheckError, match="two is not on the grid of one"):
        tmpl.register("Demo", "rat", images=images, root=library)
    assert not library.exists()


@pytest.mark.parametrize("source", [
    "/home/privateuser/file", r"C:\Users\privateuser\file", "study:/home/privateuser/file",
    "see [/home/privateuser/file]", r"copy:C:\Users\privateuser\file", "/data/raw by A.Smith, 2020",
    "~/x", r"C:\x", r"\\srv\x", "file:///x", "/home/x/y",
    "https://a.org/b|/home/user/raw.nii", "https://a.org/b;/home/user/raw.nii",
    'https://a.org/b"/home/user/raw.nii', "https://a.org/b,/home/user/raw.nii",
    "https://a.org/b \u201c/home/user/raw.nii\u201d", "https://a.org/b\u2018/home/raw.nii\u2019",
    "https://a.org/b\u00ab/home/raw.nii\u00bb", "scan!/home/user/raw.nii",
    "https://a.org/b\u276e/home/user/raw.nii", "doi:10.1234/b\u276e/home/user/raw.nii",
])
def test_absolute_source_refused_before_writing(inputs: dict, library: Path, source: str) -> None:
    with pytest.raises(tmpl.TemplateError, match=r"absolute local path.*source.*template\.yaml"):
        tmpl.register("Demo", "mouse", inputs["image"], source=source, root=library)
    assert not library.exists()


@pytest.mark.parametrize("source", [
    "private/scans/rat01.nii.gz", "doi:10.1234/study", "https://a.org/b/c",
    "https://a.org/b+/c?x=/y", "doi:10.1234/study!/part",
    "../privateuser/file", "./data/scans", r"private\scans\rat01.nii.gz",
    "private/Study (2020)/rat01.nii.gz", "private/Study [2020]/rat01.nii.gz",
    "  by Smith, https://doi.org/10.1234/example  ",
])
def test_source_keeps_names_and_links(inputs: dict, library: Path, tmp_path: Path, source: str) -> None:
    image = nib.load(str(inputs["image"]))
    image.header["descrip"] = b"/home/Smith/scan.nii"
    marked = tmp_path / "marked.nii"
    nib.save(image, str(marked))
    tmpl.register("Demo", "mouse", marked, source=source, authors="Smith", license="CC0",
                  references="doi:10.1234/example", root=library)
    archive = tmpl.export_template("Demo", tmp_path, root=library)
    template = tmpl.import_template(archive, root=tmp_path / "other")
    assert template.metadata["source"] == source
    assert json.loads((template.path / "tpl-Demo_T2w.json").read_text())["Source"] == source
    assert template.metadata["authors"] == ["Smith"]
    assert not template.image.header["descrip"].tobytes().strip(b"\x00")


def test_window_keeps_free_text() -> None:
    source = "  private/scans/rat01.nii.gz by A.Smith, 2020  "
    form = window_model.Entries(source=source, license=" CC0 ")
    assert form.keywords()["source"] == source
    assert form.keywords()["license"] == " CC0 "


def test_source_name_stays_out_of_compressed_images(inputs: dict, library: Path, tmp_path: Path) -> None:
    source = tmp_path / "privateuser.nii.gz"
    content = gzip.decompress(inputs["image"].read_bytes())
    with gzip.open(source, "wb") as out:
        out.write(content)
    original = source.read_bytes()
    assert b"privateuser" in original
    template = tmpl.register("Demo", "mouse", images=[{"name": "T1w", "file": source}],
                             root=library, license="CC0", authors="Team", references="Study")
    assert template.metadata["underlays"][0]["sha256"] == hashlib.sha256(original).hexdigest()
    assert source.read_bytes() == original
    with zipfile.ZipFile(tmpl.export_template("Demo", tmp_path, root=library)) as archive:
        stored = archive.read("tpl-Demo/" + template.image_path.name)
        assert b"privateuser" not in stored
        assert gzip.decompress(stored) == content


@pytest.mark.parametrize("text", [
    'from "/home/privateuser/Study One/raw.nii"',
    "from '/Users/privateuser/Study One/raw.nii'",
    "scan`/mnt/privateuser/Study One/raw.nii`",
    "scan[/data/privateuser/raw.nii]",
    "scan{/data/privateuser/raw.nii}",
    r"copy(C:\Users\privateuser\Study One\raw.nii)",
    r"copy=\\server\privateuser\Study One\raw.nii",
    "see <D:/Users/privateuser/raw.nii>",
    "see ~privateuser/Study One/raw.nii",
    "see ~/privateuser/raw.nii",
    "see file:///home/privateuser/Study%20One/raw.nii",
])
def test_private_text_in_metadata_and_images(
    text: str, inputs: dict, library: Path, tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    """Reject unsafe text, then inspect every byte of a successful registration and export."""
    fields = ("descrip", "aux_file", "db_name", "intent_name", "data_type")

    def marked(path: Path, filename: str) -> Path:
        original = nib.load(str(path))
        data = np.asarray(original.dataobj)
        if filename == "mask.nii":
            data = data.astype(np.float32)  # exercise the integer rewrite too
        image = nib.Nifti1Image(data, original.affine)
        image.set_qform(original.affine, code=1)
        if filename == "underlay.nii.gz":
            image.header.set_slope_inter(2.0, -7.0)
        for field in fields:
            image.header[field] = text.encode()
        image.header.extensions.append(nib.nifti1.Nifti1Extension(6, text.encode()))
        target = tmp_path / filename
        nib.save(image, str(target))
        return target

    underlay = marked(inputs["image"], "underlay.nii.gz")
    mask = marked(inputs["mask"], "mask.nii")
    name, path, table = inputs["atlases"][0]
    atlas = marked(path, "atlas.nii.gz")
    original = underlay.read_bytes()
    assert text.encode() in gzip.decompress(original)
    item = {"name": "T1w", "file": underlay.name}
    spec = {"name": "Demo", "species": "mouse", "images": [item], "license": "CC0",
            "authors": ["Team"], "references": ["https://doi.org/10.1234/example"]}
    config = tmp_path / "input.yaml"
    command = ["add", "--from", str(config), "--library", str(library)]
    for key in ("source", "license", "strain", "age", "sex", "weight", "authors", "references",
                "image.source", "image.license", "image.references"):
        value = [text] if key.endswith(("authors", "references")) else text
        bad = dict(spec)
        if key.startswith("image."):
            bad["images"] = [dict(item, **{key.split(".")[1]: value})]
        else:
            bad[key] = value
        config.write_text(yaml.safe_dump(bad))
        assert cli.main(command) == 1, key
        error = capsys.readouterr().err
        assert "absolute local path" in error and key.split(".")[-1] in error and config.name in error
        if key.startswith("image."):
            assert "images[T1w]" in error
        assert not library.exists()

    spec.update(mask=mask.name, atlases=[{"name": name, "image": atlas.name, "labels": str(table)}])
    config.write_text(yaml.safe_dump(spec))
    clean_table = table.read_bytes()
    table.write_text(json.dumps({"1": text, "2": "thalamus"}))
    assert cli.main(command) == 1
    error = capsys.readouterr().err
    assert "absolute local path" in error and table.name in error and "labels[1].name" in error
    assert not library.exists()
    table.write_bytes(clean_table)
    assert cli.main(command) == 0
    template = tmpl.load("Demo", root=library)
    assert underlay.read_bytes() == original
    assert template.metadata["underlays"][0]["sha256"] == hashlib.sha256(original).hexdigest()
    for source, stored in ((underlay, template.image), (mask, template.mask),
                           (atlas, template.atlases[name].image)):
        before = nib.load(str(source))
        np.testing.assert_array_equal(stored.get_fdata(), before.get_fdata())
        np.testing.assert_array_equal(stored.affine, before.affine)
        assert not stored.header.extensions
        for field in fields:
            assert not stored.header[field].tobytes().strip(b"\x00")

    def check(name: str, data: bytes) -> None:
        for chunk in (name.encode(), data, gzip.decompress(data) if name.endswith(".gz") else b""):
            assert b"privateuser" not in chunk and text.encode() not in chunk
            assert str(tmp_path).encode() not in chunk

    for path in library.rglob("*"):
        if path.is_file():
            check(path.relative_to(library).as_posix(), path.read_bytes())
    archive = tmpl.export_template("Demo", tmp_path, root=library)
    check(archive.name, archive.read_bytes())
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.namelist():
            check(member, zipped.read(member))


def test_a_name_only_where_a_modality_occurs_twice(inputs: dict, library: Path, tmp_path: Path) -> None:
    images = [{"file": inputs["image"], "contrast": "T1w"},
              {"name": "a", "file": inputs["image"], "contrast": "T2starw"},
              {"name": "b", "file": inputs["image"], "contrast": "T2starw"}]
    template = tmpl.register("Demo", "mouse", images=images, root=library)
    assert [path.name for path in template.image_paths] == [
        "tpl-Demo_T1w.nii.gz", "tpl-Demo_desc-a_T2starw.nii.gz", "tpl-Demo_desc-b_T2starw.nii.gz",
    ]
    assert template.image_names == ["T1w", "a", "b"]
    archive = tmpl.export_template("Demo", tmp_path, root=library)
    assert tmpl.import_template(archive, root=tmp_path / "other").image_names == ["T1w", "a", "b"]
    del images[2]["name"]
    with pytest.raises(tmpl.TemplateError, match="modality T2starw; give each of them a name"):
        tmpl.register("Other", "mouse", images=images, root=library)


@pytest.mark.parametrize("way", ["command", "yaml"])
def test_a_missing_name_is_refused_by_its_modality(
    inputs: dict, library: Path, tmp_path: Path, capsys: pytest.CaptureFixture, way: str,
) -> None:
    image = str(inputs["image"])
    base = ["add", "--library", str(library), "--name", "Demo", "--species", "mouse"]
    if way == "command":
        missing = base + ["--suffix", "T2starw", "--image", f"a={image}", "--image", image]
        single = base + ["--image", f"T1w={image}", "--image", f"SORDINO={image}"]
    else:
        spec = tmp_path / "inputs.yaml"
        spec.write_text(yaml.safe_dump({"images": [
            {"name": "a", "file": image, "contrast": "T2starw"},
            {"file": image, "contrast": "T2starw"},
        ]}))
        missing = base + ["--from", str(spec)]
        good = tmp_path / "good.yaml"
        good.write_text(yaml.safe_dump({"images": [
            {"file": image, "contrast": "T1w"}, {"file": image, "contrast": "SORDINO"},
        ]}))
        single = base + ["--from", str(good)]
    assert cli.main(missing) == 1
    assert "modality T2starw" in capsys.readouterr().err and not library.exists()
    assert cli.main(single) == 0
    assert [path.name for path in tmpl.load("Demo", root=library).image_paths] == [
        "tpl-Demo_T1w.nii.gz", "tpl-Demo_SORDINO.nii.gz",
    ]


def test_two_files_of_one_modality_on_one_grid_need_names(inputs: dict, library: Path) -> None:
    message = "a name is missing; give each of the images of the modality T2w a name"
    with pytest.raises(tmpl.CheckError, match=message):
        tmpl.register("Demo", "mouse", [inputs["image"], inputs["image"]], root=library)
    assert not library.exists()


def _hashes(folder: Path) -> dict:
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in folder.iterdir()}


def test_add_an_image_as_a_new_version(inputs: dict, library: Path, tmp_path: Path) -> None:
    old = tmpl.register("Demo", "mouse", inputs["image"], mask=inputs["mask"],
                        atlases=inputs["atlases"], license="CC0", source="study", root=library)
    before = _hashes(old.path)
    where = ["--library", str(library)]
    file = str(inputs["image"])
    assert cli.main(["add-image", "Demo", file, "--suffix", "T1w", "--version", "2"] + where) == 0
    second = tmpl.load("Demo", root=library)
    assert [path.name for path in second.image_paths] == ["tpl-Demo_T2w.nii.gz", "tpl-Demo_T1w.nii.gz"]
    assert second.image_names == ["T2w", "T1w"]
    assert second.metadata["underlays"][1]["source"] == "study"
    assert tmpl.verify("Demo", root=library) == []
    assert _hashes(old.path) == before

    for options in ({}, {"name": "b"}):
        with pytest.raises(tmpl.TemplateError, match="T2w"):
            tmpl.new_version("Demo", "3", root=library,
                             add_image={"file": file, "contrast": "T2w", **options})
    third = tmpl.new_version(
        "Demo", "3", add_image={"file": file, "contrast": "T2w", "name": "b", "license": "MIT"},
        first_name="a", root=library,
    )
    assert [path.name for path in third.image_paths] == [
        "tpl-Demo_desc-a_T2w.nii.gz", "tpl-Demo_T1w.nii.gz", "tpl-Demo_desc-b_T2w.nii.gz",
    ]
    assert third.image_names == ["a", "T1w", "b"] and third.metadata["default_image"] == "a"
    assert third.metadata["underlays"][2]["license"] == "MIT"
    assert tmpl.verify("Demo", root=library) == []
    assert _hashes(old.path) == before
    archive = tmpl.export_template("Demo", tmp_path, root=library)
    assert tmpl.import_template(archive, root=tmp_path / "other").image_names == ["a", "T1w", "b"]


def _everything(library: Path) -> dict:
    return {path.relative_to(library).as_posix(): path.read_bytes() if path.is_file() else None
            for path in library.rglob("*")}


def test_an_image_on_another_grid_is_not_added(inputs: dict, library: Path) -> None:
    tmpl.register("Demo", "mouse", inputs["image"], root=library)
    before = _everything(library)
    other = write_image(inputs["folder"] / "other.nii", np.ones((4, 4, 4), np.float32), voxel=2.0)
    with pytest.raises(tmpl.CheckError, match="not on the grid of T2w"):
        tmpl.new_version("Demo", "2", add_image={"file": other, "contrast": "T1w"}, root=library)
    assert _everything(library) == before


def test_a_stop_while_adding_leaves_the_library(
    inputs: dict, library: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    tmpl.register("Demo", "mouse", inputs["image"], root=library)
    before = _everything(library)

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(window_model.library, "_seal", stop)
    with pytest.raises(KeyboardInterrupt):
        tmpl.new_version("Demo", "2", add_image={"file": inputs["image"], "contrast": "T1w"},
                         root=library)
    assert _everything(library) == before
