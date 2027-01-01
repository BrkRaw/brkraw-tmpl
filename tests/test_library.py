import hashlib
import json
import os
import re
import shutil

import nibabel as nib
import numpy as np
import pytest
import yaml
from conftest import make_bids_dataset, write_image

import brkraw_tmpl as tmpl
from brkraw_tmpl import cli
from brkraw_tmpl import library as implementation

L1_NAMES = re.compile(
    r"(CHANGES|template_description\.json|tpl-T1(_res-\d+)?_T2w\.(nii\.gz|json)"
    r"|tpl-T1(_res-\d+)?_desc-brain_mask\.(nii\.gz|json)"
    r"|tpl-T1_atlas-regions(_res-\d+)?_dseg\.(nii\.gz|tsv|json)"
    r"|atlas-regions_description\.json|template\.yaml)"
)

def add(inputs, library, **more):
    args = {"name": "T1", "species": "mouse", "image": inputs["image"], "mask": inputs["mask"],
            "atlases": inputs["atlases"], "root": library}
    args.update(more)
    return tmpl.register(**args)


def entries(library):
    return [p for p in library.rglob("*") if p.is_file()]


def test_register_and_load(inputs, library):
    before = {p.name: p.read_bytes() for p in inputs["folder"].iterdir()}
    add(inputs, library, authors="A. Person", license="CC0", references=["doi:none"], strain="B6")
    assert {p.name: p.read_bytes() for p in inputs["folder"].iterdir()} == before
    template = tmpl.load("T1", root=library)
    assert template.path == library / "mouse" / "T1" / "1" / "tpl-T1"
    assert all(L1_NAMES.fullmatch(p.name) for p in entries(template.path))
    assert template.image_path.parent == template.mask_path.parent == template.path
    for image in template.path.glob("*.nii.gz"):
        assert image.with_name(image.name[:-7] + ".json").is_file()
    source = nib.load(str(inputs["image"]))
    np.testing.assert_array_equal(template.image.get_fdata(), source.get_fdata())
    np.testing.assert_array_equal(template.image.affine, source.affine)
    assert template.mask is not None
    assert [label.name for label in template.atlases["regions"].labels] == ["cortex", "thalamus"]
    assert template.metadata["strain"] == "B6"
    description = json.loads((template.path / "template_description.json").read_text())
    assert description["Authors"] == ["A. Person"] and description["License"] == "CC0"
    assert tmpl.verify("T1", root=library) == []
    assert [t.name for t in tmpl.list_templates("mouse", root=library)] == ["T1"]
    assert tmpl.list_templates("rat", root=library) == []


def test_default_root_follows_brkraw_config(inputs, tmp_path, monkeypatch):
    monkeypatch.setenv("BRKRAW_CONFIG_HOME", str(tmp_path / "config"))
    add(inputs, None)
    assert (tmp_path / "config" / "templates" / "mouse" / "T1" / "1" / "tpl-T1" / "template.yaml").is_file()


def test_float_labels_are_stored_whole(inputs, library):
    data = nib.load(str(inputs["atlases"][0][1])).get_fdata().astype(np.float32)
    path = write_image(inputs["folder"] / "float.nii.gz", data)
    add(inputs, library, atlases=[("regions", path, inputs["atlases"][0][2])])
    stored = tmpl.load("T1", root=library).atlases["regions"].image
    assert stored.get_data_dtype().kind == "i"
    np.testing.assert_array_equal(stored.get_fdata(), data)
    np.testing.assert_array_equal(stored.affine, nib.load(str(path)).affine)


def test_two_resolutions(inputs, library):
    small = np.ones((4, 4, 4), np.float32)
    second = write_image(inputs["folder"] / "coarse.nii.gz", small, voxel=2.0)
    template = add(inputs, library, image=[inputs["image"], second])
    names = {p.name for p in template.path.iterdir()}
    assert {"tpl-T1_res-1_T2w.nii.gz", "tpl-T1_res-2_T2w.nii.gz",
            "tpl-T1_atlas-regions_res-1_dseg.nii.gz"} <= names
    assert all(L1_NAMES.fullmatch(name) for name in names)
    sidecar = json.loads((template.path / "tpl-T1_res-1_T2w.json").read_text())
    assert set(sidecar["Resolution"]) == {"1", "2"}


def test_versions(inputs, library):
    add(inputs, library)
    with pytest.raises(tmpl.TemplateError, match="already registered"):
        add(inputs, library)
    with pytest.raises(tmpl.TemplateError, match="already has version"):
        add(inputs, library, version=1)
    add(inputs, library, version="10")
    add(inputs, library, version="2")
    assert tmpl.load("T1", root=library).version == "10"
    assert tmpl.load("T1", version="1", root=library).image_path.is_file()


@pytest.mark.parametrize("change", [
    {"name": "a b"}, {"name": "a_b"}, {"name": "CON"}, {"species": "../x"}, {"species": "nul"},
    {"version": "1."}, {"version": 1.1}, {"suffix": "T3-w"},
])
def test_refused_names(inputs, library, change):
    with pytest.raises(tmpl.TemplateError):
        add(inputs, library, **change)
    assert not library.exists()


def test_name_differing_only_in_case(inputs, library):
    add(inputs, library)
    with pytest.raises(tmpl.TemplateError, match="only in case"):
        add(inputs, library, name="t1")


def test_check_error_writes_nothing(inputs, library):
    empty = write_image(inputs["folder"] / "empty.nii.gz", np.zeros((8, 8, 8), np.uint8))
    with pytest.raises(tmpl.CheckError):
        add(inputs, library, mask=empty)
    assert not library.exists()


@pytest.mark.parametrize("version", [None, "2"])
def test_crash_halfway_leaves_no_entry(inputs, library, monkeypatch, version):
    if version:
        add(inputs, library)
    before = entries(library) if version else []

    def crash(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(implementation, "_write_labels_image", crash)
    with pytest.raises(KeyboardInterrupt):
        add(inputs, library, version=version)
    assert entries(library) == before
    assert not list(library.rglob(".tmp-*"))


def test_remove_moves_to_trash(inputs, library):
    add(inputs, library)
    add(inputs, library, version="2")
    one = tmpl.remove("T1", version="2", root=library)
    assert (one / "tpl-T1" / "template.yaml").is_file()
    assert tmpl.load("T1", root=library).version == "1"
    whole = tmpl.remove("T1", root=library)
    assert (whole / "1" / "tpl-T1" / "template.yaml").is_file()
    assert whole.parent == library / ".trash" / "mouse"
    assert tmpl.list_templates(root=library) == []


def test_verify_finds_changes(inputs, library):
    template = add(inputs, library)
    template.atlases["regions"].labels_path.write_text("changed", encoding="utf-8")
    template.mask_path.unlink()
    text = " ".join(f.message for f in tmpl.verify("T1", root=library))
    assert "changed" in text and "missing" in text


def test_split_hemispheres(inputs, library):
    atlas = add(inputs, library).atlases["regions"]
    before = atlas.image_path.read_bytes()
    data, labels = tmpl.split_hemispheres(atlas)
    assert {int(v) for v in np.unique(data)} == {0, 1, 12}
    assert data[1, 3, 3] == 1 and data[6, 3, 3] == 12
    assert [(label.number, label.hemisphere) for label in labels] == [(1, "L"), (2, "L"), (11, "R"), (12, "R")]
    assert atlas.image_path.read_bytes() == before
    with pytest.warns(UserWarning, match="not balanced"):
        tmpl.split_hemispheres(atlas, plane=2.0)


@pytest.mark.parametrize("contrast", [
    "T2 w", "T2_w", "T2-w", "T2/w", "T2\\w", "T2.w", "", " ", "T2w\n", "T\u00b2w", None, True, 1.5,
])
def test_a_contrast_that_is_no_name_is_refused_in_one_line(inputs, library, contrast):
    with pytest.raises(tmpl.TemplateError, match="letters and digits only") as caught:
        add(inputs, library, suffix=contrast)
    assert str(caught.value).startswith("contrast") and "\n" not in str(caught.value)
    assert not library.exists()


@pytest.mark.parametrize("given, contrast", [
    ("T2w", "T2w"), ("bold", "bold"), ("SORDINO", "SORDINO"), ("t2", "t2"), (7, "7"),
])
def test_the_contrast_is_the_last_part_of_the_file_names(inputs, library, given, contrast):
    template = add(inputs, library, suffix=given)
    assert template.metadata["suffix"] == contrast
    assert template.image_path.name == f"tpl-T1_{contrast}.nii.gz"
    assert (template.path / f"tpl-T1_{contrast}.json").is_file()
    again = tmpl.load("T1", root=library)
    assert again.metadata["suffix"] == contrast and again.image.shape == (8, 8, 8)
    assert tmpl.verify("T1", root=library) == []


def test_the_template_folder_holds_every_file_directly(inputs, library):
    template = add(inputs, library, license="CC0", authors="A. Person")
    assert [path.name for path in template.path.parent.iterdir()] == ["tpl-T1"]
    assert all(path.is_file() and L1_NAMES.fullmatch(path.name) for path in template.path.iterdir())
    record = yaml.safe_load((template.path / "template.yaml").read_text())
    assert record["format_version"] == 3
    assert (record["name"], record["species"], record["version"]) == ("T1", "mouse", "1")
    assert record["sha256"] == {path.name: sha(path) for path in template.path.iterdir()
                                if path.name != "template.yaml"}
    described = read_json(template.path / "template_description.json")
    assert described["Name"] == "T1" and described["Species"] == "mouse"
    assert described["Resolution"] == "1 x 1 x 1 mm"
    assert (template.path / "CHANGES").read_text().startswith("1 ")


URIS = {"raw": "https://example.org/raw"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_resolution_label_and_bids_fields(inputs, library):
    template = add(
        inputs, library, resolution="100um", spatial_reference="orig", skull_stripped=False,
        sources=["bids:raw:sub-01/anat/sub-01_T2w.nii.gz", "bids::sourcedata/a.nii"], dataset_links=URIS,
    )
    anat = template.path
    stems = ("tpl-T1_res-100um_T2w", "tpl-T1_res-100um_desc-brain_mask",
             "tpl-T1_atlas-regions_res-100um_dseg")
    expected = {stem + ending for stem in stems for ending in (".nii.gz", ".json")}
    others = {"CHANGES", "template.yaml", "template_description.json", "atlas-regions_description.json"}
    assert {path.name for path in anat.iterdir()} == expected | {stems[2] + ".tsv"} | others
    for number, stem in enumerate(stems):
        data = read_json(anat / (stem + ".json"))
        assert data["Resolution"] == "1 x 1 x 1 mm"
        assert data["SpatialReference"] == "orig" and len(data["Sources"]) == 2
        assert data.get("SkullStripped") is (False if number == 0 else None)
    assert read_json(template.path / "template_description.json")["DatasetLinks"] == URIS
    assert not any("BIDS requires" in finding.message for finding in template.findings)
    assert tmpl.verify("T1", root=library) == []


def test_bids_fields_of_one_image(inputs, library):
    images = [
        {"name": "a", "file": inputs["image"], "spatial_reference": "https://example.org/space",
         "skull_stripped": True, "sources": ["bids::sourcedata/a.nii"]},
        {"name": "b", "file": inputs["image"]},
    ]
    template = add(inputs, library, image=None, images=images, spatial_reference="orig")
    first, second = (read_json(path.with_name(path.name[:-7] + ".json")) for path in template.image_paths)
    assert first["SpatialReference"] == "https://example.org/space" and first["SkullStripped"] is True
    assert first["Sources"] == ["bids::sourcedata/a.nii"]
    assert second["SpatialReference"] == "orig"
    assert "SkullStripped" not in second and "Sources" not in second and "Resolution" not in second
    warned = [f.message for f in template.findings if "BIDS requires" in f.message]
    assert len(warned) == 1 and warned[0].startswith("skull_stripped")


def test_missing_bids_fields_warn_once_each(inputs, library):
    template = add(inputs, library)
    warned = [f for f in template.findings if "BIDS requires" in f.message]
    assert [f.level for f in warned] == ["warning", "warning"]
    assert [f.message.split()[0] for f in warned] == ["spatial_reference", "skull_stripped"]
    for path in template.path.glob("tpl-*.json"):
        assert not {"SpatialReference", "SkullStripped", "Sources", "Resolution"} & set(read_json(path))
    assert "DatasetLinks" not in read_json(template.path / "template_description.json")


@pytest.mark.parametrize("change, message", [
    ({"resolution": "100 um"}, "letters and digits"),
    ({"resolution": "0.1mm"}, "letters and digits"),
    ({"spatial_reference": "the space of the first scan"}, "not a sentence"),
    ({"spatial_reference": "/data/space.nii"}, "local path"),
    ({"spatial_reference": "file:///data/space.nii"}, "absolute local path"),
    ({"skull_stripped": "yes"}, "true or false"),
    ({"sources": "bids::a.nii"}, "list of BIDS URIs"),
    ({"sources": ["https://example.org/a.nii"]}, "no BIDS URI"),
    ({"sources": ["bids::/data/a.nii"]}, "no BIDS URI"),
    ({"sources": ["bids:other:a.nii"], "dataset_links": URIS}, "not in dataset_links"),
    ({"dataset_links": {"raw": "a b"}}, "dataset_links must map"),
])
def test_bids_fields_refused_before_writing(inputs, library, change, message):
    with pytest.raises(tmpl.TemplateError, match=message):
        add(inputs, library, **change)
    assert not library.exists()


def test_resolution_label_needs_one_grid(inputs, library):
    coarse = np.ones((4, 4, 4), np.float32)
    second = write_image(inputs["folder"] / "coarse.nii.gz", coarse, voxel=2.0)
    with pytest.raises(tmpl.TemplateError, match="one grid"):
        add(inputs, library, image=[inputs["image"], second], resolution="100um")
    assert not library.exists()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(folder):
    return {p.relative_to(folder).as_posix(): sha(p) if p.is_file() else None
            for p in folder.rglob("*")}


def study_copy(inputs, library, tmp_path, **more):
    """A registered template and a copy of its folder under another name."""
    made = add(inputs, library, **more)
    folder = tmp_path / "study" / "sourcedata" / "anyname"
    shutil.copytree(made.path, folder)
    return made, folder


def test_load_folder_reads_a_read_only_folder_of_any_name(inputs, library, tmp_path, capsys):
    made, folder = study_copy(inputs, library, tmp_path, license="CC0", resolution="100um")
    shutil.rmtree(library)
    before = tree(folder)
    paths = [folder, *folder.iterdir()]
    for path in paths:
        path.chmod(0o555 if path.is_dir() else 0o444)
    try:
        template = tmpl.load_folder(folder)
        assert (template.name, template.species, template.version) == ("T1", "mouse", "1")
        assert template.metadata == made.metadata and template.path == folder
        assert template.image.shape == (8, 8, 8) and template.mask is not None
        assert [label.name for label in template.atlases["regions"].labels] == ["cortex", "thalamus"]
        assert cli.main(["show", "--folder", str(folder), "--verify"]) == 0
        assert "checksums match" in capsys.readouterr().out
    finally:
        for path in paths:
            path.chmod(0o755)
    assert tree(folder) == before and not library.exists()


def linked(folder, store):
    """Put the content elsewhere and a link in place of each file, as git-annex does."""
    store.mkdir()
    for path in list(folder.iterdir()):
        path.rename(store / ("key-" + path.name))
        path.symlink_to(os.path.relpath(store / ("key-" + path.name), folder))


def test_load_folder_follows_links(inputs, library, tmp_path, capsys):
    made, folder = study_copy(inputs, library, tmp_path)
    linked(folder, tmp_path / "store")
    template = tmpl.load_folder(folder)
    assert template.metadata == made.metadata
    np.testing.assert_array_equal(template.image.get_fdata(), made.image.get_fdata())
    assert template.atlases["regions"].labels == made.atlases["regions"].labels
    assert cli.main(["show", "--folder", str(folder), "--verify"]) == 0


@pytest.mark.parametrize("name", ["tpl-T1_T2w.nii.gz", "tpl-T1_atlas-regions_dseg.tsv", "template.yaml"])
@pytest.mark.parametrize("how, words", [
    ("missing", "is missing"), ("link", "content is not there"), ("pointer", "content is not there"),
])
def test_load_folder_names_an_absent_file(inputs, library, tmp_path, capsys, name, how, words):
    _, folder = study_copy(inputs, library, tmp_path)
    (folder / name).unlink()
    if how == "link":
        (folder / name).symlink_to("../.git/annex/objects/gone")
    elif how == "pointer":
        (folder / name).write_text("/annex/objects/SHA256E-s1--0.nii.gz\n")
    with pytest.raises(tmpl.TemplateError, match=f"{re.escape(name)}.*{words}"):
        tmpl.load_folder(folder)
    assert cli.main(["show", "--folder", str(folder)]) == 1
    error = capsys.readouterr().err
    assert name in error and words in error and "Traceback" not in error


def test_show_folder_compares_checksums_only_when_asked(inputs, library, tmp_path, capsys):
    _, folder = study_copy(inputs, library, tmp_path)
    (folder / "CHANGES").write_text("other")
    assert cli.main(["show", "--folder", str(folder)]) == 0
    assert cli.main(["show", "--folder", str(folder), "--verify"]) == 1
    assert "CHANGES has changed" in capsys.readouterr().out
    assert cli.main(["show", "T1", "--folder", str(folder)]) == 1
    assert cli.main(["show"]) == 1


@pytest.mark.parametrize("change, words", [
    ({"format_version": 9}, "format_version"), ({"version": 1}, "version must be text"),
    ({"sha256": {"../x": "0"}}, "only files of this folder"), ({"images": ["../x"]}, "listed in sha256"),
])
def test_load_folder_refuses_a_bad_record(inputs, library, tmp_path, change, words):
    _, folder = study_copy(inputs, library, tmp_path)
    record = yaml.safe_load((folder / "template.yaml").read_text())
    record.update(change)
    (folder / "template.yaml").write_text(yaml.safe_dump(record))
    with pytest.raises(tmpl.TemplateError, match=words):
        tmpl.load_folder(folder)


CHANGED = {
    "source": "second source", "authors": ["B. Person"], "license": "CC-BY-4.0",
    "references": ["doi:new"], "resolution": "100um", "spatial_reference": "orig",
    "skull_stripped": True, "sources": ["bids:raw:a.nii"],
    "dataset_links": {"raw": "https://example.org/r"},
}


def test_new_version_changes_metadata_and_keeps_the_old_one(inputs, library):
    old = add(inputs, library, source="first", license="CC0")
    before = tree(old.path)
    new = tmpl.new_version("T1", "2", root=library, **CHANGED)
    assert tree(old.path) == before and tmpl.load("T1", root=library).version == "2"
    assert {key: new.metadata[key] for key in CHANGED} == CHANGED
    assert new.image_path.name == "tpl-T1_res-100um_T2w.nii.gz"
    assert new.image_path.read_bytes() == old.image_path.read_bytes()
    assert new.mask_path.read_bytes() == old.mask_path.read_bytes()
    atlas = new.atlases["regions"]
    assert atlas.image_path.name == "tpl-T1_atlas-regions_res-100um_dseg.nii.gz"
    assert atlas.labels_path.read_bytes() == old.atlases["regions"].labels_path.read_bytes()
    for path, stripped in ((new.image_path, True), (new.mask_path, None), (atlas.image_path, None)):
        data = read_json(path.with_name(path.name[:-7] + ".json"))
        assert data["Source"] == "second source" and data["License"] == "CC-BY-4.0"
        assert data["Authors"] == ["B. Person"] and data["ReferencesAndLinks"] == ["doi:new"]
        assert data["SpatialReference"] == "orig" and data.get("SkullStripped") is stripped
        assert data["Sources"] == ["bids:raw:a.nii"] and data["Resolution"] == "1 x 1 x 1 mm"
        first = old.path / (path.name[:-7].replace("_res-100um", "") + ".json")
        assert data["SourceSHA256"] == read_json(first)["SourceSHA256"]
    assert read_json(new.path / "atlas-regions_description.json")["License"] == "CC-BY-4.0"
    assert read_json(new.path / "template_description.json")["DatasetLinks"] == CHANGED["dataset_links"]
    changes = (new.path / "CHANGES").read_text()
    assert changes.startswith("2 ") and "Changed source, authors" in changes
    assert changes.endswith((old.path / "CHANGES").read_text())
    assert tmpl.verify("T1", root=library) == []


def test_new_version_keeps_values_of_one_image(inputs, library):
    images = [{"name": "a", "file": inputs["image"], "license": "own"},
              {"name": "b", "file": inputs["image"]}]
    add(inputs, library, image=None, images=images, license="CC0")
    new = tmpl.new_version("T1", "2", license="MIT", root=library)
    assert [item["license"] for item in new.metadata["underlays"]] == ["own", "MIT"]
    sidecars = [read_json(p.with_name(p.name[:-7] + ".json")) for p in new.image_paths]
    assert [data["License"] for data in sidecars] == ["own", "MIT"]


@pytest.mark.parametrize("args, words", [
    ({"version": "1", "license": "MIT"}, "already has version"),
    ({"version": "2"}, "differs"),
    ({"version": "2", "license": "CC0"}, "differs"),
    ({"version": "2", "source": "/home/x/raw.nii"}, "absolute local path"),
    ({"version": "2", "resolution": "1 mm"}, "letters and digits"),
])
def test_new_version_refused_before_writing(inputs, library, args, words):
    add(inputs, library, license="CC0")
    before = tree(library)
    with pytest.raises(tmpl.TemplateError, match=words):
        tmpl.new_version("T1", root=library, **args)
    assert tree(library) == before


def test_new_version_has_no_label_for_several_grids(inputs, library):
    coarse = np.ones((4, 4, 4), np.float32)
    second = write_image(inputs["folder"] / "coarse.nii.gz", coarse, voxel=2.0)
    add(inputs, library, image=[inputs["image"], second])
    with pytest.raises(tmpl.TemplateError, match="one grid"):
        tmpl.new_version("T1", "2", resolution="100um", root=library)
    assert tmpl.new_version("T1", "2", license="MIT", root=library).version == "2"


@pytest.mark.parametrize("stop", ["_seal", "_write_changes", "rename"])
def test_new_version_stopped_in_the_middle(inputs, library, monkeypatch, stop):
    add(inputs, library)
    before = tree(library)

    def crash(*_, **__):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(implementation.os if stop == "rename" else implementation, stop, crash)
        with pytest.raises(KeyboardInterrupt):
            tmpl.new_version("T1", "2", license="MIT", root=library)
    assert tree(library) == before


def test_new_version_command(inputs, library, tmp_path, capsys):
    add(inputs, library)
    values = tmp_path / "values.yaml"
    values.write_text(yaml.safe_dump({"sources": ["bids::a.nii"], "license": "CC0"}))
    command = ["new-version", "T1", "--version", "2", "--library", str(library), "--from", str(values),
               "--author", "A", "--resolution", "100um", "--skull-stripped", "no"]
    assert cli.main(command) == 0
    assert "made mouse/T1 version 2" in capsys.readouterr().out
    record = tmpl.load("T1", root=library).metadata
    assert record["sources"] == ["bids::a.nii"] and record["authors"] == ["A"]
    assert record["skull_stripped"] is False and record["resolution"] == "100um"
    values.write_text("name: other\n")
    assert cli.main(["new-version", "T1", "--version", "3", "--library", str(library),
                     "--from", str(values)]) == 1
    assert "cannot change name" in capsys.readouterr().err


def test_made_dataset_with_two_templates(tmp_path):
    make_bids_dataset(tmp_path / "dataset")
    for name in ("MadeA", "MadeB"):
        assert tmpl.load_folder(tmp_path / "dataset" / f"tpl-{name}").name == name
