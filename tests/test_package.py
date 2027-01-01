import argparse
import ast
import gzip
import hashlib
import inspect
import io
import json
import shutil
import stat
import sys
import warnings
import zipfile
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
import yaml
from conftest import write_image

import brkraw_tmpl as tmpl
from brkraw_tmpl import cli, package

INFO = {"authors": ["A. Person"], "license": "CC-BY-4.0", "references": ["doi:none"]}


def add(inputs, library, **more):
    args = {"name": "T1", "species": "mouse", "image": inputs["image"], "mask": inputs["mask"],
            "atlases": inputs["atlases"], "root": library}
    args.update(INFO)
    args.update(more)
    return tmpl.register(**args)


@pytest.fixture
def exported(inputs, tmp_path):
    add(inputs, tmp_path / "source")
    return tmpl.export_template("T1", tmp_path, root=tmp_path / "source")


def files_in(folder):
    return [p for p in folder.rglob("*") if p.is_file()] if folder.exists() else []


P = "tpl-T1/"
RECORD = P + "template.yaml"


def unpack(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def digest(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def pack(path, files, extra=()):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zipfile warns about a name written twice
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)
            for name, data in extra:
                archive.writestr(name, data)
    return path


def manifest_of(files, /, **changes):
    manifest = json.loads(files["package.json"])
    manifest.update(changes)
    files["package.json"] = json.dumps(manifest).encode()
    return manifest


def relist(files, **record_changes):
    """Change the record and make every checksum agree again."""
    key, inner = (RECORD, P) if RECORD in files else ("template.yaml", "")
    record = yaml.safe_load(files[key])
    record.update(record_changes)
    record["sha256"] = {n.removeprefix(inner): digest(d)["sha256"] for n, d in files.items()
                        if n not in ("package.json", key)}
    files[key] = yaml.safe_dump(record, sort_keys=False).encode()
    manifest_of(files, files={n: digest(d) for n, d in files.items() if n != "package.json"})


def refused(path, library, match):
    with pytest.raises(tmpl.TemplateError, match=match):
        tmpl.import_template(path, root=library)
    assert not library.exists() or not list(library.iterdir())


def test_export_holds_every_file(inputs, library, tmp_path):
    template = add(inputs, library)
    path = tmpl.export_template("T1", tmp_path, root=library)
    assert path == tmp_path / "mouse_T1_1.zip"
    files = unpack(path)
    assert set(files) == {P + name for name in template.paths} | {"package.json"}
    manifest = json.loads(files.pop("package.json"))
    assert manifest["format_version"] == 3 and manifest["brkraw_tmpl_version"] == tmpl.__version__
    assert (manifest["species"], manifest["name"], manifest["version"]) == ("mouse", "T1", "1")
    assert manifest["files"] == {name: digest(data) for name, data in files.items()}
    record = yaml.safe_load(files[RECORD])
    assert record["format_version"] == 3
    assert {key: record[key] for key in INFO} == INFO


def test_export_version_and_file_target(inputs, library, tmp_path):
    add(inputs, library)
    add(inputs, library, version="2")
    assert tmpl.export_template("T1", tmp_path, root=library).name == "mouse_T1_2.zip"
    target = tmp_path / "one.zip"
    assert tmpl.export_template("T1", target, species="mouse", version="1", root=library) == target
    assert json.loads(unpack(target)["package.json"])["version"] == "1"


def test_export_refuses_existing_target(inputs, library, tmp_path):
    add(inputs, library)
    out = tmp_path / "out"
    out.mkdir()
    (out / "mouse_T1_1.zip").write_bytes(b"mine")
    with pytest.raises(tmpl.TemplateError, match="exists already"):
        tmpl.export_template("T1", out, root=library)
    assert [p.name for p in out.iterdir()] == ["mouse_T1_1.zip"]
    assert (out / "mouse_T1_1.zip").read_bytes() == b"mine"


@pytest.mark.parametrize("how", ["missing", "changed"])
def test_export_stops_at_a_bad_file(inputs, library, tmp_path, how):
    template = add(inputs, library)
    if how == "missing":
        template.mask_path.unlink()
    else:
        template.mask_path.write_bytes(b"other")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(tmpl.TemplateError, match=f"{template.mask_path.name}.*{how}"):
        tmpl.export_template("T1", out, root=library)
    assert not list(out.iterdir())


@pytest.mark.parametrize("source", [
    "/data/raw by A.Smith, 2020", "https://a.org/b|/home/user/raw.nii",
    "https://a.org/b \u201c/home/user/raw.nii\u201d", "https://a.org/b\u2018/home/raw.nii\u2019",
    "https://a.org/b\u00ab/home/raw.nii\u00bb", "scan!/home/user/raw.nii",
    "https://a.org/b\u276e/home/user/raw.nii", "doi:10.1234/b\u276e/home/user/raw.nii",
])
def test_export_identifies_a_path_in_an_edited_sidecar(
    inputs: dict, library: Path, tmp_path: Path, source: str,
) -> None:
    template = add(inputs, library)
    sidecar = template.path / "tpl-T1_T2w.json"
    data = json.loads(sidecar.read_text())
    sidecar.write_text(json.dumps(dict(data, Source=source)))
    target = tmp_path / "out.zip"
    with pytest.raises(tmpl.TemplateError, match=r"absolute local path.*Source.*tpl-T1_T2w\.json"):
        tmpl.export_template("T1", target, root=library)
    assert not target.exists()


def test_export_broken_halfway_leaves_nothing(inputs, library, tmp_path, monkeypatch):
    add(inputs, library)
    out = tmp_path / "out"
    out.mkdir()

    def crash(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(package, "_move_new", crash)
    with pytest.raises(KeyboardInterrupt):
        tmpl.export_template("T1", out, root=library)
    assert not list(out.iterdir())


@pytest.mark.parametrize("text", [
    None, "No redistribution.", "Not for distribution", "You may not share these files",
    "Redistribution is strictly prohibited", "For internal use only", "All rights reserved",
    "This atlas must not be passed on", "Do not re-distribute",
    "Passing this file on is prohibited", "Giving this file to others is not\npermitted",
    "Strictly confidential",
])
def test_export_warns_about_the_license(inputs, library, tmp_path, text):
    add(inputs, library, license=text)
    with pytest.warns(UserWarning, match="has to check the license") as caught:
        assert tmpl.export_template("T1", tmp_path, root=library).is_file()
    # Only these two sentences; neither says that passing on is allowed.
    message, = [str(w.message) for w in caught if w.category is UserWarning]
    assert message.startswith("no license is recorded; " if text is None
                              else "the license text seems to forbid passing it on (")
    assert message.endswith("whoever passes this file on has to check the license first")


@pytest.mark.parametrize("text", ["CC0", "CC-BY-4.0", "CC-BY-NC-ND-4.0", "MIT"])
def test_export_without_warning(inputs, library, tmp_path, text):
    add(inputs, library, license=text)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        tmpl.export_template("T1", tmp_path, root=library)


def test_export_warns_about_authors_and_references(inputs, library, tmp_path):
    add(inputs, library, authors=None, references=None)
    with pytest.warns(UserWarning) as caught:
        tmpl.export_template("T1", tmp_path, root=library)
    text = " ".join(str(w.message) for w in caught)
    assert "no authors" in text and "no references" in text


def test_import_equals_export(inputs, library, tmp_path):
    coarse = write_image(inputs["folder"] / "coarse.nii.gz", np.ones((4, 4, 4), np.float32), voxel=2.0)
    source = tmp_path / "source"
    table = inputs["folder"] / "colors.tsv"
    table.write_text("index\tname\tcolor\n1\tcortex\t#102030\n2\tthalamus\t#405060\n", encoding="utf-8")
    atlases = [("regions", inputs["atlases"][0][1], table)]
    add(inputs, source, image=[inputs["image"], coarse], atlases=atlases, strain="B6", age="P60")
    path = tmpl.export_template("T1", tmp_path, root=source)
    shutil.rmtree(inputs["folder"])  # the originals do not exist on the other computer
    tmpl.import_template(path, root=library)
    a, b = tmpl.load("T1", root=source), tmpl.load("T1", root=library)
    assert a.metadata == b.metadata

    def images(template):
        return [nib.load(str(p)) for p in template.image_paths] + [
            template.mask, template.atlases["regions"].image]

    for x, y in zip(images(a), images(b)):
        np.testing.assert_array_equal(x.get_fdata(), y.get_fdata())
        np.testing.assert_array_equal(x.affine, y.affine)
    assert a.atlases["regions"].labels == b.atlases["regions"].labels
    assert [label.color for label in b.atlases["regions"].labels] == ["#102030", "#405060"]
    assert tmpl.verify("T1", root=library) == []
    assert not list(library.rglob(".tmp-*"))


def test_resolution_label_survives_export_and_import(inputs, library, tmp_path):
    source = tmp_path / "source"
    made = add(inputs, source, resolution="100um", spatial_reference="orig", skull_stripped=True)
    path = tmpl.export_template("T1", tmp_path, root=source)
    tmpl.import_template(path, root=library)
    copy = tmpl.load("T1", root=library)

    def files(template):
        return {p.relative_to(template.path).as_posix(): p.read_bytes() for p in files_in(template.path)}

    assert "tpl-T1_res-100um_T2w.nii.gz" in files(made)
    assert files(copy) == files(made)


def test_import_again_writes_nothing(exported, library, monkeypatch):
    tmpl.import_template(exported, root=library)
    before = {p: p.stat().st_mtime_ns for p in library.rglob("*")}
    monkeypatch.setattr(package, "_place", None)
    with pytest.warns(UserWarning, match="already there"):
        tmpl.import_template(exported, root=library)
    assert {p: p.stat().st_mtime_ns for p in library.rglob("*")} == before


def test_import_other_content_is_refused(inputs, exported, library):
    add(inputs, library, strain="other")
    before = {p: p.read_bytes() for p in files_in(library)}
    with pytest.raises(tmpl.TemplateError, match="other content.*brkraw tmpl remove T1"):
        tmpl.import_template(exported, root=library)
    assert {p: p.read_bytes() for p in files_in(library)} == before


def test_import_adds_a_version(inputs, exported, library):
    add(inputs, library, version="2")
    tmpl.import_template(exported, root=library)
    assert tmpl.verify("T1", version="1", root=library) == []
    assert tmpl.load("T1", root=library).version == "2"


@pytest.mark.parametrize("existing", [False, True])
def test_import_broken_halfway_leaves_no_entry(inputs, exported, library, monkeypatch, existing):
    if existing:
        add(inputs, library, version="2")
    before = files_in(library)
    real, written = package._copy_entry, []

    def crash(archive, info, listed, write):
        if getattr(write, "__name__", "") == "write":  # the pass that writes files
            written.append(info)
            if len(written) == 3:
                raise KeyboardInterrupt
        real(archive, info, listed, write)

    monkeypatch.setattr(package, "_copy_entry", crash)
    with pytest.raises(KeyboardInterrupt):
        tmpl.import_template(exported, root=library)
    assert len(written) == 3
    assert files_in(library) == before
    assert not list(library.rglob(".tmp-*"))


def test_import_not_a_zip(tmp_path, library):
    path = tmp_path / "bad.zip"
    path.write_bytes(b"not a zip")
    refused(path, library, "not a readable zip")
    refused(tmp_path / "absent.zip", library, "no such file")


def link_entry():
    info = zipfile.ZipInfo("link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    return info


# zipfile on Windows turns the backslash of an entry into "/", so a\b is a name in a folder there.
@pytest.mark.parametrize("entry, match", [
    ("/abs", "absolute path"), ("../up", r"holds '\.\.'"),
    ("a\\b", "no folders" if sys.platform == "win32" else "backslash"),
    ("C:x", "drive letter"), ("folder/file", "no folders"), (link_entry(), "link"),
    (RECORD, "twice"), (P + "TEMPLATE.YAML", "twice"),
    ("extra.txt", "outside"), ("tpl-T2/anat/extra.txt", "outside"), (P + "extra.txt", "not listed"),
    (P + "anat/extra.txt", "outside"), ("tpl-T1/anat/../../up", r"holds '\.\.'"),
])
def test_import_bad_entry(exported, tmp_path, library, entry, match):
    path = pack(tmp_path / "bad.zip", unpack(exported), extra=[(entry, b"x")])
    refused(path, library, match)


def test_import_unsupported_compression(exported, tmp_path, library):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_BZIP2) as archive:
        for name, data in unpack(exported).items():
            archive.writestr(name, data)
    refused(path, library, "compression")


def no_manifest(files):
    del files["package.json"]


def broken_manifest(files):
    files["package.json"] = b"{"


def missing_file(files):
    del files[P + "template_description.json"]


def other_size(files):
    files[P + "template_description.json"] += b" "


def other_digest(files):
    name = P + "template_description.json"
    files[name] = b"x" * len(files[name])


def unlisted_record(files):
    listed = manifest_of(files)["files"]
    del listed[RECORD]
    manifest_of(files, files=listed)


def bad_item(files):
    listed = manifest_of(files)["files"]
    listed[RECORD] = {"size": "big"}
    manifest_of(files, files=listed)


@pytest.mark.parametrize("change, match", [
    (no_manifest, "no package.json"), (broken_manifest, "cannot be read"),
    (lambda f: manifest_of(f, format_version=4), "format version 4"),
    (lambda f: manifest_of(f, format_version=True), "format version True"),
    (lambda f: manifest_of(f, format="other"), "not that of"),
    (lambda f: manifest_of(f, species="../x"), "species"),
    (lambda f: manifest_of(f, species="Mouse"), "species"),
    (lambda f: manifest_of(f, name="a_b"), "template name"),
    (lambda f: manifest_of(f, version="1."), "version"),
    (lambda f: manifest_of(f, version=1), "version"),
    (missing_file, "listed but not in it"), (other_size, "another size"),
    (other_digest, "sha256"), (unlisted_record, "does not list"), (bad_item, "size and a sha256"),
])
def test_import_bad_package(exported, tmp_path, library, change, match):
    files = unpack(exported)
    change(files)
    refused(pack(tmp_path / "bad.zip", files), library, match)


@pytest.mark.parametrize("changes, match", [
    ({"name": "T2"}, "name differs"), ({"suffix": "T3-w"}, "suffix"),
    ({"images": []}, "list of images"), ({"mask": "../mask.nii.gz"}, "not in the list"),
    ({"atlases": {"a b": {}}}, "atlas name"),
])
def test_import_bad_record(exported, tmp_path, library, changes, match):
    files = unpack(exported)
    relist(files, **changes)
    refused(pack(tmp_path / "bad.zip", files), library, match)


def test_import_checks_the_content(exported, tmp_path, library):
    empty = write_image(tmp_path / "empty.nii.gz", np.zeros((8, 8, 8), np.uint8))
    files = unpack(exported)
    files[P + "tpl-T1_desc-brain_mask.nii.gz"] = empty.read_bytes()
    relist(files)
    refused(pack(tmp_path / "bad.zip", files), library, "mask is empty")
    assert not library.exists()


def test_import_needs_free_space(exported, library, monkeypatch):
    usage = shutil.disk_usage(".")
    monkeypatch.setattr(package.shutil, "disk_usage", lambda _: usage._replace(free=10))
    refused(exported, library, "are free")


def test_entry_is_never_read_beyond_its_listed_size():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("a", b"x" * 100)
    written = bytearray()
    with zipfile.ZipFile(data) as archive:
        with pytest.raises(tmpl.TemplateError, match="larger than listed"):
            package._copy_entry(archive, archive.getinfo("a"), digest(b"x" * 10), written.extend)
    assert len(written) <= 10


def test_commands(inputs, library, tmp_path, capsys):
    add(inputs, tmp_path / "source", license=None)
    out = tmp_path / "out"
    out.mkdir()
    export = ["export", "T1", "--output", str(out), "--library", str(tmp_path / "source")]
    assert cli.main(export) == 0
    text = capsys.readouterr().out
    assert "warning: no license is recorded" in text
    assert "exported:  mouse/T1 version 1" in text and "file:      " in text
    assert cli.main(export) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "Traceback" not in error

    command = ["import", str(out / "mouse_T1_1.zip"), "--library", str(library)]
    assert cli.main(command) == 0
    assert "imported:  mouse/T1 version 1" in capsys.readouterr().out
    assert cli.main(command) == 0
    assert "already there" in capsys.readouterr().out
    (out / "bad.zip").write_bytes(b"x")
    assert cli.main(["import", str(out / "bad.zip"), "--library", str(library)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "Traceback" not in error


def snapshot(library):
    return {p: p.stat().st_mtime_ns if p.is_dir() else p.read_bytes() for p in library.rglob("*")}


def test_import_again_checks_the_content(exported, tmp_path, library):
    files = unpack(exported)
    empty = write_image(tmp_path / "empty.nii.gz", np.zeros((8, 8, 8), np.uint8))
    files[P + "tpl-T1_desc-brain_mask.nii.gz"] = empty.read_bytes()
    relist(files)
    bad = pack(tmp_path / "bad.zip", files)
    tmpl.import_template(exported, root=library)
    folder = tmpl.load("T1", root=library).path
    for name, data in files.items():  # the library holds the same empty mask
        if name != "package.json":
            (folder / name.removeprefix(P)).write_bytes(data)
    assert tmpl.verify("T1", root=library) == []
    before = snapshot(library)
    with pytest.raises(tmpl.TemplateError, match="mask is empty"):
        tmpl.import_template(bad, root=library)
    assert snapshot(library) == before


def extra_file(folder):
    (folder / "notes.txt").write_text("mine")


def changed_file(folder):
    (folder / "template_description.json").write_text("{}")


def missing_in_library(folder):
    (folder / "template_description.json").unlink()


def broken_record(folder):
    (folder / "template.yaml").write_bytes(b"\xff")


@pytest.mark.parametrize("change, match", [
    (extra_file, "notes.txt was not registered"),
    (changed_file, "template_description.json has changed"),
    (missing_in_library, "template_description.json is missing"),
    (broken_record, "cannot be read"),
])
def test_import_over_a_damaged_version(exported, library, change, match):
    tmpl.import_template(exported, root=library)
    change(library / "mouse" / "T1" / "1" / "tpl-T1")
    before = snapshot(library)
    with pytest.raises(tmpl.TemplateError, match=f"damaged or has extra files.*{match}") as caught:
        tmpl.import_template(exported, root=library)
    assert "brkraw tmpl show T1 --species mouse --version 1 --verify" in str(caught.value)
    assert snapshot(library) == before


UNKNOWN = "~nosuchuser_x/there"


# Python on Windows makes ~name a folder beside the own home folder and never fails.
@pytest.mark.skipif(sys.platform == "win32", reason="Windows never says that ~name has no home folder")
@pytest.mark.parametrize("command", [
    ["export", "T1", "--output", UNKNOWN, "--library", "SOURCE"],
    ["export", "T1", "--library", UNKNOWN],
    ["import", UNKNOWN, "--library", "SOURCE"],
    ["import", "FILE", "--library", UNKNOWN],
])
def test_commands_unknown_user(exported, tmp_path, monkeypatch, capsys, command):
    monkeypatch.chdir(tmp_path)
    values = {"SOURCE": str(tmp_path / "source"), "FILE": str(exported)}
    assert cli.main([values.get(word, word) for word in command]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "no home folder" in error and "Traceback" not in error
    assert not list(tmp_path.glob("~*"))


def record_file(library):
    return library / "mouse" / "T1" / "1" / "tpl-T1" / "template.yaml"


def padded(data):
    """The record with one reference of 17 MiB; padded as text, so no YAML is written or read."""
    assert data.count(b"doi:none") == 1
    return data.replace(b"doi:none", b"doi:" + b"x" * (17 << 20))


def export_refused(library, tmp_path, capsys, match):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(tmpl.TemplateError, match=match):
        tmpl.export_template("T1", out, root=library)
    assert not list(out.iterdir())
    assert cli.main(["export", "T1", "--output", str(out), "--library", str(library)]) == 1
    error = capsys.readouterr().err
    assert error.startswith("error: ") and "Traceback" not in error
    assert not list(out.iterdir())


def test_export_refuses_a_record_above_the_limit(inputs, library, tmp_path, capsys):
    add(inputs, library)
    path = record_file(library)
    path.write_bytes(padded(path.read_bytes()))
    export_refused(library, tmp_path, capsys, "template.yaml is too large")


def test_export_refuses_a_manifest_above_the_limit(inputs, library, tmp_path, capsys, monkeypatch):
    add(inputs, library)
    monkeypatch.setattr(package, "_MANIFEST_LIMIT", 100)
    export_refused(library, tmp_path, capsys, "package.json is too large")


def test_import_refuses_a_record_above_the_limit(exported, tmp_path, library):
    files = unpack(exported)
    files[RECORD] = padded(files[RECORD])
    manifest_of(files, files={n: digest(d) for n, d in files.items() if n != "package.json"})
    refused(pack(tmp_path / "bad.zip", files), library, "template.yaml is too large")


@pytest.mark.parametrize("key, value", [
    ("sha256", None), ("sha256", []), ("sha256", 5), ("sha256", {"a": 1}), ("sha256", {1: "a"}),
    ("images", None), ("images", 5), ("images", [5]), ("mask", 5), ("mask", []),
    ("atlases", None), ("atlases", []), ("atlases", {"regions": None}),
    ("atlases", {"regions": {"image": 5, "labels": None}}),
    ("suffix", None), ("name", None), ("species", []), ("version", 1),
])
def test_export_names_a_damaged_field(inputs, library, tmp_path, capsys, key, value):
    add(inputs, library)
    path = record_file(library)
    record = yaml.safe_load(path.read_bytes())
    record[key] = value
    path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")
    export_refused(library, tmp_path, capsys, rf"template\.yaml: .*{key}")


@pytest.mark.parametrize("data", [b"\xff", b"[", b"- a\n", b"5\n", b"suffix: T2w\n"])
def test_export_of_an_unreadable_record(inputs, library, tmp_path, capsys, data):
    add(inputs, library)
    record_file(library).write_bytes(data)
    export_refused(library, tmp_path, capsys, "nothing was exported.*damaged")


@pytest.mark.parametrize("error", [AttributeError, TypeError, KeyError, yaml.YAMLError])
@pytest.mark.parametrize("function", ["load", "verify"])
def test_export_when_the_library_cannot_read_a_record(inputs, library, tmp_path, capsys, monkeypatch,
                                                      function, error):
    add(inputs, library)

    def fail(*_, **__):
        raise error("x")

    monkeypatch.setattr(package, function, fail)
    export_refused(library, tmp_path, capsys, r"template\.yaml is damaged")


def test_signatures():
    def shape(function):
        return [(p.name, p.kind.name, None if p.default is p.empty else repr(p.default))
                for p in inspect.signature(function).parameters.values()]

    either, keyword = "POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY"
    assert shape(tmpl.export_template) == [
        ("name", either, None), ("target", either, None), ("species", either, "None"),
        ("version", either, "None"), ("root", keyword, "None")]
    assert shape(tmpl.import_template) == [("source", either, None), ("root", keyword, "None")]
    assert {"export_template", "import_template"} <= set(tmpl.__all__)


def test_only_the_allowed_imports_and_ascii():
    allowed = {"__future__", "argparse", "contextlib", "hashlib", "json", "os", "pathlib", "re",
               "shutil", "stat", "sys", "time", "typing", "uuid", "warnings", "zipfile",
               "numpy", "nibabel", "yaml"}
    folder = Path(package.__file__).parent
    for name in ("package.py", "cli.py", "__init__.py"):
        data = (folder / name).read_bytes()
        data.decode("ascii")
        used = set()
        for node in ast.walk(ast.parse(data)):
            if isinstance(node, ast.Import):
                used |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                used.add(node.module.split(".")[0])
        assert used <= allowed, name
    Path(__file__).read_bytes().decode("ascii")


def test_docstring_says_who_checks_the_license():
    text = " ".join(tmpl.export_template.__doc__.split())
    assert "Whoever passes the file on has to check the license first" in text


def test_export_writes_beside_the_target_and_moves_last(inputs, library, tmp_path, monkeypatch):
    add(inputs, library)
    out = tmp_path / "out"
    out.mkdir()
    real, moves = package._move_new, []

    def spy(temporary, target):
        moves.append((temporary.parent, temporary.name != target.name, temporary.is_file(), target.exists()))
        real(temporary, target)

    monkeypatch.setattr(package, "_move_new", spy)
    path = tmpl.export_template("T1", out, root=library)
    assert moves == [(out, True, True, False)]
    assert list(out.iterdir()) == [path]


@pytest.mark.parametrize("hard_links", [True, False])
def test_move_never_replaces_a_file(tmp_path, monkeypatch, hard_links):
    def no_links(*_):
        raise OSError("no hard links")

    if not hard_links:
        monkeypatch.setattr(package.os, "link", no_links)
    temporary, target = tmp_path / "temporary", tmp_path / "target"
    temporary.write_bytes(b"new")
    target.write_bytes(b"mine")
    with pytest.raises(tmpl.TemplateError, match="exists already"):
        package._move_new(temporary, target)
    assert target.read_bytes() == b"mine"
    target.unlink()
    package._move_new(temporary, target)
    assert target.read_bytes() == b"new" and not temporary.exists()


def test_export_without_hard_links_keeps_a_target_that_appears(inputs, library, tmp_path, monkeypatch):
    add(inputs, library)
    out = tmp_path / "out"
    out.mkdir()

    def appear(_, target):
        Path(target).write_bytes(b"mine")
        raise OSError("no hard links")

    monkeypatch.setattr(package.os, "link", appear)
    with pytest.raises(tmpl.TemplateError, match="exists already"):
        tmpl.export_template("T1", out, root=library)
    assert [p.name for p in out.iterdir()] == ["mouse_T1_1.zip"]
    assert (out / "mouse_T1_1.zip").read_bytes() == b"mine"


def test_export_without_hard_links_leaves_nothing_when_the_move_fails(inputs, library, tmp_path,
                                                                     monkeypatch):
    add(inputs, library)
    out = tmp_path / "out"
    out.mkdir()

    def no_links(*_):
        raise OSError("no hard links")

    def fail(*_):
        raise OSError("the move failed")

    monkeypatch.setattr(package.os, "link", no_links)
    monkeypatch.setattr(package.os, "replace", fail)
    with pytest.raises(OSError, match="the move failed"):
        tmpl.export_template("T1", out, root=library)
    assert not list(out.iterdir())


def test_export_stops_when_a_file_changes_after_the_comparison(inputs, library, tmp_path, capsys,
                                                               monkeypatch):
    template = add(inputs, library)
    template.mask_path.write_bytes(b"other")
    monkeypatch.setattr(package, "verify", lambda *_, **__: [])
    export_refused(library, tmp_path, capsys, f"{template.mask_path.name} changed while it was read")


def test_export_into_a_missing_folder(inputs, library, tmp_path):
    add(inputs, library)
    with pytest.raises(tmpl.TemplateError, match="does not exist; create it first"):
        tmpl.export_template("T1", tmp_path / "absent" / "one.zip", root=library)
    assert not (tmp_path / "absent").exists()


@pytest.mark.parametrize("key", [RECORD, "format_version"])
def test_import_refuses_a_key_named_twice(exported, tmp_path, library, key):
    files = unpack(exported)
    manifest = json.loads(files["package.json"])
    text = files["package.json"].decode()
    if key in manifest["files"]:  # a file name; the last entry is the right one
        start, again = '"files": {', f'"{key}": {json.dumps(manifest["files"][key])},'
    else:
        start, again = "{", f'"{key}": {json.dumps(manifest[key])},'
    assert start in text
    files["package.json"] = text.replace(start, start + again, 1).encode()
    refused(pack(tmp_path / "bad.zip", files), library, rf"package\.json names '{key}' twice")


def test_import_refuses_a_manifest_above_the_limit(exported, library, monkeypatch):
    monkeypatch.setattr(package, "_MANIFEST_LIMIT", 100)
    refused(exported, library, "package.json is too large")


def test_export_and_import_share_the_record_limit(inputs, exported, tmp_path, library, capsys, monkeypatch):
    monkeypatch.setattr(package, "_RECORD_LIMIT", 10)
    refused(exported, library, "template.yaml is too large")
    add(inputs, library)
    (tmp_path / "second").mkdir()
    export_refused(library, tmp_path / "second", capsys, "template.yaml is too large")


def test_entry_shorter_than_listed():
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("a", b"x" * 10)
    with zipfile.ZipFile(data) as archive:
        with pytest.raises(tmpl.TemplateError, match="shorter than listed"):
            package._copy_entry(archive, archive.getinfo("a"), digest(b"x" * 100), bytearray().extend)


@pytest.mark.parametrize("existing", [False, True])
def test_import_broken_at_the_move_leaves_no_entry(inputs, exported, library, monkeypatch, existing):
    if existing:
        add(inputs, library, version="2")
    before = files_in(library)

    def crash(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(package.os, "rename", crash)
        with pytest.raises(KeyboardInterrupt):
            tmpl.import_template(exported, root=library)
    assert files_in(library) == before
    assert not list(library.rglob(".tmp-*"))
    assert existing or not library.exists()


def test_import_again_without_free_space(exported, library, monkeypatch):
    tmpl.import_template(exported, root=library)
    before = snapshot(library)
    usage = shutil.disk_usage(".")
    monkeypatch.setattr(package.shutil, "disk_usage", lambda _: usage._replace(free=10))
    with pytest.raises(tmpl.TemplateError, match="are free"):
        tmpl.import_template(exported, root=library)
    assert snapshot(library) == before


def test_import_name_differing_only_in_case(inputs, exported, library):
    add(inputs, library, name="t1")
    before = snapshot(library)
    with pytest.raises(tmpl.TemplateError, match="only in case.*brkraw tmpl remove t1"):
        tmpl.import_template(exported, root=library)
    assert snapshot(library) == before


def test_import_version_differing_only_in_case(inputs, library, tmp_path):
    add(inputs, tmp_path / "source", version="a")
    path = tmpl.export_template("T1", tmp_path, root=tmp_path / "source")
    add(inputs, library, version="A")
    before = snapshot(library)
    with pytest.raises(tmpl.TemplateError, match="version A with other content"):
        tmpl.import_template(path, root=library)
    assert snapshot(library) == before


def test_import_over_an_incomplete_version(exported, library):
    (library / "mouse" / "T1" / "1").mkdir(parents=True)
    before = snapshot(library)
    with pytest.raises(tmpl.TemplateError, match="no complete version; move it away"):
        tmpl.import_template(exported, root=library)
    assert snapshot(library) == before


CONVERTED = {"old-format", "tpl-T1"}


def flat_files(exported: Path) -> dict:
    """Reproduce the flat layout and shared sidecar of format 1."""
    files = unpack(exported)
    record = yaml.safe_load(files.pop(RECORD))
    del record["format_version"], files[P + "CHANGES"], files[P + "template_description.json"]
    flat = {name.removeprefix(P): data for name, data in files.items()
            if not (name.startswith(P + "tpl-") and name.endswith(".json"))}
    flat["template.yaml"] = yaml.safe_dump(record).encode()
    flat["dataset_description.json"] = json.dumps({"Name": "T1", "DatasetType": "derivative"}).encode()
    flat["tpl-T1_T2w.json"] = json.dumps({
        "Authors": INFO["authors"], "License": INFO["license"],
        "ReferencesAndLinks": INFO["references"],
    }).encode()
    manifest_of(flat, format_version=1)
    relist(flat, images=[Path(name).name for name in record["images"]],
           mask=Path(record["mask"]).name,
           atlases={name: {key: Path(file).name for key, file in item.items()}
                    for name, item in record["atlases"].items()},
           originals={"tpl-T1_T2w.nii.gz": "/home/olduser/image.nii.gz"})
    return flat


def anat_files(exported: Path) -> dict:
    """Reproduce format 2: a BIDS dataset with tpl-T1/anat/ and the record beside it."""
    files = unpack(exported)
    record = yaml.safe_load(files.pop(RECORD))
    del record["format_version"], files[P + "CHANGES"], files[P + "template_description.json"]

    def place(name: str) -> str:
        return P + "anat/" + name if name.startswith("tpl-") else name

    old = {place(name.removeprefix(P)): data for name, data in files.items() if name != "package.json"}
    old["dataset_description.json"] = json.dumps({"Name": "T1", "DatasetType": "derivative"}).encode()
    old[".bidsignore"] = package.BIDSIGNORE_TEXT.encode()
    old["package.json"] = files["package.json"]
    record["images"] = [place(name) for name in record["images"]]
    record["mask"] = place(record["mask"]) if record["mask"] else None
    record["atlases"] = {atlas: {key: place(name) for key, name in item.items()}
                         for atlas, item in record["atlases"].items()}
    for item in record.get("underlays", []):
        item["file"] = place(item["file"])
    old["template.yaml"] = yaml.safe_dump(record, sort_keys=False).encode()
    manifest_of(old, format_version=2)
    relist(old)
    return old


def legacy_command(action: str, files: dict, library: Path, tmp_path: Path) -> list:
    """Give the same flat files to either migration route."""
    command = [action, "--library", str(library)]
    if action == "import":
        command.append(str(pack(tmp_path / "old.zip", files)))
    else:
        folder = library / "mouse" / "T1" / "1"
        folder.mkdir(parents=True)
        for name, data in files.items():
            if name != "package.json":
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(data)
    return command


@pytest.mark.parametrize("action", ["import", "convert"])
@pytest.mark.parametrize("source", [
    "/data/raw by A.Smith, 2020", "  /home/olduser/raw.nii: Smith 2020, doi:10.1234/study  ",
    "~/x", r"C:\x", r"\\srv\x", "file:///x", "/home/x/y",
    "https://a.org/b/c, /home/olduser/Study One/raw.nii",
])
def test_legacy_local_text(
    exported: Path, library: Path, tmp_path: Path, capsys: pytest.CaptureFixture,
    action: str, source: str,
) -> None:
    """Keep every character locally, warn by field and stop export on the source alone."""
    files = flat_files(exported)
    filename = "tpl-T1_T2w.nii.gz"
    image = nib.Nifti1Image.from_bytes(gzip.decompress(files[filename]))
    image.header["descrip"] = b"/home/headeruser/scan.nii"
    image.header.extensions.append(nib.nifti1.Nifti1Extension(6, source.encode()))
    files[filename] = gzip.compress(image.to_bytes())
    references = ["https://a.org/b/c", "doi:10.1234/study", "private/scans/rat01.nii.gz"]
    relist(files, source=source, authors=["Team", "olduser"], references=references)
    command = legacy_command(action, files, library, tmp_path)
    assert cli.main(command) == 0
    output = capsys.readouterr().out
    assert all(key in output for key in ("removed", "originals", "descrip", "extensions"))
    assert "warning: absolute local path in source" in output and "template.yaml" in output
    assert "absolute local path in references" not in output
    assert source not in output and "/home/olduser/" not in output
    template = tmpl.load("T1", root=library)
    assert "originals" not in template.metadata
    assert template.metadata["source"] == source
    assert template.metadata["authors"] == ["Team", "olduser"]
    assert template.metadata["references"] == references
    sidecar = json.loads((template.path / "tpl-T1_T2w.json").read_text())
    assert sidecar["Source"] == source
    assert sidecar["Authors"] == template.metadata["authors"]
    assert sidecar["ReferencesAndLinks"] == template.metadata["references"]
    assert sidecar["SourceSHA256"] == digest(files[filename])["sha256"]
    np.testing.assert_array_equal(template.image.get_fdata(), image.get_fdata())
    np.testing.assert_array_equal(template.image.affine, image.affine)
    assert tmpl.verify("T1", root=library) == []
    assert (template.path.parent / "old-format" / filename).read_bytes() == files[filename]
    for path in template.paths.values():
        if path.suffix == ".gz":
            data = gzip.decompress(path.read_bytes())
            assert b"/home/headeruser/" not in data and source.encode() not in data
    before = snapshot(library)
    assert cli.main(command) == 0
    target = tmp_path / "blocked.zip"
    with pytest.raises(tmpl.TemplateError, match=r"absolute local path.*source.*template\.yaml"):
        tmpl.export_template("T1", target, root=library)
    assert not target.exists()
    assert snapshot(library) == before


@pytest.mark.parametrize("action", ["import", "convert"])
def test_legacy_sidecar_text(
    exported: Path, library: Path, tmp_path: Path, action: str, capsys: pytest.CaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep every flat file intact and use only the record for the new dataset."""
    files = flat_files(exported)
    source = "https://a.org/b|/home/user/raw.nii"
    files["tpl-T1_T2w.json"] = json.dumps({
        "Source": source, "Authors": ["Image team"], "License": "Image terms",
        "ReferencesAndLinks": ["doi:10.1234/study", "Image paper"],
    }).encode()
    files["dataset_description.json"] = json.dumps({
        "Authors": ["Image team", "Dataset team"], "ReferencesAndLinks": ["Dataset paper"],
        "Acknowledgements": "Unlisted dataset text",
    }).encode()
    files["atlas-regions_description.json"] = json.dumps({
        "AtlasName": "regions", "License": "Atlas terms", "Details": {"Note": "Private atlas text"},
    }).encode()
    relist(files, source=None, authors=["Record team"], license="Record terms",
           references=["doi:10.1234/study"], notes="Private record text")
    version = library / "mouse" / "T1" / "1"
    command = legacy_command(action, files, library, tmp_path)
    assert cli.main(command) == 0
    output = capsys.readouterr().out
    assert "old-format/" in output and "absolute local path" not in output
    template = tmpl.load("T1", root=library)
    assert template.path == version / "tpl-T1"
    assert {p.name for p in version.iterdir()} == CONVERTED
    backup = version / "old-format"
    assert {p.name: p.read_bytes() for p in backup.iterdir()} == {
        name: data for name, data in files.items() if name != "package.json"
    }
    assert "notes" not in template.metadata
    assert template.metadata["source"] is None
    assert template.metadata["license"] == "Record terms"
    assert template.metadata["authors"] == ["Record team"]
    assert template.metadata["references"] == ["doi:10.1234/study"]
    sidecar = json.loads((template.path / "tpl-T1_T2w.json").read_text())
    assert "Source" not in sidecar
    assert sidecar["License"] == template.metadata["license"]
    assert sidecar["Authors"] == template.metadata["authors"]
    assert sidecar["ReferencesAndLinks"] == template.metadata["references"]
    scandir = package.os.scandir

    def skip_backup(path: Any) -> Any:
        assert str(path) != str(backup)
        return scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(package.os, "scandir", skip_backup)
        assert tmpl.verify("T1", root=library) == []
        archive = tmpl.export_template("T1", tmp_path / "clean.zip", root=library)
    portable = unpack(archive)
    assert set(portable) == {P + name for name in template.paths} | {"package.json"}
    for name, data in portable.items():
        assert "old-format" not in name
        assert source.encode() not in data and b"olduser" not in data and b"Private" not in data


def test_import_warns_for_each_preserved_field(exported: Path, library: Path, tmp_path: Path) -> None:
    files = flat_files(exported)
    table = "tpl-T1_atlas-regions_dseg.tsv"
    files[table] = files[table].replace(b"cortex", b" /data/raw by A.Smith, 2020 ")
    authors = ["A.Smith", r"Team (C:\x)"]
    references = ["doi:10.1234/study", "file:///x"]
    relist(files, authors=authors, references=references)
    path = pack(tmp_path / "old.zip", files)
    with pytest.warns(UserWarning) as caught:
        template = tmpl.import_template(path, root=library)
    messages = [str(item.message) for item in caught]
    for field in ("authors[1]", "references[1]"):
        assert any(field in message and "template.yaml" in message for message in messages)
    assert any("labels.name" in message and table in message for message in messages)
    assert any("old-format/" in message for message in messages)
    assert template.metadata["authors"] == authors
    assert template.metadata["references"] == references
    assert template.atlases["regions"].labels_path.read_bytes() == files[table]
    assert tmpl.verify("T1", root=library) == []


def test_convert_continues_after_bad_version(
    exported: Path, library: Path, capsys: pytest.CaptureFixture,
) -> None:
    files = flat_files(exported)
    relist(files, source="/home/olduser/image.nii")
    first = library / "mouse" / "T1" / "0"
    later = first.with_name("1")
    first.mkdir(parents=True)
    (first / "template.yaml").write_bytes(b"[")
    before = snapshot(first)
    later.mkdir()
    for name, data in files.items():
        if name != "package.json":
            (later / name).write_bytes(data)
    command = ["convert", "--library", str(library)]
    assert cli.main(command) == 1
    output = capsys.readouterr()
    assert "version 0" in output.err and "source" in output.out
    assert snapshot(first) == before
    assert tmpl.load("T1", version="1", root=library).path == later / "tpl-T1"
    assert tmpl.verify("T1", version="1", root=library) == []
    converted = snapshot(library)
    assert cli.main(command) == 1
    assert snapshot(library) == converted


def test_import_never_opens_the_originals(exported, tmp_path, library):
    other = tmp_path / "other-computer"
    other.mkdir()
    (other / "file").write_bytes(b"x")
    files = flat_files(exported)
    names = yaml.safe_load(files["template.yaml"])["sha256"]
    originals = {name: str(other / "file") for name in names}
    relist(files, originals=originals)
    path = pack(tmp_path / "moved.zip", files)
    opened, active = [], [True]

    def hook(event, args):  # an audit hook cannot be removed; it is switched off below
        if active[0] and event in ("open", "os.listdir", "os.scandir") and str(other) in str(args[0]):
            opened.append(args[0])

    sys.addaudithook(hook)
    try:
        (other / "file").read_bytes()
        assert opened  # the hook sees an opening
        opened.clear()
        with pytest.warns(UserWarning, match="old-format/"):
            tmpl.import_template(path, root=library)
        assert tmpl.verify("T1", root=library) == []
        template = tmpl.load("T1", root=library)
        assert "originals" not in template.metadata
        assert template.image_path.parent == template.path
        assert template.atlases["regions"].labels[0].name == "cortex"
        with pytest.warns(UserWarning, match="already there"):
            tmpl.import_template(path, root=library)
        assert not opened
    finally:
        active[0] = False


@pytest.mark.parametrize("stop", ["before", "between", "after"])
def test_convert_resumes_and_can_run_twice(
    exported: Path, library: Path, monkeypatch: pytest.MonkeyPatch, stop: str,
) -> None:
    version = library / "mouse" / "T1" / "1"
    version.mkdir(parents=True)
    files = flat_files(exported)
    files["tpl-T1_T2w.json"] = json.dumps({"Source": "  Sidecar source  "}).encode()
    relist(files, source="Record source")
    del files["package.json"]
    files["notes.txt"] = b"not registered"
    for name, data in files.items():
        (version / name).write_bytes(data)
    command = ["convert", "--library", str(library)]
    rename = package.os.rename
    waiting = version.parent / ".convert-1"

    def interrupt(src: Path, dst: Path) -> None:
        if src == version and stop == "before":
            raise KeyboardInterrupt
        rename(src, dst)
        if (src == version and stop == "between") or (dst == version and stop == "after"):
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(package.os, "rename", interrupt)
        with pytest.raises(KeyboardInterrupt):
            cli.main(command)
    old = {"before": version, "between": waiting / "old-format", "after": version / "old-format"}[stop]
    assert {name: (old / name).read_bytes() for name in files} == files
    if stop == "before":
        with pytest.raises(tmpl.TemplateError, match="brkraw tmpl convert"):
            tmpl.load("T1", root=library)
    if stop == "between":
        # A folder that appeared meanwhile is left alone, and so are the waiting files.
        version.mkdir()
        (version / "mine").write_bytes(b"mine")
        with pytest.raises(tmpl.TemplateError, match="waits in"):
            package.convert(library)
        assert (version / "mine").read_bytes() == b"mine"
        assert {name: (old / name).read_bytes() for name in files} == files
        (version / "mine").unlink()
        version.rmdir()
    assert cli.main(command) == 0
    template = tmpl.load("T1", root=library)
    assert template.path == version / "tpl-T1" and not waiting.exists()
    assert {path.name for path in version.iterdir()} == CONVERTED
    assert template.metadata["source"] == "Record source"
    assert {path.name: path.read_bytes() for path in (version / "old-format").iterdir()} == files
    assert template.image_path.read_bytes() == files["tpl-T1_T2w.nii.gz"]
    assert template.mask is not None and len(template.atlases["regions"].labels) == 2
    assert tmpl.verify("T1", root=library) == []
    assert all(b"olduser" not in path.read_bytes() for path in template.paths.values())
    before = snapshot(library)
    assert cli.main(command) == 0
    assert snapshot(library) == before


def test_import_refuses_another_bidsignore(exported: Path, tmp_path: Path, library: Path) -> None:
    files = anat_files(exported)
    files[".bidsignore"] += b"/home/privateuser/study\n"
    relist(files)
    refused(pack(tmp_path / "bad.zip", files), library, "must name only what is not BIDS")


@pytest.mark.parametrize("missing", [
    "CHANGES", "template_description.json", "tpl-T1_T2w.json", "tpl-T1_atlas-regions_dseg.tsv",
])
def test_import_refuses_missing_parts_even_when_relisted(
    exported: Path, tmp_path: Path, library: Path, missing: str,
) -> None:
    tmpl.import_template(exported, root=library)
    before = snapshot(library)
    files = unpack(exported)
    del files[P + missing]
    relist(files)
    with pytest.raises(tmpl.TemplateError, match=missing):
        tmpl.import_template(pack(tmp_path / "bad.zip", files), root=library)
    assert snapshot(library) == before


@pytest.mark.parametrize("problem", ["path", "sha256", "source", "manifest", "sidecar"])
def test_bad_archive_preserves_existing_library(
    exported: Path, tmp_path: Path, library: Path, problem: str,
) -> None:
    tmpl.import_template(exported, root=library)
    before = snapshot(library)
    files = unpack(exported)
    extra = []
    if problem == "path":
        extra.append(("tpl-T1/../../outside", b"x"))
        match = r"holds '\.\.'"
    elif problem == "sha256":
        other_digest(files)
        match = "sha256"
    elif problem == "manifest":
        manifest_of(files, source="/home/privateuser/study")
        match = "local path"
    elif problem == "sidecar":
        files[P + "tpl-T1_T2w.json"] = b"{}"
        relist(files)
        match = "source sha256"
    else:
        files[P + "tpl-T1_T2w.json"] = b'{"Source":"/home/privateuser/study"}'
        relist(files)
        match = "local path"
    with pytest.raises(tmpl.TemplateError, match=match):
        tmpl.import_template(pack(tmp_path / "bad.zip", files, extra), root=library)
    assert snapshot(library) == before


@pytest.mark.parametrize("location", [
    "record", "comment", "duplicate", "sidecar", "table", "descrip", "filename", "extensions", "manifest", "zip",
])
def test_relisted_private_text_is_refused(
    exported: Path, library: Path, tmp_path: Path, location: str,
) -> None:
    """Recomputing all checksums does not make local details portable."""
    files = unpack(exported)
    text = "from `/home/privateuser/study one/input.nii`"
    if location == "record":
        relist(files, references=[text])
    elif location in ("comment", "duplicate"):
        prefix = "# " if location == "comment" else "source: "
        files[RECORD] = f"{prefix}{text}\n".encode() + files[RECORD]
        manifest_of(files, files={n: digest(d) for n, d in files.items() if n != "package.json"})
    elif location == "sidecar":
        key = P + "tpl-T1_T2w.json"
        files[key] = json.dumps(dict(json.loads(files[key]), Source=text)).encode()
        relist(files)
    elif location == "table":
        key = P + "tpl-T1_atlas-regions_dseg.tsv"
        files[key] = files[key].replace(b"cortex", text.encode())
        relist(files)
    elif location in ("descrip", "filename", "extensions"):
        key = P + "tpl-T1_T2w.nii.gz"
        image = nib.Nifti1Image.from_bytes(gzip.decompress(files[key]))
        if location == "descrip":
            image.header["descrip"] = text.encode()
        elif location == "filename":
            image.header["aux_file"] = b"original-scan.nii"
        else:
            image.header.extensions.append(nib.nifti1.Nifti1Extension(6, text.encode()))
        files[key] = gzip.compress(image.to_bytes())
        relist(files)
    elif location == "manifest":
        manifest_of(files, notes=text)
    bad = pack(tmp_path / "bad.zip", files)
    if location == "zip":
        with zipfile.ZipFile(bad, "a") as archive:
            archive.comment = text.encode()
    match = {
        "duplicate": "names a field twice", "descrip": "NIfTI text fields",
        "filename": "NIfTI text fields", "extensions": "NIfTI extensions",
    }.get(location, "local path")
    refused(bad, library, match)
    if location not in ("manifest", "zip"):
        tmpl.import_template(exported, root=library)
        folder = tmpl.load("T1", root=library).path
        for key, data in files.items():
            if key != "package.json":
                (folder / key.removeprefix(P)).write_bytes(data)
        target = tmp_path / "private.zip"
        with pytest.raises(tmpl.TemplateError, match=match) as caught:
            tmpl.export_template("T1", target, root=library)
        if location in ("record", "comment", "sidecar", "table"):
            field, filename = {
                "record": ("references", "template.yaml"),
                "comment": ("comments", "template.yaml"),
                "sidecar": ("Source", "tpl-T1_T2w.json"),
                "table": ("labels.name", "tpl-T1_atlas-regions_dseg.tsv"),
            }[location]
            assert field in str(caught.value) and filename in str(caught.value)
        assert not target.exists()


def test_import_checks_named_image_sidecars(inputs: dict, library: Path, tmp_path: Path) -> None:
    source = tmp_path / "source"
    images = [{"name": "A", "file": inputs["image"]}, {"name": "B", "file": inputs["mask"]}]
    images = [dict(item, contrast="T2w") for item in images]
    tmpl.register("T1", "mouse", images=images, root=source, **INFO)
    files = unpack(tmpl.export_template("T1", tmp_path, root=source))
    filename = P + "tpl-T1_desc-B_T2w.json"
    sidecar = json.loads(files[filename])
    sidecar["SourceSHA256"] = "0" * 64
    files[filename] = json.dumps(sidecar).encode()
    relist(files)
    refused(pack(tmp_path / "bad.zip", files), library, "different source sha256")
    assert not library.exists()


def test_import_requires_a_separate_mask(inputs: dict, library: Path, tmp_path: Path) -> None:
    source = tmp_path / "source"
    images = [{"contrast": "mask", "file": inputs["mask"]}]
    tmpl.register("T1", "mouse", images=images, mask=inputs["mask"], root=source, **INFO)
    files = unpack(tmpl.export_template("T1", tmp_path, root=source))
    record = yaml.safe_load(files[RECORD])
    assert record["images"] == ["tpl-T1_mask.nii.gz"]  # one image of its modality: no desc-
    # List the mask file as the image too, under the name that fits its file name.
    listed = dict(record["underlays"][0], name="brain", file=record["mask"])
    relist(files, images=[record["mask"]], underlays=[listed], default_image="brain")
    refused(pack(tmp_path / "bad.zip", files), library, "more than one image")


def aligned(text, keys):
    rows = [line for line in text.splitlines() if not line.startswith("warning:")]
    assert [row[:11].rstrip() for row in rows] == [key + ":" for key in keys]
    assert all(row[11] != " " for row in rows)


def test_commands_options_and_columns(inputs, library, tmp_path, capsys, monkeypatch):
    add(inputs, library)
    add(inputs, library, version="2")
    add(inputs, library, species="rat")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["export", "T1", "--library", str(library)]) == 1  # two species
    assert "--species" in capsys.readouterr().err
    options = ["export", "T1", "--species", "mouse", "--library", str(library)]
    assert cli.main(options + ["--version", "3"]) == 1
    assert "has no version 3" in capsys.readouterr().err
    assert cli.main(options + ["--version", "1"]) == 0  # no --output: the current folder
    aligned(capsys.readouterr().out, ["exported", "file", "license", "next"])
    assert (tmp_path / "mouse_T1_1.zip").is_file()

    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers())  # as 'brkraw tmpl'
    other = str(tmp_path / "other")
    for word, keys in [("imported", ["imported", "folder", "license", "next"]),
                       ("unchanged", ["unchanged", "folder", "license", "next"])]:
        args = parser.parse_args(["tmpl", "import", "mouse_T1_1.zip", "--library", other])
        assert args.func(args) == 0
        out = capsys.readouterr().out
        assert word in out
        aligned(out, keys)
    args = parser.parse_args(["tmpl", "export", "T1", "--output", "again.zip", "--library", other])
    assert args.func(args) == 0
    assert (tmp_path / "again.zip").is_file()


def test_a_contrast_of_ones_own_is_exported_imported_and_verified(inputs, tmp_path, library):
    source = tmp_path / "source"
    first = add(inputs, source, suffix="SORDINO")
    path = tmpl.export_template("T1", tmp_path, root=source)
    second = tmpl.import_template(path, root=library)
    assert second.metadata["suffix"] == "SORDINO"
    assert second.image_path.name == "tpl-T1_SORDINO.nii.gz"
    assert second.image_path.read_bytes() == first.image_path.read_bytes()
    assert tmpl.verify("T1", root=library) == []


@pytest.mark.parametrize("contrast", ["T2 w", "T2_w", "T2-w", "T2/w", "T2.w", "", "T2w\n", None, 7])
def test_import_refuses_a_contrast_that_is_no_name(exported, tmp_path, library, contrast):
    files = unpack(exported)
    relist(files, suffix=contrast)
    refused(pack(tmp_path / "bad.zip", files), library, "suffix")


ALL_FIELDS = {
    "resolution": "100um", "spatial_reference": "orig", "skull_stripped": True,
    "sources": ["bids:raw:a.nii"], "dataset_links": {"raw": "https://example.org/raw"},
}


def contents(folder: Path) -> dict:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def test_a_new_version_is_exported_and_installed_by_copy(inputs, library, tmp_path):
    source = tmp_path / "source"
    add(inputs, source)
    made = tmpl.new_version("T1", "2", root=source, **ALL_FIELDS)
    path = tmpl.export_template("T1", tmp_path, root=source)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        archive.extractall(tmp_path / "study")
    assert all(name == "package.json" or name.startswith(P) and name.count("/") == 1 for name in names)
    installed = tmpl.load_folder(tmp_path / "study" / "tpl-T1")
    assert installed.metadata == made.metadata and installed.version == "2"
    assert contents(installed.path) == contents(made.path)
    copy = tmpl.import_template(path, root=library)
    assert contents(copy.path) == contents(made.path)
    assert {key: copy.metadata[key] for key in ALL_FIELDS} == ALL_FIELDS


@pytest.mark.parametrize("action", ["import", "convert"])
def test_anat_layout_is_moved_with_every_field(inputs, library, tmp_path, capsys, action):
    source = tmp_path / "source"
    images = [{"name": "a", "file": inputs["image"], "license": "own"},
              {"name": "b", "file": inputs["image"]}]
    made = add(inputs, source, image=None, images=images, **ALL_FIELDS)
    files = anat_files(tmpl.export_template("T1", tmp_path, root=source))
    command = legacy_command(action, files, library, tmp_path)
    assert cli.main(command) == 0
    template = tmpl.load("T1", root=library)
    assert template.path == library / "mouse" / "T1" / "1" / "tpl-T1"
    old = {key: value for key, value in made.metadata.items() if key != "sha256"}
    assert {key: value for key, value in template.metadata.items() if key != "sha256"} == old
    new, first = contents(template.path), contents(made.path)
    for name in set(first) - {"template.yaml", "CHANGES", "template_description.json"}:
        assert new[name] == first[name]
    assert json.loads(new["template_description.json"]) == json.loads(first["template_description.json"])
    assert tmpl.verify("T1", root=library) == []
    if action == "convert":
        backup = template.path.parent / "old-format"
        assert {p.relative_to(backup).as_posix(): p.read_bytes() for p in files_in(backup)} == {
            name: data for name, data in files.items() if name != "package.json"}
    else:
        assert [p.name for p in template.path.parent.iterdir()] == ["tpl-T1"]
    before = snapshot(library)
    capsys.readouterr()
    assert cli.main(command) == 0
    assert snapshot(library) == before


def test_an_old_layout_is_refused_by_name_of_the_command(exported, library, tmp_path, capsys):
    legacy_command("convert", anat_files(exported), library, tmp_path)
    before = snapshot(library)
    for command in (["show", "T1"], ["list"], ["new-version", "T1", "--version", "2", "--license", "x"],
                    ["export", "T1", "--output", str(tmp_path)]):
        assert cli.main(command + ["--library", str(library)]) == 1
        assert "brkraw tmpl convert" in capsys.readouterr().err
    with pytest.raises(tmpl.TemplateError, match="brkraw tmpl convert"):
        tmpl.import_template(exported, root=library)
    assert snapshot(library) == before


@pytest.mark.parametrize("way", [
    "register", "new-version", "export", "import", "convert-flat", "convert-anat",
])
def test_every_way_to_disk_gives_one_flat_template_folder(inputs, library, tmp_path, way):
    source = tmp_path / "source"
    add(inputs, source, **ALL_FIELDS)
    if way == "register":
        folder = tmpl.load("T1", root=source).path
    elif way == "new-version":
        folder = tmpl.new_version("T1", "2", root=source, license="other").path
    else:
        path = tmpl.export_template("T1", tmp_path, root=source)
        if way == "export":
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
                archive.extractall(tmp_path / "study")
            assert "package.json" in names
            assert all(name.startswith(P) and name.count("/") == 1
                       for name in names if name != "package.json")
            (tmp_path / "study" / "package.json").unlink()
            folder = tmp_path / "study" / "tpl-T1"
        elif way == "import":
            folder = tmpl.import_template(path, root=library).path
        else:
            old = flat_files(path) if way == "convert-flat" else anat_files(path)
            assert cli.main(legacy_command("convert", old, library, tmp_path)) == 0
            folder = tmpl.load("T1", root=library).path
    assert folder.name == "tpl-T1"
    assert all(entry.is_file() for entry in folder.iterdir())
    assert not {"dataset_description.json", ".bidsignore", "package.json"} & set(contents(folder))
    # Conversion keeps the old files as a backup; no other way puts anything beside the folder.
    beside = CONVERTED if way.startswith("convert") else {"tpl-T1"}
    assert {entry.name for entry in folder.parent.iterdir()} == beside
