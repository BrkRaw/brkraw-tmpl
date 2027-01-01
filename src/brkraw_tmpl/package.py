"""One .zip file that moves one version of a template to another computer.

Format 3 holds the folder ``tpl-<name>/`` with every file directly in it and, beside it,
``package.json`` (format and brkraw-tmpl version, species, name, version, and sha256 and size
of every other file). Installing is a copy of the folder. Format 2 (the version folder as a
BIDS derivative dataset with ``tpl-<name>/anat/``) and format 1 (flat names, which can include
original paths) are still imported and moved to the present layout; ``brkraw tmpl convert``
does the same for a library. Flat files stay unchanged in a local ``old-format/`` folder.
Only known record fields of them enter the new folder. Absolute paths in that text prevent
export and trigger warnings. License, authors and references travel inside the files, as
registered. An import trusts nothing in the archive: every name, size and checksum is
compared and the content passes the checks of a registration.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import time
import uuid
import warnings
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import nibabel as nib
import yaml

from .checks import AtlasSource
from .errors import ERROR, WARNING, Finding, TemplateError
from .images import (
    LocalPathFinding, image_key, inspect_images, modality_count, named_images, portable,
)
from .library import (
    CHANGES,
    DESCRIPTION,
    FORMAT_VERSION,
    OLD_FORMAT,
    RECORD,
    PathLike,
    Template,
    _FILE_NAME,
    _LABEL,
    _check_image_text,
    _describe,
    _find,
    _name,
    _register,
    _seal,
    _sha256,
    _species,
    _template_folder,
    _version,
    _versions,
    _voxel_text,
    _write_changes,
    is_contrast,
    library_root,
    load,
    verify,
)

MANIFEST = "package.json"
FORMAT = "brkraw-tmpl template"
# Format 2 only: what a version folder held beside tpl-<name>/.
BIDSIGNORE = ".bidsignore"
BIDSIGNORE_TEXT = f"{RECORD}\n{MANIFEST}\n{OLD_FORMAT}/\n"
_MANIFEST_LIMIT = 1 << 20
_RECORD_LIMIT = 16 << 20
_BLOCK = 1 << 20
_DIGEST = re.compile(r"[0-9a-f]{64}")
_NO_VALUE = ("", "n/a", "none", "unknown")
# What reading a damaged record can raise, beside TemplateError.
_DAMAGED = (AttributeError, TypeError, KeyError, ValueError, RecursionError, yaml.YAMLError)
# The words looked for in a license text that plainly forbids passing on. The text is
# lowercased, and hyphens, underscores and line breaks count as one space. Finding none
# of them says nothing about what the license allows.
_FORBIDDING = tuple(
    re.compile(pattern)
    for pattern in (
        r"\bno (?:re ?)?(?:distribution|sharing)\b",
        r"\bnot for (?:re ?)?(?:distribution|sharing)\b",
        r"\b(?:do not|don't|must not|may not|shall not|should not|cannot|can not|not to|never) "
        r"(?:be )?(?:re ?distribut\w*|distribut\w*|share[ds]?\b|sharing\b|transferr?\w*|"
        r"cop(?:y|ied|ying)\b|pass(?:ed)? (?:it |this |them )?on\b)",
        r"\b(?:re ?)?(?:distribution|sharing) (?:is |are )?(?:strictly )?"
        r"(?:not (?:permitted|allowed)|prohibited|forbidden)\b",
        r"\b(?:internal|private|personal|in house) use only\b",
        r"\ball rights reserved\b",
        r"\bstrictly confidential\b",
        r"\bprohibited\b",
        r"\bnot permitted\b",
    )
)


def _license_findings(record: Dict[str, Any]) -> List[Finding]:
    findings = []
    check = "whoever passes this file on has to check the license first"
    text = str(record.get("license") or "").strip()
    plain = re.sub(r"[\s_-]+", " ", text.lower())
    if plain in _NO_VALUE:
        findings.append(Finding(WARNING, f"no license is recorded; {check}"))
    else:
        for pattern in _FORBIDDING:
            match = pattern.search(plain)
            if match:
                findings.append(
                    Finding(
                        WARNING,
                        f"the license text seems to forbid passing it on ({match.group(0)!r}); {check}",
                    )
                )
                break
    for key in ("authors", "references"):
        if not record.get(key):
            findings.append(Finding(WARNING, f"no {key} are recorded"))
    return findings


def _relative_file(name: Any, layout: int) -> bool:
    if not isinstance(name, str):
        return False
    if layout == 2:
        if name == BIDSIGNORE:
            return True
        name = re.sub(r"^tpl-[A-Za-z0-9]+/anat/", "", name)
    return bool(_FILE_NAME.fullmatch(name))


def _user_path(value: PathLike) -> Path:
    """The path with ``~`` expanded; an unknown user is refused in plain words."""
    try:
        return Path(value).expanduser()
    except RuntimeError:
        raise TemplateError(
            f"the path {str(value)!r} cannot be used: there is no home folder for the user named after '~'"
        ) from None


def _move_new(temporary: Path, target: Path) -> None:
    """Move to a target that must not exist, never replacing a file of somebody else."""
    refused = TemplateError(f"{target} exists already; give another file or folder")
    try:
        os.link(temporary, target)  # unlike a rename, never replaces a file
    except FileExistsError:
        raise refused from None
    except OSError:  # a file system without hard links
        try:  # take the name first: only one can create it
            os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            raise refused from None
        try:
            os.replace(temporary, target)
        except BaseException:
            target.unlink()  # only the empty file made above
            raise
    else:
        temporary.unlink()


@contextmanager
def _exporting(folder: Path) -> Iterator[None]:
    """Say in one way why the record in ``folder`` stops an export."""
    try:
        yield
    except TemplateError as exc:
        raise TemplateError(f"nothing was exported from {folder}: {exc}") from exc
    except _DAMAGED as exc:
        raise TemplateError(
            f"nothing was exported from {folder}: {RECORD} is damaged ({exc!r}); "
            "remove the entry and register again"
        ) from exc


def _export(
    name: str,
    target: PathLike,
    species: Optional[str],
    version: Any,
    root: Optional[PathLike],
) -> Tuple[Path, Template, List[Finding]]:
    from . import __version__

    root = None if root is None else _user_path(root)
    # The size is looked at before the record is read as YAML.
    base, kind = _find(name, species, root)
    versions = _versions(base / kind / name)
    wanted = versions[-1] if version is None else _version(version)
    if wanted in versions:  # else load() says which versions there are
        folder = base / kind / name / wanted / f"tpl-{name}"
        if (folder / RECORD).is_file():
            with _exporting(folder):
                _check_record_size((folder / RECORD).stat().st_size)
    with _exporting(base / kind / name):
        template = load(name, kind, version, root=root)
    label, number = _name(name), wanted
    identity = {"species": kind, "name": label, "version": number}
    with _exporting(template.path):
        raw = (template.path / RECORD).read_bytes()
        record = _check_record(raw, identity)
        recorded = record["sha256"]
        # Identify the field even when a sidecar edit also changed its checksum.
        _check_text(template.path, record)
        errors = [f.message for f in verify(name, kind, number, root=root) if f.level == ERROR]
    if errors:
        raise TemplateError(f"nothing was exported from {template.path}: " + "; ".join(errors))

    path = _user_path(target)
    if path.is_dir():
        path = path / f"{kind}_{label}_{number}.zip"
    if os.path.lexists(path):
        raise TemplateError(f"{path} exists already; give another file or folder")
    if not path.parent.is_dir():
        raise TemplateError(f"the folder {path.parent} does not exist; create it first")

    temporary = path.parent / f".tmp-{uuid.uuid4().hex}.zip"
    listed: Dict[str, Dict[str, Any]] = {}
    moment = time.localtime()[:6]

    def entry(filename: str) -> zipfile.ZipInfo:
        info = zipfile.ZipInfo(filename, date_time=moment)
        info.compress_type = zipfile.ZIP_STORED if filename.endswith(".gz") else zipfile.ZIP_DEFLATED
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        return info

    try:
        with zipfile.ZipFile(temporary, "x") as archive:
            for filename in sorted(recorded) + [RECORD]:
                digest, size = hashlib.sha256(), 0
                inside = f"tpl-{label}/{filename}"
                with (template.path / filename).open("rb") as source:
                    with archive.open(entry(inside), "w", force_zip64=True) as out:
                        for block in iter(lambda: source.read(_BLOCK), b""):
                            digest.update(block)
                            size += len(block)
                            out.write(block)
                expected = hashlib.sha256(raw).hexdigest() if filename == RECORD else recorded[filename]
                if digest.hexdigest() != expected:
                    raise TemplateError(f"nothing was exported: {filename} changed while it was read")
                if filename.endswith(".nii.gz"):
                    with _exporting(template.path):
                        _check_image_text(template.path / filename)
                listed[inside] = {"sha256": digest.hexdigest(), "size": size}
            manifest = {
                "format": FORMAT,
                "format_version": FORMAT_VERSION,
                "brkraw_tmpl_version": __version__,
                "species": kind,
                "name": label,
                "version": number,
                "files": listed,
            }
            portable(manifest, MANIFEST)
            data = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
            if len(data) > _MANIFEST_LIMIT:  # what the import refuses
                raise TemplateError(
                    f"nothing was exported from {template.path}: {MANIFEST} is too large "
                    f"({len(data)} bytes; at most {_MANIFEST_LIMIT}); the version has too many "
                    "files or too long file names"
                )
            archive.writestr(entry(MANIFEST), data)
        _move_new(temporary, path)
    finally:
        if os.path.lexists(temporary):
            temporary.unlink()  # only our own temporary file
    return path, template, _license_findings(record)


def export_template(
    name: str,
    target: PathLike,
    species: Optional[str] = None,
    version: Any = None,
    *,
    root: Optional[PathLike] = None,
) -> Path:
    """Write one version of a template to one .zip file and return its path.

    ``target`` is a file that does not exist yet, or a folder that gets
    ``<species>_<name>_<version>.zip``. The newest version unless one is named. A missing or
    changed file stops the export. Warns (``UserWarning``) about a missing license, a license
    text that seems to forbid passing on, and missing authors or references. Whoever passes the
    file on has to check the license first: the warnings only know a fixed list of words.
    """
    path, _, findings = _export(name, target, species, version, root)
    for finding in findings:
        warnings.warn(finding.message, UserWarning, stacklevel=2)
    return path


def _check_entries(infos: List[zipfile.ZipInfo]) -> Dict[str, zipfile.ZipInfo]:
    """The entries by name; every name that could leave or overwrite something is refused."""
    entries: Dict[str, zipfile.ZipInfo] = {}
    seen = set()
    for info in infos:
        name = info.orig_filename  # before zipfile changes anything
        why = None
        if "\\" in name:
            why = "holds a backslash"
        elif name.startswith("/"):
            why = "is an absolute path"
        elif re.match(r"[A-Za-z]:", name):
            why = "starts with a drive letter"
        elif ".." in name.split("/"):
            why = "holds '..'"
        elif stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG):
            why = "is a link or not a plain file"
        elif not re.fullmatch(r"(?:tpl-[A-Za-z0-9]+/(?:anat/)?)?[A-Za-z0-9][A-Za-z0-9._+-]*|\.bidsignore", name):
            why = "has an unexpected path (no folders outside the template layout)"
        elif name.lower() in seen:
            why = "is in it twice (upper and lower case do not count)"
        elif info.flag_bits & 0x1:
            why = "is encrypted"
        elif info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            why = "uses a compression that is not supported"
        if why:
            raise TemplateError(f"the entry {name!r} {why}")
        seen.add(name.lower())
        entries[name] = info
    return entries


def _once(pairs: List[Tuple[str, Any]], filename: str = MANIFEST) -> Dict[str, Any]:
    """A JSON object; a key named twice is refused instead of the last one winning."""
    found: Dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise TemplateError(f"{filename} names {key!r} twice")
        found[key] = value
    return found


def _comments(archive: zipfile.ZipFile) -> List[str]:
    """Include both the zip comment and the individual file comments."""
    raw = [archive.comment] + [info.comment for info in archive.infolist()]
    return [comment.decode("utf-8", errors="replace") for comment in raw if comment]


def _read_manifest(archive: zipfile.ZipFile, entries: Dict[str, zipfile.ZipInfo]) -> Dict[str, Any]:
    if MANIFEST not in entries:
        raise TemplateError(f"it has no {MANIFEST}; it is not an exported template")
    with archive.open(entries[MANIFEST]) as handle:
        raw = handle.read(_MANIFEST_LIMIT + 1)
    if len(raw) > _MANIFEST_LIMIT:
        raise TemplateError(f"{MANIFEST} is too large")
    try:
        manifest = json.loads(raw.decode("utf-8"), object_pairs_hook=_once)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise TemplateError(f"{MANIFEST} cannot be read ({exc})") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise TemplateError(f"{MANIFEST} is not that of an exported template")
    number = manifest.get("format_version")
    if type(number) is not int or number not in (1, 2, FORMAT_VERSION):
        raise TemplateError(
            f"it has the unknown format version {number!r}; this brkraw-tmpl reads version "
            f"1 to {FORMAT_VERSION}; update brkraw-tmpl"
        )
    for key, rule in (("species", _species), ("name", _name), ("version", _version)):
        value = manifest.get(key)
        if not isinstance(value, str) or rule(value) != value:
            raise TemplateError(f"{MANIFEST}: {key} {value!r} cannot be used")

    if number != 1:
        portable(manifest, MANIFEST)
        portable(_comments(archive), "the zip file", "comments")
    inner = {1: "", 2: f"tpl-{manifest['name']}/anat/"}.get(number, f"tpl-{manifest['name']}/")
    for name in entries:
        if number == FORMAT_VERSION:  # everything but the manifest is in the folder
            outside = name != MANIFEST and not (name.startswith(inner) and name.count("/") == 1)
        else:
            outside = "/" in name and (not inner or not name.startswith(inner))
        if outside:
            raise TemplateError(f"{name} is outside the template folder")
    listed = manifest.get("files")
    record_name = inner + RECORD if number == FORMAT_VERSION else RECORD
    if not isinstance(listed, dict) or record_name not in listed or MANIFEST in listed:
        raise TemplateError(f"{MANIFEST} does not list the files of a template")
    present = set(entries) - {MANIFEST}
    for name in sorted(set(listed) - present):
        raise TemplateError(f"{name} is listed but not in it")
    for name in sorted(present - set(listed)):
        raise TemplateError(f"{name} is in it but not listed")
    for name, item in listed.items():
        size = item.get("size") if isinstance(item, dict) else None
        digest = item.get("sha256") if isinstance(item, dict) else None
        if type(size) is not int or size < 0 or not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
            raise TemplateError(f"{MANIFEST}: {name} needs a size and a sha256")
        if entries[name].file_size != size:
            raise TemplateError(f"{name} has another size than listed")
    _check_record_size(listed[record_name]["size"])
    if number == FORMAT_VERSION:  # from here on, names are those of the folder
        manifest["files"] = {name[len(inner):]: item for name, item in listed.items()}
        for name in listed:
            entries[name[len(inner):]] = entries.pop(name)
    return manifest


def _copy_entry(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    listed: Dict[str, Any],
    write: Callable[[bytes], Any],
) -> None:
    """Pass one entry to ``write``, never more than its listed size, and compare it."""
    digest, left = hashlib.sha256(), listed["size"]
    with archive.open(info) as handle:
        while True:
            block = handle.read(min(_BLOCK, left + 1))
            if not block:
                break
            if len(block) > left:
                raise TemplateError(f"{info.filename} is larger than listed")
            left -= len(block)
            digest.update(block)
            write(block)
    if left:
        raise TemplateError(f"{info.filename} is shorter than listed")
    if digest.hexdigest() != listed["sha256"]:
        raise TemplateError(f"{info.filename} does not match its listed sha256")


def _check_record_size(size: int) -> None:
    if size > _RECORD_LIMIT:
        raise TemplateError(
            f"{RECORD} is too large ({size} bytes; at most {_RECORD_LIMIT}); "
            "shorten its texts, for example the references"
        )


class _RecordLoader(yaml.SafeLoader):
    """Reject a key that would hide earlier text in the stored record."""

    def construct_mapping(self, node: Any, deep: bool = False) -> Dict[Any, Any]:
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise TemplateError(f"{RECORD} names a field twice")
        return result


def _check_record(
    raw: bytes, identity: Dict[str, Any], listed: Optional[Dict[str, str]] = None,
    *, migration: Optional[List[Finding]] = None,
) -> Dict[str, Any]:
    """The one check of ``template.yaml``, for export and import alike.

    Its size, and every field this module reads. ``identity`` holds the species, name and
    version it must have; ``listed`` (at an import) the checksums ``package.json`` gives.
    """
    _check_record_size(len(raw))
    try:
        text = raw.decode("utf-8")
        record = yaml.load(text, Loader=_RecordLoader)
    except (UnicodeDecodeError, yaml.YAMLError, ValueError, RecursionError) as exc:
        raise TemplateError(f"{RECORD} cannot be read ({exc})") from exc

    def damaged(why: str) -> TemplateError:
        return TemplateError(f"{RECORD}: {why}")

    if not isinstance(record, dict):
        raise damaged("it is not a record of a template")
    for key in ("name", "species", "version"):
        if record.get(key) != identity[key]:
            raise damaged(f"{key} differs from that of the template")
    if not is_contrast(record.get("suffix")):
        raise damaged("the suffix (the contrast) must be letters and digits only")

    layout = identity.get("format_version", FORMAT_VERSION)
    if layout == FORMAT_VERSION and record.get("format_version") != FORMAT_VERSION:
        raise damaged(f"format_version must be {FORMAT_VERSION}")
    recorded = record.get("sha256")
    if (
        not isinstance(recorded, dict)
        or not all(_relative_file(n, layout) and n not in (RECORD, MANIFEST) for n in recorded)
        or len({n.lower() for n in recorded}) != len(recorded)
        or not all(isinstance(d, str) and _DIGEST.fullmatch(d) for d in recorded.values())
    ):
        raise damaged("sha256 must be a mapping of file name to checksum text")
    if listed is not None and recorded != listed:
        raise damaged(f"its sha256 checksums differ from the files listed in {MANIFEST}")

    images, mask, atlases = record.get("images"), record.get("mask"), record.get("atlases")
    if not isinstance(images, list) or not images:
        raise damaged("images must be a list of images, not empty")
    if not isinstance(atlases, dict):
        raise damaged("atlases must be a mapping of atlas name to image and labels")
    named = [("images", name) for name in images]
    if mask is not None:
        named.append(("mask", mask))
    lowered = set()
    for name, item in atlases.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9]+", name) or name.lower() in lowered:
            raise damaged(f"atlases: the atlas name {name!r} cannot be used")
        _name(name, "atlas name")
        lowered.add(name.lower())
        if not isinstance(item, dict) or set(item) != {"image", "labels"}:
            raise damaged(f"atlases: atlas {name} needs an image and labels")
        named += [(f"atlases: atlas {name}", item[key]) for key in ("image", "labels")]
    for field, filename in named:
        if not isinstance(filename, str) or filename not in recorded:
            raise damaged(f"{field} names the file {filename!r}, which is not in the list")
    _check_layout(record, layout)
    if layout != 1:
        portable(record, RECORD, migration=migration)
        # Comments do not survive YAML parsing but travel in the original bytes.
        portable(re.findall(r"(?<!\S)#.*", text), RECORD, "comments", migration=migration)
    return record


def _check_layout(record: Dict[str, Any], layout: int) -> None:
    """Require every dataset component even if both lists omit the same file."""
    prefix = "tpl-" + record["name"]
    legacy = layout == 1
    required = {DESCRIPTION, CHANGES}
    if layout < FORMAT_VERSION:
        required = {"dataset_description.json"}
    if layout == 2:
        prefix = f"{prefix}/anat/{prefix}"
        required.add(BIDSIGNORE)
    suffix = record["suffix"]
    items = record.get("underlays")
    if not legacy and "originals" in record:
        raise TemplateError("template.yaml must not contain original paths")
    if "underlays" in record or "default_image" in record:
        if legacy or not isinstance(items, list) or not items or not all(
            isinstance(item, dict) and is_contrast(item.get("contrast"))
            and isinstance(item.get("sha256"), str)
            and _DIGEST.fullmatch(item["sha256"]) for item in items
        ):
            raise TemplateError("template.yaml needs a list of underlays with source checksums")
        named_images([{k: v for k, v in item.items() if k != "sha256"} for item in items])
        if (record.get("default_image") != image_key(items[0]) or suffix != items[0].get("contrast")
                or [item["file"] for item in items] != record["images"]):
            raise TemplateError("template.yaml: images or default image disagree with the underlays")

    def volume(path: str, start: str, ending: str) -> None:
        if not re.fullmatch(start + rf"(?:_res-{_LABEL.pattern})?_" + ending + r"\.nii\.gz", path):
            raise TemplateError(f"template.yaml: unexpected image file {path!r}")
        if path in required:
            raise TemplateError(f"template.yaml uses {path!r} for more than one image")
        required.add(path)
        if not legacy:
            required.add(path[:-7] + ".json")

    for i, path in enumerate(record["images"]):
        ending = suffix
        if items:
            name, ending = items[i].get("name"), items[i]["contrast"]
            # A single image of its modality may have desc- from an earlier registration.
            if name and (modality_count(items, ending) > 1 or f"_desc-{name}_" in path):
                ending = f"desc-{name}_{ending}"
        volume(path, prefix, ending)
    if legacy:
        required.add(f"{prefix}_{suffix}.json")
    if record.get("mask"):
        volume(record["mask"], prefix, "desc-brain_mask")
    for name, atlas in record["atlases"].items():
        volume(atlas["image"], prefix + "_atlas-" + name, "dseg")
        if atlas["labels"] != atlas["image"][:-7] + ".tsv":
            raise TemplateError(f"atlas {name} needs a matching dseg.tsv")
        required.update((atlas["labels"], f"atlas-{name}_description.json"))
    actual = set(record["sha256"])
    if actual != required:
        raise TemplateError(f"template.yaml: missing or unexpected files: {sorted(actual ^ required)}")


def _read_sidecar(folder: Path, filename: str) -> Dict[str, Any]:
    """Read a JSON object without letting a duplicate key hide text."""
    data = json.loads((folder / filename).read_text(encoding="utf-8"),
                      object_pairs_hook=lambda pairs: _once(pairs, filename))
    if not isinstance(data, dict):
        raise TemplateError(f"{filename} must contain a JSON object")
    return data


def _check_text(
    folder: Path, record: Dict[str, Any], *, migration: Optional[List[Finding]] = None,
) -> None:
    """Check portable text and the source digests shared by record and sidecars."""
    sources = {item["file"][:-7] + ".json": item["sha256"] for item in record.get("underlays", [])}
    for filename in record["sha256"]:
        path = folder / filename
        if not path.is_file():
            raise TemplateError(f"{filename} is missing")
        if filename == BIDSIGNORE and path.read_bytes() != BIDSIGNORE_TEXT.encode("utf-8"):
            raise TemplateError(f"{BIDSIGNORE} must name only what is not BIDS")
        if filename == CHANGES:
            portable(path.read_text(encoding="utf-8"), filename, "text", migration=migration)
        if filename.endswith(".json"):
            data = _read_sidecar(folder, filename)
            portable(data, filename, migration=migration)
            digest = data.get("SourceSHA256")
            image_file = Path(filename).name.startswith("tpl-")
            if image_file and not (isinstance(digest, str) and _DIGEST.fullmatch(digest)):
                raise TemplateError(f"{filename} needs the source sha256")
            if filename in sources and digest != sources[filename]:
                raise TemplateError(f"{filename} has a different source sha256 from {RECORD}")
        elif filename.endswith(".tsv"):
            with path.open(encoding="utf-8") as table:
                columns = table.readline().rstrip("\n").split("\t")
                portable(columns, filename, "label columns", migration=migration)
                for row, line in enumerate(table, 2):
                    for i, cell in enumerate(line.rstrip("\n").split("\t")):
                        column = columns[i] if i < len(columns) else str(i + 1)
                        portable(cell, filename, f"labels.{column} on line {row}", migration=migration)


def _check_content(folder: Path, record: Dict[str, Any]) -> List[Finding]:
    """The checks of a registration on the unpacked files; returns the warnings."""
    mask = record.get("mask")
    try:
        inspection = inspect_images(
            [folder / name for name in record["images"]],
            None if mask is None else folder / mask,
            [
                AtlasSource(name, folder / item["image"], folder / item["labels"])
                for name, item in record["atlases"].items()
            ],
            [image_key(item) for item in record.get("underlays", [])],
        )
    except TemplateError:
        raise
    except Exception as exc:  # a damaged table or image raises many types
        raise TemplateError(f"its content cannot be read ({exc})") from exc
    if inspection.failed:
        errors = "; ".join(f.message for f in inspection.findings if f.level == ERROR)
        raise TemplateError(f"its content does not pass the checks of a registration: {errors}")
    return inspection.findings


def _is_there(root: Optional[PathLike], manifest: Dict[str, Any], record: bytes) -> bool:
    """Whether the library holds this version, undamaged and with the same record.

    A version of the same name that is anything else is refused.
    """
    species, name, version = manifest["species"], manifest["name"], manifest["version"]
    base = library_root(root) / species
    if base.is_dir():
        for other in base.iterdir():
            if other.name.lower() == name.lower() and other.name != name:
                raise TemplateError(
                    f"{species}/{other.name} is registered and differs from {name!r} only in case; "
                    f"move yours away with 'brkraw tmpl remove {other.name} --species {species}', "
                    "then import again"
                )
    entry = base / name
    for existing in _versions(entry):
        if existing.lower() != version.lower():
            continue
        which = f"{name} --species {species} --version {existing}"
        folder = _template_folder(entry / existing, name)
        try:
            found = [f.message for f in verify(name, species, existing, root=root)]
        except OSError:
            raise
        except Exception as exc:  # a damaged record raises many types
            found = [f"its {RECORD} cannot be read ({exc})"]
        if found:
            raise TemplateError(
                f"{species}/{name} already has version {existing}, but yours is damaged or has extra "
                f"files: {'; '.join(found)}. 'brkraw tmpl show {which} --verify' shows them. Repair "
                f"it, or move it to the trash with 'brkraw tmpl remove {which}', then import again"
            )
        # The record names the checksum of every file, and verify has compared them.
        if existing == version and (folder / RECORD).read_bytes() == record:
            return True
        raise TemplateError(
            f"{species}/{name} already has version {existing} with other content. To take the "
            f"content of the file, move yours to the trash with 'brkraw tmpl remove {which}', then "
            "import again; or keep yours and ask for an export under a new version"
        )
    if os.path.lexists(entry / version):
        raise TemplateError(f"{entry / version} exists but is no complete version; move it away first")
    return False


@contextmanager
def _staging_folder(root: Optional[PathLike], species: str) -> Iterator[Path]:
    """A new temporary name in the library, on the file system of the species folder.

    At the top of the library when possible, so that an import that writes nothing leaves
    the species folder untouched.
    """
    top = library_root(root)
    created = not top.exists()
    top.mkdir(parents=True, exist_ok=True)
    base = top / species
    parent = base if base.is_dir() and base.stat().st_dev != top.stat().st_dev else top
    staging = parent / f".tmp-{uuid.uuid4().hex}"
    try:
        yield staging
    finally:
        if os.path.lexists(staging):
            shutil.rmtree(staging, ignore_errors=True)
        if created and not (top / species).exists():
            try:
                top.rmdir()
            except OSError:
                pass  # another registration may have used the folder


class _OldFilesFinding(Finding):
    """Tell the user where to find the private files after migration."""

    def __init__(self) -> None:
        super().__init__(WARNING, f"kept the old files unchanged in {OLD_FORMAT}/ of the version "
                                  "folder in the library. Export skips this folder.")


# A converted version waits beside the flat one until the two renames are done.
_CONVERTED = ".convert-"


def _move_from_anat(folder: Path, record: Dict[str, Any], target: Path, date: str) -> None:
    """Write the present layout of a format 2 version; images and tables stay byte for byte."""
    target.mkdir(parents=True)
    for filename in record["sha256"]:
        if filename not in ("dataset_description.json", BIDSIGNORE):
            shutil.copyfile(folder / filename, target / Path(filename).name)
    moved = dict(record, images=[Path(name).name for name in record["images"]])
    if record.get("mask"):
        moved["mask"] = Path(record["mask"]).name
    moved["atlases"] = {
        atlas: {key: Path(name).name for key, name in item.items()}
        for atlas, item in record["atlases"].items()
    }
    if record.get("underlays"):
        moved["underlays"] = [dict(item, file=Path(item["file"]).name) for item in record["underlays"]]
    first = moved["images"][0]
    resolution = _read_sidecar(target, first[:-7] + ".json").get("Resolution")
    _describe(target, moved, resolution or _voxel_text(nib.load(str(target / first)).affine))
    _write_changes(target, moved["version"], "Moved to the folder layout; same images.", date)
    _seal(target, moved)


def _upgrade(folder: Path, record: Dict[str, Any], layout: int, date: str) -> List[Finding]:
    """Build and verify the new folder, then put the old one into its ``old-format/``."""
    staging = folder.parent / (_CONVERTED + folder.name)
    findings: List[Finding] = []
    if "originals" in record:
        findings.append(Finding(WARNING, "removed the originals mapping from the new record"))
    if folder.is_symlink():
        raise TemplateError(f"{folder} is a link; the old version was left alone")
    if os.path.lexists(staging):
        # convert() takes a folder with old files first, so this one holds only copies.
        shutil.rmtree(staging)
    for name, digest in record["sha256"].items():
        path = folder / name
        if path.is_symlink() or not path.is_file() or _sha256(path) != digest:
            raise TemplateError(f"{path} is missing or has changed; conversion stopped")
    inside = f"tpl-{record['name']}"
    work = folder.parent / f".tmp-{uuid.uuid4().hex}"
    try:
        if layout == 1:
            fields = ("strain", "age", "weight", "sex", "source", "license", "authors", "references")
            result = _register(
                name=record["name"], species=record["species"], version=record["version"],
                suffix=record["suffix"], metadata={key: record.get(key) for key in fields},
                legacy=True, date=date, root=work,
                image=[folder / name for name in record["images"]],
                mask=folder / record["mask"] if record.get("mask") else None,
                atlases=[AtlasSource(name, folder / item["image"], folder / item["labels"])
                         for name, item in record["atlases"].items()],
            )
            findings.extend(result.findings)
            os.rename(result.path.parent, staging)
        else:
            _move_from_anat(folder, record, work / inside, date)
            os.rename(work, staging)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    target = staging / inside
    identity = {key: record[key] for key in ("name", "species", "version")}
    converted = _check_record((target / RECORD).read_bytes(), identity, migration=findings)
    for name, digest in converted["sha256"].items():
        if _sha256(target / name) != digest:
            raise TemplateError(f"{name} changed during conversion")
        if name.endswith(".nii.gz"):
            _check_image_text(target / name)
    _check_text(target, converted, migration=findings)
    # The whole folder moves at once, so every old file stays as it was.
    os.rename(folder, staging / OLD_FORMAT)
    os.rename(staging, folder)
    return findings


def convert(root: Optional[PathLike] = None, *, report: Callable[[str], None] = warnings.warn) -> int:
    """Move all versions of an older layout, reporting failures after the last version."""
    base = library_root(root)
    count = 0
    failures = []
    # A version stopped between its two renames is found by its waiting folder.
    folders = {path.parent / path.name.removeprefix(_CONVERTED) for path in base.glob("*/*/*")}
    for folder in sorted(folders):
        species, name, version = folder.relative_to(base).parts
        if any(part.startswith(".") for part in (species, name, version)):
            continue
        label = f"{species}/{name} version {version}"
        try:
            staging = folder.parent / (_CONVERTED + version)
            if os.path.lexists(staging / OLD_FORMAT):
                if os.path.lexists(folder):
                    raise TemplateError(f"{folder} exists; the converted version waits in {staging}")
                os.rename(staging, folder)
                findings = []
                identity = {"species": species, "name": name, "version": version}
                target = folder / f"tpl-{name}"
                record = _check_record((target / RECORD).read_bytes(), identity, migration=findings)
                _check_text(target, record, migration=findings)
            else:
                old = folder / RECORD
                if not old.is_file():
                    continue
                layout = 2 if (folder / f"tpl-{name}" / "anat").is_dir() else 1
                identity = {"species": _species(species), "name": _name(name),
                            "version": _version(version), "format_version": layout}
                _check_record_size(old.stat().st_size)
                date = time.strftime("%Y-%m-%d", time.localtime(old.stat().st_mtime))
                # Local paths in texts that are in the library already are reported, not refused.
                checked = _check_record(old.read_bytes(), identity, migration=[])
                findings = _upgrade(folder, checked, layout, date)
        except Exception as exc:  # a damaged record, image or table must not stop later versions
            failures.append(f"{label}: {exc}")
            continue
        for finding in findings:
            report(f"{label}: {finding}")
        report(f"{label}: {_OldFilesFinding()}")
        count += 1
    if failures:
        raise TemplateError(f"converted {count} template versions; could not convert " + "; ".join(failures))
    return count


def _unpack(
    archive: zipfile.ZipFile,
    entries: Dict[str, zipfile.ZipInfo],
    manifest: Dict[str, Any],
    record: Dict[str, Any],
    staging: Path,
) -> List[Finding]:
    """Write the files to ``<staging>/<version>/tpl-<name>/`` and check their content."""
    listed = manifest["files"]
    needed = sum(item["size"] for item in listed.values())
    free = shutil.disk_usage(staging.parent).free
    if needed > free:
        raise TemplateError(f"it needs {needed} bytes, but only {free} are free in {staging.parent}")
    version = staging / manifest["version"]
    layout = manifest["format_version"]
    folder = version / f"tpl-{manifest['name']}" if layout == FORMAT_VERSION else version
    folder.mkdir(parents=True)
    for filename in sorted(listed):
        (folder / filename).parent.mkdir(parents=True, exist_ok=True)
        with (folder / filename).open("xb") as out:
            _copy_entry(archive, entries[filename], listed[filename], out.write)
        if layout != 1 and filename.endswith(".nii.gz"):
            _check_image_text(folder / filename)
    # The date of the record in the file, so that the same file gives the same CHANGES.
    date = "%04d-%02d-%02d" % entries[RECORD].date_time[:3]
    if layout == 1:
        return _upgrade(version, record, layout, date)
    _check_text(folder, record)
    findings = _check_content(folder, record)
    if layout == 2:
        findings.extend(_upgrade(version, record, layout, date))
        shutil.rmtree(version / OLD_FORMAT)  # only the copy just unpacked; all of it is carried over
    return findings


def _place(staging: Path, root: Optional[PathLike], manifest: Dict[str, Any]) -> None:
    """Move the unpacked version into the library in one step."""
    base = library_root(root) / manifest["species"]
    entry = base / manifest["name"]
    new_species = not base.is_dir()
    base.mkdir(exist_ok=True)
    try:
        if entry.exists():
            os.rename(staging / manifest["version"], entry / manifest["version"])
        else:
            os.rename(staging, entry)
    except BaseException:
        if new_species:
            try:
                base.rmdir()  # only when empty
            except OSError:
                pass
        raise


def _import(source: PathLike, root: Optional[PathLike]) -> Tuple[Template, bool]:
    """The template, and whether it was written (false: it was there already)."""
    path = _user_path(source)
    root = None if root is None else _user_path(root)
    if not path.is_file():
        raise TemplateError(f"{path}: no such file")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = _check_entries(archive.infolist())
            manifest = _read_manifest(archive, entries)
            listed = manifest["files"]
            raw = bytearray()
            # Everything is compared before the first write.
            for filename in sorted(listed):
                keep = raw.extend if filename == RECORD else len
                _copy_entry(archive, entries[filename], listed[filename], keep)
            hashes = {n: item["sha256"] for n, item in listed.items() if n != RECORD}
            record = _check_record(bytes(raw), manifest, hashes)
            # The content is checked before the library is looked at, on every import.
            with _staging_folder(root, manifest["species"]) as staging:
                findings = _unpack(archive, entries, manifest, record, staging)
                dataset = staging / manifest["version"]
                made = dataset / f"tpl-{manifest['name']}" / RECORD
                written = not _is_there(root, manifest, made.read_bytes())
                if written:
                    _place(staging, root, manifest)
                    if manifest["format_version"] == 1:
                        findings.append(_OldFilesFinding())
    except TemplateError as exc:
        raise TemplateError(f"nothing was imported from {path}: {exc}") from exc
    except OSError:
        raise
    except Exception as exc:  # zipfile and zlib raise many types for a damaged file
        raise TemplateError(
            f"nothing was imported from {path}: it is not a readable zip file ({exc})"
        ) from exc
    template = load(manifest["name"], manifest["species"], manifest["version"], root=root)
    template.findings = findings
    return template, written


def import_template(source: PathLike, *, root: Optional[PathLike] = None) -> Template:
    """Add the template of an exported file to the library and return it.

    Everything is checked before anything appears in the library. When the version is there
    already with the same content, nothing is written and a ``UserWarning`` says so; with
    other content the import is refused. Format 1 files stay in old-format/ without opening
    any original paths. A UserWarning gives their location and warnings name fields in the
    new dataset containing absolute local paths.
    """
    template, written = _import(source, root)
    for finding in template.findings:
        if isinstance(finding, (LocalPathFinding, _OldFilesFinding)):
            warnings.warn(finding.message, UserWarning, stacklevel=2)
    if not written:
        warnings.warn(
            f"{template.species}/{template.name} version {template.version} is already there with "
            "the same content; nothing was written",
            UserWarning,
            stacklevel=2,
        )
    return template
