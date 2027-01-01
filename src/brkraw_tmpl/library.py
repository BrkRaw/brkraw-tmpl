"""The template library on disk.

Layout: ``<root>/<species>/<name>/<version>/tpl-<name>/``. The folder ``tpl-<name>/`` is one
finished template with every file directly in it, as TemplateFlow has it: ``template.yaml``
(the record of brkraw-tmpl: format version, name, species, version and the SHA-256 of every
other file), ``template_description.json``, ``atlas-<atlas>_description.json``, ``CHANGES``
and the image, mask, label, table and sidecar files ``tpl-<name>_...``. Nothing the template
needs lies outside it, so a copy of the folder installs it anywhere; :func:`load_folder` reads
such a copy. All recorded paths are file names in the folder. The version stands in
``template.yaml`` and in no name inside the folder; the library keeps versions apart one level
above. Species and version stay outside the BIDS names so that different species can reuse a
label without adding nonstandard entities to file names.
The description files stand inside ``tpl-<name>/``, although the BIDS text puts them one level
above. A study that holds such folders in ``sourcedata/atlases/`` passes the BIDS validator without
an error (measured 2026-12-31, bids-validator-deno); a dataset of ``tpl-*`` folders alone does not.
An underlay gets ``desc-<name>`` before the contrast only when the template holds two or more
of that contrast (modality), so that their file names differ; a single one has none. Templates
registered with ``desc-`` on a single image keep it. A resolution label given at registration is
``res-<label>`` on every image, mask and label file of a template with one grid. The names
follow BIDS 1.11.2. For each, the section of
the specification text (a file under ``src/``) and the rule of its schema (bidsschematools 2.0.1) are given:

* ``tpl-<name>``: ``derivatives/atlas.md``, "Templates and atlases" > "Derived templates";
  ``appendices/entities.md`` (``tpl``); ``objects.entities.template``,
  ``rules.directories.derivative.template``.
* entity order ``tpl``, ``atlas``, ``res``, ``desc``: ``derivatives/atlas.md``, "Derived
  templates" (``tpl-<label>[_cohort-<label>][_<entities>]_<suffix>``);
  ``appendices/entities.md`` (``tpl``, ``atlas``, ``res``, ``desc``); ``rules.entities``.
* ``tpl-<name>[_res-<label>]_<suffix>.nii.gz`` and ``.json``: ``derivatives/atlas.md``, "Derived
  templates"; ``rules.files.deriv.imaging`` (volumetric images with ``template``);
  ``Resolution`` in the JSON whenever ``res-`` is used (``appendices/entities.md``, ``res``;
  ``objects.entities.resolution``).
* ``tpl-<name>[_res-<n>]_desc-brain_mask.nii.gz``: ``derivatives/imaging.md``, "Masks";
  ``rules.files.deriv.imaging.anat_mask_atlas``.
* ``tpl-<name>_atlas-<atlas>[_res-<n>]_dseg.nii.gz``: ``derivatives/imaging.md``,
  "Segmentations" > "Discrete Segmentations";
  ``rules.files.deriv.imaging.anat_discrete_segmentation_atlas``.
* the ``.tsv`` beside it: ``derivatives/imaging.md``, "Common image-derived labels" (columns);
  ``rules.tabular_data.derivatives.common_derivatives.SegmentationLookup``.
* ``atlas-<atlas>_description.json``: ``derivatives/atlas.md``, "Derived atlases" >
  "Atlas identification and metadata"; ``rules.files.deriv.atlas.atlas_description`` and
  ``rules.json.atlas`` (``AtlasName``, ``License``).
* ``template_description.json``: the file of that name in TemplateFlow folders (``Name``,
  ``Species``, ``Resolution``, ``Authors``, ``License``).

The contrast (the last part of the image name) is one of
the BIDS suffixes in ``SUFFIXES`` or a name of one's own in letters and digits (for example
``SORDINO``), which BIDS does not know.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import re
import shutil
import uuid
import warnings
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np
import yaml

from .checks import Inspection, Volume, atlas_source, resample_nearest, voxel_sizes
from .errors import ERROR, WARNING, CheckError, Finding, TemplateError
from .images import (
    check_bids_fields, image_key, inspect_images, modality_count, name_the_modality, named_images,
    portable,
)
from .labels import Label, format_tsv, read_labels

BIDS_VERSION = "1.11.2"
RECORD = "template.yaml"
DESCRIPTION = "template_description.json"
CHANGES = "CHANGES"
OLD_FORMAT = "old-format"
# The format of template.yaml and of an exported package.
FORMAT_VERSION = 3
TRASH = ".trash"
SUFFIXES = (
    "T1w", "T2w", "T2starw", "PDw", "PD", "PDT2", "T2star", "FLAIR", "FLASH", "inplaneT1",
    "inplaneT2", "angio", "T1map", "T2map", "T2starmap", "R1map", "R2map", "R2starmap",
    "PDmap", "MTRmap", "MTsat", "UNIT1", "bold", "cbv", "sbref", "dwi", "FA", "ADC", "S0map",
    "epi", "pet", "asl",
)
_RESERVED = {"con", "prn", "aux", "nul"} | {f"{p}{n}" for p in ("com", "lpt") for n in range(10)}
_LABEL = re.compile(r"[A-Za-z0-9]+")  # a BIDS entity label
_SPECIES = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]*")
_VERSION = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._+-]*[A-Za-z0-9+_-])?")

PathLike = Union[str, Path]


def library_root(root: Optional[PathLike] = None) -> Path:
    """The given library folder, or ``templates`` in the brkraw config folder.

    The config folder is the one brkraw uses (``BRKRAW_CONFIG_HOME``, else ``~/.brkraw``).
    """
    if root is not None:
        return Path(root).expanduser()
    from brkraw.core.config import resolve_root

    return resolve_root() / "templates"


def _safe(value: Any, pattern: "re.Pattern[str]", what: str, rule: str) -> str:
    text = str(value)
    if not pattern.fullmatch(text) or text.split(".")[0].lower() in _RESERVED:
        raise TemplateError(f"{what} {text!r} cannot be used; use {rule} and no Windows device name")
    return text


def _name(value: Any, what: str = "template name") -> str:
    return _safe(value, _LABEL, what, "letters and digits only (a BIDS label)")


def _species(value: Any) -> str:
    return _safe(value, _SPECIES, "species", "letters, digits, - and _ (for example mouse)").lower()


def _version(value: Any) -> str:
    if isinstance(value, float):
        raise TemplateError(f"version {value!r} is a number with a point; put it in quotes")
    return _safe(value, _VERSION, "version", "letters, digits, . + - _ (not ending in a point)")


def is_contrast(value: Any) -> bool:
    """Whether a text can be the contrast: a BIDS suffix or another name in letters and digits."""
    return isinstance(value, str) and bool(_LABEL.fullmatch(value))


def _contrast(value: Any) -> str:
    # A YAML file may hold a number or a truth value here; only the number is a name.
    text = str(value) if isinstance(value, int) and not isinstance(value, bool) else value
    if not is_contrast(text):
        raise TemplateError(f"contrast {value!r} cannot be used; use letters and digits only")
    return text


def _version_key(version: str):
    parts = re.split(r"(\d+)", version)
    return [(1, int(part), "") if part.isdigit() else (0, 0, part) for part in parts if part]


def _versions(folder: Path) -> List[str]:
    if not folder.is_dir():
        return []
    # A record beside tpl-<name>/ is an older layout, which convert() moves. A record that
    # is a link to absent content still names a version.
    found = [p.name for p in folder.iterdir()
             if not p.name.startswith(".")
             and any(os.path.lexists(at / RECORD) for at in (p / f"tpl-{folder.name}", p))]
    return sorted(found, key=_version_key)


def _template_folder(version_folder: Path, name: str) -> Path:
    """The ``tpl-<name>/`` folder of a library version; an older layout is refused."""
    folder = version_folder / f"tpl-{name}"
    if not (folder / RECORD).is_file() and (version_folder / RECORD).is_file():
        raise TemplateError(
            f"{version_folder} has an older layout; nothing was changed. Run 'brkraw tmpl convert' "
            "(with the same --library) to move it"
        )
    return folder


@dataclass
class Atlas:
    """A registered atlas; the image and the table are read on first use."""

    name: str
    image_path: Path
    labels_path: Path
    mask_path: Optional[Path] = None
    _image: Any = field(default=None, repr=False)
    _labels: Optional[List[Label]] = field(default=None, repr=False)

    @property
    def image(self) -> Any:
        if self._image is None:
            self._image = nib.load(str(self.image_path))
        return self._image

    @property
    def labels(self) -> List[Label]:
        if self._labels is None:
            self._labels = read_labels(self.labels_path)
        return self._labels


@dataclass
class Template:
    """One version of a registered template.

    ``metadata`` is the content of ``template.yaml``; ``findings`` holds the warnings of the
    registration that returned this object (empty after :func:`load`).
    """

    name: str
    species: str
    version: str
    path: Path
    metadata: Dict[str, Any]
    findings: List[Finding] = field(default_factory=list)
    _image: Any = field(default=None, repr=False)
    _mask: Any = field(default=None, repr=False)
    _atlases: Optional[Dict[str, Atlas]] = field(default=None, repr=False)

    @property
    def image_paths(self) -> List[Path]:
        return [self.path / name for name in self.metadata["images"]]

    @property
    def image_names(self) -> List[str]:
        """What the selectable underlays are chosen by (name, else modality), default first."""
        return [image_key(item) for item in self.metadata.get("underlays", [])]

    @property
    def image_path(self) -> Path:
        return self.image_paths[0]

    @property
    def mask_path(self) -> Optional[Path]:
        name = self.metadata.get("mask")
        return self.path / name if name else None

    @property
    def image(self) -> Any:
        if self._image is None:
            self._image = nib.load(str(self.image_path))
        return self._image

    @property
    def mask(self) -> Any:
        if self._mask is None and self.mask_path is not None:
            self._mask = nib.load(str(self.mask_path))
        return self._mask

    @property
    def atlases(self) -> Dict[str, Atlas]:
        if self._atlases is None:
            self._atlases = {
                name: Atlas(name, self.path / item["image"], self.path / item["labels"], self.mask_path)
                for name, item in self.metadata.get("atlases", {}).items()
            }
        return self._atlases

    @property
    def paths(self) -> Dict[str, Path]:
        """Every recorded file of this version by file name, and the record itself."""
        files = {name: self.path / name for name in self.metadata.get("sha256", {})}
        files[RECORD] = self.path / RECORD
        return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, content: Dict[str, Any]) -> None:
    content = {key: value for key, value in content.items() if value not in (None, [], "")}
    path.write_text(json.dumps(content, indent=2, default=str) + "\n", encoding="utf-8")


def _voxel_text(affine: np.ndarray) -> str:
    return " x ".join(f"{size:g}" for size in voxel_sizes(affine)) + " mm"


def _sidecar(
    info: Dict[str, Any], metadata: Dict[str, Any], digest: str, resolution: Any, image: bool,
) -> Dict[str, Any]:
    """The .json of an image, mask or label file; ``info`` may hold values of its own."""
    def chosen(key: str) -> Any:
        own = info.get(key)
        return metadata.get(key) if own is None else own

    return {
        "SpatialReference": chosen("spatial_reference"),
        "SkullStripped": chosen("skull_stripped") if image else None,
        "Sources": chosen("sources"),
        "Authors": metadata.get("authors"), "License": info.get("license"),
        "ReferencesAndLinks": info.get("references"), "Source": info.get("source"),
        "SourceSHA256": digest,
        "Resolution": resolution,
    }


def _describe(folder: Path, record: Dict[str, Any], resolution: Any) -> None:
    """Write ``template_description.json``."""
    _write_json(folder / DESCRIPTION, {
        "Name": record["name"], "Species": record["species"], "Resolution": resolution,
        "Authors": record.get("authors"), "License": record.get("license"),
        "ReferencesAndLinks": record.get("references"),
        "DatasetLinks": record.get("dataset_links"),
    })


def _describe_atlas(folder: Path, record: Dict[str, Any], atlas: str) -> None:
    _write_json(folder / f"atlas-{atlas}_description.json", {
        "AtlasName": atlas, "License": record.get("license") or "n/a",
        "Authors": record.get("authors"), "ReferencesAndLinks": record.get("references"),
    })


def _write_changes(
    folder: Path, version: str, line: str, date: Optional[str] = None, previous: str = "",
) -> None:
    """Write ``CHANGES``: what each version changed, the newest first."""
    text = f"{version} {date or datetime.now().strftime('%Y-%m-%d')}\n  - {line}\n"
    if previous:
        text += "\n" + previous
    (folder / CHANGES).write_text(text, encoding="utf-8")


def _seal(folder: Path, record: Dict[str, Any]) -> None:
    """Record the checksum of every other file of the folder and write ``template.yaml``."""
    record = {"format_version": FORMAT_VERSION, **{
        key: value for key, value in record.items() if key not in ("format_version", "sha256")
    }}
    record["sha256"] = {path.name: _sha256(path) for path in sorted(folder.iterdir())
                        if path.name != RECORD}
    (folder / RECORD).write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


def _header_fields(header: Any) -> List[str]:
    """List nonempty text fields, including bytes after embedded nulls."""
    return [
        key for key in header.keys()
        if key != "magic" and header[key].dtype.kind == "S" and header[key].tobytes().strip(b"\0")
    ]


def _read_header(stream: BinaryIO) -> Tuple[Any, int]:
    """Read the original scaling and byte order before nibabel loads voxels."""
    start = stream.read(4)
    for kind in (nib.Nifti1Header, nib.Nifti2Header):
        size = kind.template_dtype.itemsize
        if start in (size.to_bytes(4, "little"), size.to_bytes(4, "big")):
            header = kind(start + stream.read(size - 4), check=False)
            offset = header.get_data_offset()
            if offset >= size + 4:
                return header, offset
    raise TemplateError("cannot read the NIfTI header or image offset")


def _read_layer(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read a stored mask or atlas in one pass, including the gzip trailer."""
    try:
        with gzip.open(path, "rb") as stream:
            header, _ = _read_header(stream)
            values = header.data_from_fileobj(stream)
            # Reading exactly the array can leave gzip's end-of-stream check pending.
            stream.read(1)
            return values, header.get_best_affine()
    except FileNotFoundError as exc:
        raise TemplateError(f"{path.name} is missing") from exc
    except Exception as exc:  # nibabel, gzip and zlib raise different errors
        raise TemplateError(f"{path.name} cannot be read ({exc})") from exc


def _check_image_text(path: Path) -> None:
    """Check stored header text without reading the voxel array."""
    with path.open("rb") as raw:
        prefix = raw.read(4)
        if len(prefix) != 4 or not prefix.startswith(b"\x1f\x8b") or prefix[3] & 0x1c:
            raise TemplateError(f"{path.name}: expected gzip without extra fields, name or comment")
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw, mode="rb") as stream:
            header, offset = _read_header(stream)
            if _header_fields(header):
                raise TemplateError(f"{path.name}: clear NIfTI text fields to avoid sharing local paths")
            # Format 2 writers omit extensions, which may also hold binary metadata.
            if offset != stream.tell() + 4 or stream.read(4) != bytes(4):
                raise TemplateError(f"{path.name}: remove NIfTI extensions before sharing")


def _copy_image(source: Path, target: Path) -> None:
    """Clear text and extensions, streaming the original unscaled voxels."""
    with source.open("rb") as handle:
        prefix = handle.read(4)
    compressed = prefix.startswith(b"\x1f\x8b")
    with (gzip.open(source, "rb") if compressed else source.open("rb")) as stream:
        header, offset = _read_header(stream)
        fields = _header_fields(header)
        start = stream.tell() + 4
        extended = offset != start or stream.read(4) != bytes(4)
        if compressed and not (prefix[3] & 0x1c or fields or extended):
            shutil.copyfile(source, target)
            return
        for key in fields:
            header[key] = b""
        header.set_data_offset(start)
        stream.seek(offset)
        with target.open("wb") as encoded:
            with gzip.GzipFile(filename="", fileobj=encoded, mode="wb", mtime=0) as out:
                out.write(header.binaryblock)
                out.write(bytes(4))
                shutil.copyfileobj(stream, out)


def _write_labels_image(volume: Volume, target: Path) -> None:
    image = volume.image
    proxy = image.dataobj
    unscaled = getattr(proxy, "slope", 1) in (None, 1) and getattr(proxy, "inter", 0) in (None, 0)
    if image.get_data_dtype().kind in "iu" and unscaled and image.ndim == 3:
        _copy_image(volume.path, target)
        return
    dtype = np.int16 if volume.data.max() <= np.iinfo(np.int16).max else np.int32
    header = image.header.copy()
    for key in _header_fields(header):
        header[key] = b""
    header.extensions.clear()
    header.set_data_dtype(dtype)
    header.set_slope_inter(1, 0)
    nib.save(type(image)(volume.data.astype(dtype), image.affine, header), str(target))


def _check_bids_inputs(metadata: Dict[str, Any], items: List[Dict[str, Any]]) -> None:
    """Check the resolution label and the BIDS fields of the template and of each image."""
    label = metadata.get("resolution")
    if label is not None:
        text = str(label) if isinstance(label, int) and not isinstance(label, bool) else label
        if not isinstance(text, str) or not _LABEL.fullmatch(text):
            raise TemplateError(f"resolution {label!r} cannot be used; use letters and digits only")
        metadata["resolution"] = text
    links = metadata.get("dataset_links")
    links = {} if links is None else links
    if not isinstance(links, dict) or not all(
        isinstance(name, str) and re.fullmatch(r"[^:\s]+", name)
        and isinstance(uri, str) and re.fullmatch(r"\S+", uri)
        for name, uri in links.items()
    ):
        raise TemplateError("dataset_links must map each dataset name (no ':' or blank) to a URI")
    check_bids_fields(metadata, links)
    for item in items:
        check_bids_fields(item, links, f"images[{image_key(item)}].")


def _missing_fields(
    metadata: Dict[str, Any], items: List[Dict[str, Any]], layers: bool,
) -> List[Finding]:
    """One warning for each field that BIDS requires and some file will not have."""
    findings = []
    # A mask or label file takes the value of the template; SkullStripped is for images only.
    for key, written, extra in (
        ("spatial_reference", "SpatialReference", layers), ("skull_stripped", "SkullStripped", False),
    ):
        lacking = any(item.get(key) is None for item in items or [{}])
        if metadata.get(key) is None and (lacking or extra):
            findings.append(Finding(
                WARNING, f"{key} is missing, so {written} is left out; BIDS requires it for a "
                         "template outside its list"
            ))
    return findings


def _desc(item: Dict[str, Any], items: Sequence[Dict[str, Any]]) -> str:
    """The ``desc-`` part of an underlay's file name; only where its modality occurs twice."""
    return f"_desc-{item['name']}" if modality_count(items, item["contrast"]) > 1 else ""


def _check_mask_name(items: Sequence[Dict[str, Any]]) -> None:
    for item in items:
        if _desc(item, items) and item["name"].lower() == "brain" and item["contrast"].lower() == "mask":
            raise TemplateError("image name and contrast conflict with the brain mask")


def _inspect_inputs(
    image: Optional[Union[PathLike, Sequence[PathLike]]],
    images: Optional[Sequence[Dict[str, Any]]], default_image: Optional[str],
    mask: Optional[PathLike], atlases: Sequence[Any], metadata: Dict[str, Any],
    legacy: bool = False,
) -> Tuple[Inspection, List[Dict[str, Any]]]:
    """Use the same image rules for check and add."""
    if images is not None:
        if image is not None:
            raise TemplateError("give either image or images, not both")
        items = named_images(images, default_image, fallback=metadata.get("suffix") or "T2w")
        if mask is not None:
            _check_mask_name(items)
        paths = [item["file"] for item in items]
    else:
        if default_image is not None:
            raise TemplateError("a default image needs named images (NAME=FILE)")
        items = []
        paths = [image] if isinstance(image, (str, Path)) else list(image or [])
    sources = [atlas_source(item) for item in atlases]
    if not legacy:
        _check_bids_inputs(metadata, items)
        inputs = f"the registration inputs for {RECORD}"
        portable(metadata, inputs)
        for item in items:
            portable({k: v for k, v in item.items() if k != "file"}, inputs, f"images[{image_key(item)}]")
        portable([item.name for item in sources], inputs, "atlas names")
    inspection = inspect_images(paths, mask, sources, [image_key(item) for item in items])
    if not items:
        name_the_modality(inspection, metadata.get("suffix") or "T2w")
    if inspection.failed:
        return inspection, items

    if metadata.get("resolution") is not None and len(inspection.grids) > 1:
        raise TemplateError(
            "a resolution label is for a template with one grid; these files have "
            f"{len(inspection.grids)} grids, so leave the label out (they are named res-1, res-2)"
        )
    if not legacy:
        layers = mask is not None or bool(sources)
        inspection.findings.extend(_missing_fields(metadata, items, layers))
        for atlas, volume in zip(sources, inspection.atlases):
            for label in volume.labels:
                portable(label.name, str(atlas.labels), f"labels[{label.number}].name")
                portable(label.abbreviation, str(atlas.labels), f"labels[{label.number}].abbreviation")
    volumes = inspection.images + inspection.atlases
    if inspection.mask is not None:
        volumes.append(inspection.mask)
    for volume in volumes:
        header = volume.image.header
        fields = _header_fields(header)
        if header.extensions:
            fields.append("extensions")
        if fields:
            inspection.findings.append(Finding(
                WARNING, f"{volume.what}: removed header fields: {', '.join(fields)}"
            ))
    return inspection, items


def register(
    name: str,
    species: str,
    image: Optional[Union[PathLike, Sequence[PathLike]]] = None,
    *,
    images: Optional[Sequence[Dict[str, Any]]] = None,
    default_image: Optional[str] = None,
    suffix: str = "T2w",
    mask: Optional[PathLike] = None,
    atlases: Sequence[Any] = (),
    strain: Optional[str] = None,
    age: Any = None,
    weight: Any = None,
    sex: Optional[str] = None,
    version: Any = None,
    source: Optional[str] = None,
    authors: Union[str, Sequence[str], None] = None,
    license: Optional[str] = None,  # noqa: A002 - the BIDS field name
    references: Union[str, Sequence[str], None] = None,
    resolution: Optional[str] = None,
    spatial_reference: Optional[str] = None,
    skull_stripped: Optional[bool] = None,
    sources: Optional[List[str]] = None,
    dataset_links: Optional[Dict[str, str]] = None,
    root: Optional[PathLike] = None,
) -> Template:
    """Copy a template into the library; the originals are only read.

    ``images`` takes mappings with file, contrast, name, source, license and references (a name
    is needed only when two or more have the same contrast),
    and optionally its own ``spatial_reference``, ``skull_stripped`` and ``sources``.
    ``resolution`` is a label (``100um``) for the ``res-`` part of the names; only with one grid.
    ``spatial_reference`` is ``orig``, a URI or a relative path; ``sources`` are BIDS URIs whose
    dataset names are keys of ``dataset_links``. A value that is not given is left out.
    The first is shown unless ``default_image`` names another. Alternatively,
    ``image`` is one file, or several for several resolutions. ``suffix`` is the contrast: a
    BIDS suffix, or a name of one's own in letters and digits. ``atlases`` holds
    ``AtlasSource(name, image, labels)`` items. Everything is written into a temporary folder
    beside the target and moved there in one step. A registered name is refused unless
    ``version`` is new; older versions stay. Raises :class:`CheckError` on an error finding.
    """
    metadata = {
        "strain": strain, "age": age, "weight": weight, "sex": sex, "source": source,
        "authors": authors, "license": license, "references": references,
    }
    optional = {
        "resolution": resolution, "spatial_reference": spatial_reference,
        "skull_stripped": skull_stripped, "sources": sources, "dataset_links": dataset_links,
    }
    metadata.update({key: value for key, value in optional.items() if value not in (None, [], {})})
    return _register(
        name, species, image, images=images, default_image=default_image, suffix=suffix, mask=mask,
        atlases=atlases, version=version, root=root, metadata=metadata,
    )


def _register(
    name: str, species: str, image: Optional[Union[PathLike, Sequence[PathLike]]],
    *, images: Optional[Sequence[Dict[str, Any]]] = None, default_image: Optional[str] = None, suffix: str,
    mask: Optional[PathLike], atlases: Sequence[Any], version: Any, root: Optional[PathLike],
    metadata: Dict[str, Any], legacy: bool = False, date: Optional[str] = None,
) -> Template:
    """Register new inputs or migrate verified copies of a flat version."""
    name, species = _name(name), _species(species)
    suffix = _contrast(suffix)
    sources = [atlas_source(item) for item in atlases]
    sources = [replace(item, name=_name(item.name, "atlas name")) for item in sources]
    lowered = [item.name.lower() for item in sources]
    if len(set(lowered)) != len(lowered):
        raise TemplateError("two atlases have the same name (case does not count); rename one")
    wanted = None if version is None else _version(version)

    base = library_root(root) / species
    entry = base / name
    if base.is_dir():
        for other in base.iterdir():
            if other.name.lower() == name.lower() and other.name != name:
                raise TemplateError(f"{other.name!r} is registered and differs only in case; use that name")
    existing = _versions(entry)
    if existing and wanted is None:
        raise TemplateError(
            f"{species}/{name} is already registered (versions: {', '.join(existing)}); "
            "give a new version (--version) to add one"
        )
    wanted = wanted or "1"
    if (entry / wanted).exists() or wanted.lower() in (v.lower() for v in existing):
        raise TemplateError(f"{species}/{name} already has version {wanted}; give another version")

    for key in ("authors", "references"):
        value = metadata.get(key)
        metadata[key] = [value] if isinstance(value, str) else list(value or [])
    metadata.update(name=name, species=species, version=wanted, suffix=suffix)
    inspection, items = _inspect_inputs(image, images, default_image, mask, sources, metadata, legacy)
    if inspection.failed:
        raise CheckError(inspection.findings)

    if items:
        suffix = items[0]["contrast"]
    several = len(inspection.grids) > 1
    label = metadata.get("resolution")

    def res(volume: Volume) -> str:
        if label:
            return f"_res-{label}"
        return f"_res-{volume.grid + 1}" if several else ""

    base.mkdir(parents=True, exist_ok=True)
    staging = base / f".tmp-{uuid.uuid4().hex}"  # mkdir, not mkdtemp: it keeps the umask
    staging.mkdir()
    try:
        folder = staging / wanted / f"tpl-{name}"
        folder.mkdir(parents=True)
        record = dict(metadata, suffix=suffix, images=[], mask=None, atlases={})
        if items:
            record.update(default_image=image_key(items[0]), underlays=[])
        voxels = [_voxel_text(affine) for _, affine in inspection.grids]
        resolution: Union[str, Dict[str, str], None] = None
        if label:
            resolution = voxels[0]
        elif several:
            resolution = {str(number): size for number, size in enumerate(voxels, 1)}

        def sidecar(target: str, volume: Volume, info: Dict[str, Any], image: bool = False) -> None:
            digest = info["sha256"] if "file" in info else _sha256(volume.path)
            _write_json(folder / (target[:-7] + ".json"),
                        _sidecar(info, metadata, digest, resolution, image))

        for index, volume in enumerate(inspection.images):
            item = items[index] if items else {}
            desc = _desc(item, items) if item else ""
            contrast = item.get("contrast", suffix)
            target = f"tpl-{name}{res(volume)}{desc}_{contrast}.nii.gz"
            _copy_image(volume.path, folder / target)
            record["images"].append(target)
            info = record
            if item:
                info = _underlay(item, target, metadata, _sha256(volume.path))
                record["underlays"].append(info)
            sidecar(target, volume, info, image=True)
        if inspection.mask is not None:
            target = f"tpl-{name}{res(inspection.mask)}_desc-brain_mask.nii.gz"
            _write_labels_image(inspection.mask, folder / target)
            record["mask"] = target
            sidecar(target, inspection.mask, record)
        for atlas, volume in zip(sources, inspection.atlases):
            stem = f"tpl-{name}_atlas-{volume.name}{res(volume)}_dseg"
            _write_labels_image(volume, folder / f"{stem}.nii.gz")
            table = folder / f"{stem}.tsv"
            if legacy:
                # Flat registrations already have a BIDS table. Keep the original text.
                shutil.copyfile(atlas.labels, table)
            else:
                table.write_text(format_tsv(volume.labels), encoding="utf-8")
            record["atlases"][volume.name] = {"image": f"{stem}.nii.gz", "labels": f"{stem}.tsv"}
            sidecar(f"{stem}.nii.gz", volume, record)
            _describe_atlas(folder, record, volume.name)
        _describe(folder, record, resolution or voxels[0])
        _write_changes(folder, wanted, "Registered.", date)
        _seal(folder, record)
        # One rename: the whole name for a first version, the version folder otherwise.
        if entry.exists():
            os.rename(staging / wanted, entry / wanted)
            staging.rmdir()
        else:
            os.rename(staging, entry)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)  # only our own temporary folder
        raise
    result = load(name, species=species, version=wanted, root=root)
    result.findings = inspection.findings
    return result


def _underlay(
    item: Dict[str, Any], target: str, metadata: Dict[str, Any], digest: str,
) -> Dict[str, Any]:
    """The record of one underlay; a value left empty is that of the template."""
    info: Dict[str, Any] = {"name": item["name"]} if item.get("name") else {}
    info.update(file=target, contrast=item["contrast"])
    for key in ("source", "license"):
        info[key] = metadata.get(key) if item.get(key) is None else item[key]
    info.update(references=item["references"] or metadata.get("references"), sha256=digest)
    info.update({
        key: item[key] for key in ("spatial_reference", "skull_stripped", "sources")
        if item.get(key) is not None
    })
    return info


def _read_template(folder: Path) -> Template:
    try:
        record = yaml.safe_load((folder / RECORD).read_text(encoding="utf-8"))
        return Template(record["name"], record["species"], record["version"], folder, record)
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        message = f"{folder / RECORD} is damaged ({exc}); remove the entry and register again"
        raise TemplateError(message) from exc


def _absent(path: Path) -> Optional[str]:
    """In plain words why the content of a file is not there, or None."""
    fetch = "in a DataLad dataset run 'datalad get' on it"
    if path.is_symlink() and not path.exists():
        return f"{path.name}: its content is not there (a link to an absent file); {fetch}"
    if not path.is_file():
        return f"{path.name} is missing"
    try:
        # git-annex leaves a short pointer where the content was not fetched.
        if path.stat().st_size < 32768:
            with path.open("rb") as handle:
                if b"/annex/objects/" in handle.read(200):
                    return f"{path.name}: its content is not there (a git-annex pointer); {fetch}"
    except OSError as exc:
        return f"{path.name} cannot be read ({exc.strerror or exc})"
    return None


def load_folder(folder: PathLike) -> Template:
    """The template in a ``tpl-<name>/`` folder, wherever it stands and whatever its name.

    No library is needed and nothing is written. Name, species and version come from
    ``template.yaml``. Files may be links (a DataLad dataset). A file that is missing or
    whose content is not there is refused by name; checksums are not compared.
    """
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise TemplateError(f"{folder}: no such folder")
    problem = _absent(folder / RECORD)
    if problem:
        raise TemplateError(f"{folder}: {problem}")

    def bad(why: str) -> TemplateError:
        return TemplateError(f"{folder / RECORD} cannot be used: {why}")

    try:
        record = yaml.safe_load((folder / RECORD).read_text(encoding="utf-8"))
        if record.get("format_version") != FORMAT_VERSION:
            raise bad(f"format_version is {record.get('format_version')!r}; this brkraw-tmpl "
                      f"reads {FORMAT_VERSION}")
        name, species = _name(record["name"]), _species(record["species"])
        version = record["version"]
        if not isinstance(version, str) or _version(version) != version:
            raise bad("version must be text")
        files = list(record["sha256"])
        if not all(isinstance(f, str) and _FILE_NAME.fullmatch(f) for f in files):
            raise bad("sha256 may name only files of this folder")
        used = list(record["images"]) + ([record["mask"]] if record.get("mask") else [])
        for atlas in record["atlases"].values():
            used += [atlas["image"], atlas["labels"]]
        if not record["images"] or not set(used) <= set(files):
            raise bad("images, mask and atlases must be files listed in sha256")
    except (OSError, yaml.YAMLError, KeyError, TypeError, AttributeError, ValueError) as exc:
        raise bad(f"it is damaged ({exc!r})") from exc
    problems = [found for found in (_absent(folder / f) for f in sorted(files)) if found]
    if problems:
        raise TemplateError(f"{folder}: " + "; ".join(problems))
    return Template(name, species, version, folder, record)


def _find(name: str, species: Optional[str], root: Optional[PathLike]) -> Tuple[Path, str]:
    base = library_root(root)
    name = _name(name)
    if species is not None:
        candidates = [_species(species)]
    elif base.is_dir():
        candidates = sorted(p.name for p in base.iterdir() if p.is_dir() and not p.name.startswith("."))
    else:
        candidates = []
    # Compare the listed names, so a case-insensitive file system finds the same entries.
    found = [
        s for s in candidates
        if (base / s).is_dir()
        and name in (p.name for p in (base / s).iterdir())
        and _versions(base / s / name)
    ]
    if not found:
        raise TemplateError(f"no template {name!r} in {base}; see 'brkraw tmpl list'")
    if len(found) > 1:
        raise TemplateError(f"{name!r} exists for {', '.join(found)}; give the species (--species)")
    return base, found[0]


def load(
    name: str,
    species: Optional[str] = None,
    version: Any = None,
    *,
    root: Optional[PathLike] = None,
) -> Template:
    """A registered template; the newest version unless one is named."""
    base, species = _find(name, species, root)
    entry = base / species / name
    versions = _versions(entry)
    wanted = versions[-1] if version is None else _version(version)
    if wanted not in versions:
        raise TemplateError(f"{species}/{name} has no version {wanted}; versions: {', '.join(versions)}")
    return _read_template(_template_folder(entry / wanted, name))


def list_templates(species: Optional[str] = None, *, root: Optional[PathLike] = None) -> List[Template]:
    """The newest version of every template, sorted by species and name."""
    base = library_root(root)
    if not base.is_dir():
        return []
    only = None if species is None else _species(species)
    result = []
    for folder in sorted(base.iterdir()):
        if folder.name.startswith(".") or not folder.is_dir() or only not in (None, folder.name):
            continue
        for entry in sorted(folder.iterdir()):
            versions = [] if entry.name.startswith(".") else _versions(entry)
            if versions:
                result.append(_read_template(_template_folder(entry / versions[-1], entry.name)))
    return result


def remove(
    name: str,
    species: Optional[str] = None,
    version: Any = None,
    *,
    root: Optional[PathLike] = None,
) -> Path:
    """Move a template, or one version of it, into ``<root>/.trash``; nothing is deleted."""
    base, species = _find(name, species, root)
    source = base / species / name
    label = name
    if version is not None:
        wanted = _version(version)
        if wanted not in _versions(source):
            raise TemplateError(f"{species}/{name} has no version {wanted}; "
                                f"versions: {', '.join(_versions(source))}")
        source = source / wanted
        label = f"{name}-{wanted}"
    trash = base / TRASH / species
    trash.mkdir(parents=True, exist_ok=True)
    target = trash / f"{label}-{datetime.now().strftime('%Y%m%dT%H%M%S%f')}"
    os.rename(source, target)
    entry = base / species / name
    if version is not None and not any(entry.iterdir()):
        entry.rmdir()
    return target


def _verify_file(template: Template, filename: str) -> Optional[Finding]:
    """Check one file without visiting the rest of the dataset."""
    expected = template.metadata.get("sha256", {}).get(filename)
    if not expected:
        return Finding(ERROR, f"{filename} has no recorded checksum")
    path = template.path / filename
    problem = _absent(path)
    if problem:
        return Finding(ERROR, problem)
    if _sha256(path) != expected:
        return Finding(ERROR, f"{filename} has changed since it was registered")
    return None


def verify(
    name: str,
    species: Optional[str] = None,
    version: Any = None,
    *,
    root: Optional[PathLike] = None,
) -> List[Finding]:
    """Compare the files with the recorded checksums; an empty list means all is as registered."""
    return _verify_template(load(name, species, version, root=root))


def _verify_template(template: Template) -> List[Finding]:
    """:func:`verify` for a template that is loaded already."""
    recorded = template.metadata.get("sha256", {})
    findings = []
    for filename in sorted(recorded):
        finding = _verify_file(template, filename)
        if finding:
            findings.append(finding)
    for folder, _, files in os.walk(template.path):
        for filename in sorted(files):
            path = Path(folder) / filename
            relative = path.relative_to(template.path).as_posix()
            if relative != RECORD and relative not in recorded and path.is_file():
                findings.append(Finding(WARNING, f"{relative} was not registered"))
    return findings


def _relabel(filename: str, name: str, label: str) -> str:
    """The file name with ``res-<label>``: after tpl and atlas, before desc."""
    plain = re.sub(r"_res-[A-Za-z0-9]+", "", filename)
    return re.sub(rf"^(tpl-{name}(?:_atlas-[A-Za-z0-9]+)?)", rf"\1_res-{label}", plain)


def new_version(
    name: str,
    version: Any,
    *,
    species: Optional[str] = None,
    from_version: Any = None,
    source: Optional[str] = None,
    authors: Union[str, Sequence[str], None] = None,
    license: Optional[str] = None,  # noqa: A002 - the BIDS field name
    references: Union[str, Sequence[str], None] = None,
    resolution: Optional[str] = None,
    spatial_reference: Optional[str] = None,
    skull_stripped: Optional[bool] = None,
    sources: Optional[List[str]] = None,
    dataset_links: Optional[Dict[str, str]] = None,
    add_image: Optional[Dict[str, Any]] = None,
    first_name: Optional[str] = None,
    root: Optional[PathLike] = None,
) -> Template:
    """A new version of a registered template: changed metadata and, if wanted, one more image.

    ``add_image`` is an item as in ``images`` of :func:`register`, with its contrast; it must be on
    the grid of the default image. ``first_name`` names the image of the same contrast that has
    no name yet. Everything else of the old version is kept.
    It is made from ``from_version``, else the newest one. A value that is not given stays.
    A named image that had the value of the template takes the new one; a value of its own
    stays. The old version is not touched, and the new one appears in one step.
    """
    old = load(name, species, from_version, root=root)
    name, wanted = old.name, _version(version)
    entry = old.path.parent.parent
    if wanted.lower() in (v.lower() for v in _versions(entry)) or os.path.lexists(entry / wanted):
        raise TemplateError(f"{old.species}/{name} already has version {wanted}; give another version")
    errors = [f.message for f in _verify_template(old) if f.level == ERROR]
    if errors:
        raise TemplateError(f"nothing was written; {old.path} is damaged: " + "; ".join(errors))

    given = {
        "source": source, "authors": authors, "license": license, "references": references,
        "resolution": resolution, "spatial_reference": spatial_reference,
        "skull_stripped": skull_stripped, "sources": sources, "dataset_links": dataset_links,
    }
    changes = {key: value for key, value in given.items() if value is not None}
    for key in ("authors", "references"):
        if key in changes:
            value = changes[key]
            changes[key] = [value] if isinstance(value, str) else list(value)
    changed = [key for key, value in changes.items() if old.metadata.get(key) != value]
    if not changed and add_image is None:
        raise TemplateError("nothing was written; give at least one value that differs")
    record = copy.deepcopy(old.metadata)
    record.update(copy.deepcopy(changes), version=wanted)
    items = record.get("underlays", [])
    if add_image is None:
        if first_name is not None:
            raise TemplateError("nothing was written; a first name is only for an added image")
    elif not items:
        if len(record["images"]) > 1:
            raise TemplateError(
                "nothing was written; this template holds several resolutions, so no image "
                "can be added to it"
            )
        filename = record["images"][0]
        sidecar = json.loads((old.path / (filename[:-7] + ".json")).read_text(encoding="utf-8"))
        item = {"contrast": record["suffix"], "references": old.metadata.get("references") or []}
        item.update({key: old.metadata.get(key) for key in ("source", "license")})
        items = [_underlay(item, filename, old.metadata, sidecar.get("SourceSHA256"))]
    for item in items:
        for key in ("source", "license", "references"):
            if key in changes and item.get(key) == old.metadata.get(key):
                item[key] = copy.deepcopy(changes[key])
    findings: List[Finding] = []
    added: Optional[Dict[str, Any]] = None
    named = ""
    if add_image is not None:
        added, named, findings = _added_image(old, record, items, add_image, first_name)
        items.append(added)
        record.update(underlays=items, default_image=image_key(items[0]))
    _check_bids_inputs(record, items)
    portable(changes, "the new values")
    label = record.get("resolution")
    relabel = "resolution" in changed
    several = any("_res-" in filename for filename in old.metadata["sha256"])
    if relabel and several and not old.metadata.get("resolution"):
        raise TemplateError(
            "a resolution label is for a template with one grid; this one has several "
            "(res-1, res-2), so leave the label out"
        )
    resolved = None
    if label or "_res-" in old.metadata["images"][0]:
        first = old.path / (old.metadata["images"][0][:-7] + ".json")
        resolved = json.loads(first.read_text(encoding="utf-8")).get("Resolution")
        resolved = resolved or _voxel_text(old.image.affine)

    staging = entry.parent / f".tmp-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        folder = staging / wanted / f"tpl-{name}"
        folder.mkdir(parents=True)

        def carry(
            filename: str, info: Optional[Dict[str, Any]] = None, image: bool = False,
            renamed: Optional[str] = None,
        ) -> str:
            """Copy one file; with ``info`` it is an image and gets its .json anew."""
            target = renamed or filename
            if relabel:
                target = _relabel(target, name, label)
            shutil.copyfile(old.path / filename, folder / target)
            if info is not None:
                text = (old.path / (filename[:-7] + ".json")).read_text(encoding="utf-8")
                digest = json.loads(text).get("SourceSHA256")
                _write_json(folder / (target[:-7] + ".json"),
                            _sidecar(info, record, digest, resolved, image))
            return target

        images = []
        for number, filename in enumerate(old.metadata["images"]):
            item = items[number] if items else None
            renamed = None
            # An added image of its modality makes desc- needed; the old name is then used.
            if added is not None and item.get("name") and f"_desc-{item['name']}_" not in filename:
                desc = _desc(item, items)
                if desc:
                    ending = f"_{item['contrast']}.nii.gz"
                    renamed = filename[: -len(ending)] + desc + ending
            images.append(carry(filename, item or record, image=True, renamed=renamed))
        if added is not None:
            label_part = re.search(r"_res-[A-Za-z0-9]+", old.metadata["images"][0])
            target = (f"tpl-{name}{label_part[0] if label_part else ''}{_desc(added, items)}"
                      f"_{added['contrast']}.nii.gz")
            if relabel:
                target = _relabel(target, name, label)
            _copy_image(Path(add_image["file"]).expanduser(), folder / target)
            _write_json(folder / (target[:-7] + ".json"),
                        _sidecar(added, record, added["sha256"], resolved, True))
            images.append(target)
        record["images"] = images
        for item, target in zip(items, images):
            item["file"] = target
        if record.get("mask"):
            record["mask"] = carry(record["mask"], record)
        for atlas, files in record["atlases"].items():
            files["image"] = carry(files["image"], record)
            files["labels"] = carry(files["labels"])
            _describe_atlas(folder, record, atlas)
        _describe(folder, record, resolved or _voxel_text(old.image.affine))
        notes = []
        if added is not None:
            notes.append(f"Added image {image_key(added)} ({added['contrast']}){named}")
        if changed:
            notes.append(f"Changed {', '.join(changed)}")
        _write_changes(
            folder, wanted, f"{'; '.join(notes)} (from version {old.version}).",
            previous=(old.path / CHANGES).read_text(encoding="utf-8"),
        )
        _seal(folder, record)
        os.rename(staging / wanted, entry / wanted)
        staging.rmdir()
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)  # only our own temporary folder
        raise
    result = load(name, species=old.species, version=wanted, root=root)
    result.findings = findings + _missing_fields(
        record, items, bool(record.get("mask") or record["atlases"])
    )
    return result


def _added_image(
    old: Template, record: Dict[str, Any], items: List[Dict[str, Any]],
    add_image: Dict[str, Any], first_name: Optional[str],
) -> Tuple[Dict[str, Any], str, List[Finding]]:
    """Check an added image and give the image of its modality without a name ``first_name``.

    Returns the record of the new image, what CHANGES says about the naming and the warnings.
    """
    if not isinstance(add_image, dict) or not add_image.get("contrast") or not add_image.get("file"):
        raise TemplateError("nothing was written; an added image needs a file and its contrast")
    contrast = _contrast(add_image["contrast"])
    same = [item for item in items if item["contrast"].lower() == contrast.lower()]
    if same and not add_image.get("name"):
        raise TemplateError(
            f"nothing was written; the template has an image of the modality {contrast} already, "
            "so the new one needs a name"
        )
    unnamed = [item for item in same if not item.get("name")]
    if unnamed and not first_name:
        raise TemplateError(
            f"nothing was written; the {contrast} image of the template has no name; give a name "
            "for it too (first name)"
        )
    if first_name is not None and not unnamed:
        raise TemplateError(
            f"nothing was written; no image of the modality {contrast} lacks a name, "
            "so give no first name"
        )
    for item in unnamed:
        item["name"] = first_name
    checked = named_images(
        [{key: value for key, value in item.items() if key != "sha256"} for item in items]
        + [dict(add_image, contrast=contrast)]
    )
    new = checked[-1]
    if record.get("mask"):
        _check_mask_name(checked)
    where = "the values of the new image"
    portable({k: v for k, v in new.items() if k != "file"}, where, f"images[{image_key(new)}]")
    portable(first_name, where, "first name")
    inspection = inspect_images(
        [old.image_path, new["file"]], None, (), [image_key(items[0]), image_key(new)]
    )
    if inspection.failed:
        raise CheckError(inspection.findings)
    header = inspection.images[-1].image.header
    fields = _header_fields(header) + (["extensions"] if header.extensions else [])
    findings = list(inspection.findings)
    if fields:
        findings.append(Finding(WARNING, f"new image: removed header fields: {', '.join(fields)}"))
    info = _underlay(new, "", record, _sha256(Path(new["file"]).expanduser()))
    named = f"; named the other {contrast} image {first_name}" if unnamed else ""
    return info, named, findings


def split_hemispheres(
    atlas: Atlas,
    plane: float = 0.0,
    *,
    mask: Any = None,
) -> Tuple[np.ndarray, List[Label]]:
    """A left/right version of an atlas without sides, as a new array and a new table.

    Voxels with world x below ``plane`` (mm) are left, the others right. Left regions keep
    their number; right regions get the number plus the next power of ten above the largest
    one. Warns when the mask (the template's, else the labeled voxels) is not balanced about
    the plane. Nothing is written.
    """
    if any(label.hemisphere for label in atlas.labels):
        raise TemplateError(f"atlas {atlas.name} already has sides; nothing to split")
    image = atlas.image
    data = np.asanyarray(image.dataobj).reshape(image.shape[:3]).astype(np.int64)
    affine = image.affine
    shape = data.shape
    i, j = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    left = np.zeros(shape, dtype=bool)
    for k in range(shape[2]):
        x = affine[0, 0] * i + affine[0, 1] * j + affine[0, 2] * k + affine[0, 3]
        left[:, :, k] = x < plane

    if mask is None and atlas.mask_path is not None:
        mask = nib.load(str(atlas.mask_path))
    inside = data != 0
    if mask is not None:
        values = (np.asanyarray(mask.dataobj).reshape(mask.shape[:3]) != 0).astype(np.uint8)
        inside = resample_nearest(values, mask.affine, shape, affine) != 0
    total = int(np.count_nonzero(inside))
    on_left = int(np.count_nonzero(inside & left))
    if total and abs(2 * on_left - total) > 0.05 * total:
        warnings.warn(
            f"the mask is not balanced about x = {plane:g}: {100.0 * on_left / total:.1f}% is left "
            "of it; check the plane",
            UserWarning,
            stacklevel=2,
        )

    known = {label.number: label for label in atlas.labels if label.number != 0}
    present = [int(n) for n in np.unique(data) if n != 0]
    numbers = sorted(set(known) | set(present))
    offset = 10 ** len(str(max(numbers, default=1)))
    if offset + max(numbers, default=0) > np.iinfo(np.int32).max:
        raise TemplateError(f"atlas {atlas.name} has numbers too large to split")
    result = np.where((data != 0) & ~left, data + offset, data).astype(np.int32)
    labels = []
    for side, shift in (("L", 0), ("R", offset)):
        for number in numbers:
            label = known.get(number, Label(number, f"unnamed {number}"))
            labels.append(
                Label(
                    number + shift,
                    f"{label.name}_{side}",
                    label.color,
                    side,
                    f"{label.abbreviation}_{side}" if label.abbreviation else None,
                )
            )
    return result, labels
