"""Underlays share one grid; several files without underlay items are resolutions.

An underlay needs a name only when its modality (the contrast) occurs twice or more.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from .checks import Inspection, _same_grid, inspect
from .errors import ERROR, WARNING, Finding, TemplateError

PathLike = Union[str, Path]
_FIELDS = {
    "name", "file", "contrast", "source", "license", "references",
    "spatial_reference", "skull_stripped", "sources",
}
# bids:<dataset>:<path> or bids::<path>, the path relative to the root of that dataset.
_BIDS_URI = re.compile(r"bids:(?P<dataset>[^:/\s]*):(?!/)\S+")
# Consume web addresses and DOIs before looking for paths in their suffixes.
# Limit links to ASCII while keeping Unicode word boundaries for local paths.
_TOKEN = re.compile(
    r"(?a:(?:https?://|www\.|10\.\d+/)[a-z0-9._~:/?#@!$&()*+=%-]+)"
    # A closing bracket can end a relative folder, as in "Study (2020)/rat.nii".
    r"|(?<![\w.)\]/\\-])"
    r"""(?P<path>file://|[a-z]:[\\/]|\\\\(?=\S)|~[\w.-]*[\\/]|/(?=\S))""",
    re.IGNORECASE,
)


def _texts(value: Any, field: str) -> Iterator[Tuple[str, str]]:
    """Visit both keys and values, including aliased YAML collections."""
    pending = [(field, value)]
    seen = set()
    while pending:
        field, item = pending.pop()
        if isinstance(item, str):
            yield field, item
        elif isinstance(item, (Path, bytes)):
            raise TemplateError(f"{field}: use plain text instead of a local path or binary data")
        elif isinstance(item, (list, tuple, dict, set)) and id(item) not in seen:
            seen.add(id(item))  # YAML aliases can refer to the same list repeatedly.
            if isinstance(item, dict):
                for key, child in reversed(item.items()):
                    pending.append((f"{field}.{key}" if field else str(key), child))
                    pending.append((field or "field name", key))
            else:
                pending.extend((f"{field}[{i}]", child) for i, child in enumerate(item))


class LocalPathFinding(Finding):
    """User text preserved during migration that needs editing before export."""


def portable(
    value: Any, filename: str, field: str = "", *, migration: Optional[List[Finding]] = None,
) -> None:
    """Refuse absolute paths, or report them during migration without editing text."""
    for location, text in _texts(value, field):
        if any(match["path"] for match in _TOKEN.finditer(text)):
            message = f"absolute local path in {location}; edit {location} in {filename}"
            if migration is None:
                raise TemplateError(message)
            migration.append(LocalPathFinding(WARNING, message + " before export"))


def check_bids_fields(values: Dict[str, Any], links: Dict[str, str], where: str = "") -> None:
    """Refuse a SpatialReference, SkullStripped or Sources value that cannot be written."""
    reference = values.get("spatial_reference")
    if reference is not None and (
        not isinstance(reference, str) or not reference or any(c.isspace() for c in reference)
        or reference.startswith(("/", "~", "\\"))
    ):
        raise TemplateError(
            f"{where}spatial_reference {reference!r} cannot be used; give orig, a URI or a path "
            "relative to the dataset, not a sentence or a local path"
        )
    stripped = values.get("skull_stripped")
    if stripped is not None and not isinstance(stripped, bool):
        raise TemplateError(f"{where}skull_stripped {stripped!r} cannot be used; give true or false")
    sources = values.get("sources")
    if sources is None:
        return
    if not isinstance(sources, list):
        raise TemplateError(f"{where}sources must be a list of BIDS URIs")
    for source in sources:
        match = _BIDS_URI.fullmatch(source) if isinstance(source, str) else None
        if not match:
            raise TemplateError(
                f"{where}source {source!r} is no BIDS URI; write bids:<dataset>:<path> or bids::<path>"
            )
        if match["dataset"] and match["dataset"] not in links:
            raise TemplateError(
                f"{where}source {source!r} names the dataset {match['dataset']!r}, "
                "which is not in dataset_links; add its name and URI there"
            )


def image_key(item: Dict[str, Any]) -> str:
    """What an underlay is selected by: its name, else its modality."""
    return item.get("name") or item["contrast"]


def modality_count(items: Sequence[Dict[str, Any]], contrast: str) -> int:
    """How many of the images have this modality (case does not count)."""
    return sum(item["contrast"].lower() == contrast.lower() for item in items)


def name_the_modality(result: Inspection, modality: str) -> Inspection:
    """Say what two images without a name on one grid lack."""
    for number, finding in enumerate(result.findings):
        if "has the same grid as another image" in finding.message:
            result.findings[number] = Finding(
                finding.level, f"{finding.message}: a name is missing; give each of the images "
                               f"of the modality {modality} a name"
            )
    return result


def named_images(
    images: Sequence[Dict[str, Any]], default: Optional[str] = None,
    suffix: Optional[str] = None, fallback: str = "T2w",
) -> List[Dict[str, Any]]:
    """Validate the YAML or Python inputs and put the chosen image first."""
    if not isinstance(images, (list, tuple)) or not images:
        raise TemplateError("images must be a nonempty list of images")
    result = []
    seen = set()
    for item in images:
        if not isinstance(item, dict) or set(item) - _FIELDS:
            raise TemplateError(
                "an image takes name, file, contrast, source, license, references, "
                "spatial_reference, skull_stripped and sources"
            )
        name = item.get("name")
        if name is not None and (not isinstance(name, str) or not re.fullmatch("[A-Za-z0-9]+", name)):
            raise TemplateError(f"image name {name!r} must use letters and digits only")
        contrast = item["contrast"] if "contrast" in item else suffix or name or fallback
        if not isinstance(contrast, str) or not re.fullmatch("[A-Za-z0-9]+", contrast):
            raise TemplateError(f"contrast of image {name or contrast} must use letters and digits only")
        key = name or contrast
        path = item.get("file")
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise TemplateError(f"image {key} needs a file")
        refs = item.get("references") or []
        if isinstance(refs, str):
            refs = [refs]
        if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
            raise TemplateError(f"references for image {key} must be text or a list of text")
        for field in ("source", "license"):
            if item.get(field) is not None and not isinstance(item[field], str):
                raise TemplateError(f"{field} for image {key} must be text")
        entry = dict(item, contrast=contrast, references=refs)
        if name is None:
            entry.pop("name", None)
        result.append(entry)
    for item in result:
        count = modality_count(result, item["contrast"])
        if count > 1 and not item.get("name"):
            raise TemplateError(
                f"there are {count} images of the modality {item['contrast']}; "
                "give each of them a name"
            )
    for item in result:
        key = image_key(item)
        if key.lower() in seen:
            raise TemplateError(f"repeated image name {key!r}; use a different name for each image")
        seen.add(key.lower())
    if default is not None:
        if default not in [image_key(item) for item in result]:
            raise TemplateError(f"unknown default image {default!r}; choose one of the image names")
        result.sort(key=lambda item: image_key(item) != default)
    return result


def inspect_images(
    paths: Sequence[PathLike], mask: Optional[PathLike], atlases: Sequence[Any],
    names: Sequence[str],
) -> Inspection:
    """Run the usual checks and require named images to match the default grid."""
    if not names:
        return inspect(paths, mask, atlases)
    result = inspect(paths[0], mask, atlases)
    for name, path in zip(names[1:], paths[1:]):
        other = inspect(path)
        result.findings.extend(other.findings)
        if other.failed or not result.images:
            continue
        if not _same_grid(result.grids[0], other.grids[0]):
            result.findings.append(Finding(
                ERROR, f"image {name} is not on the grid of {names[0]}; check the shape and affine"
            ))
        result.images.extend(other.images)
    return result
