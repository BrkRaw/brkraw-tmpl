"""State and file work of the template window; no Tk.

The window (:mod:`brkraw_tmpl.window`) shows what this module says. Every check, copy and
record on disk is a call of :mod:`~brkraw_tmpl.library`, :mod:`~brkraw_tmpl.checks`,
:mod:`~brkraw_tmpl.labels` or :mod:`~brkraw_tmpl.package`. The ``read_``, ``run_`` and
``load_`` functions read or write files and belong in a worker thread; the functions that
take ``api`` (the viewer's ``viewer_api``) belong on the Tk thread and read no file.
``dataset_path`` is the viewer's ``app.state.dataset.path``.
"""

from __future__ import annotations

import os
import re
import threading
import uuid
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import nibabel as nib
import numpy as np

from . import library, package
from .checks import AtlasSource, inspect, resample_nearest, voxel_sizes
from .errors import ERROR, Finding, TemplateError
from .images import image_key, inspect_images, name_the_modality, named_images
from .labels import read_labels

EMPTY_TEXT = "No templates yet"
NO_MATCH_TEXT = "No template matches the filter."
NO_LICENSE_TEXT = "no license recorded"
CHOOSE_SCAN_TEXT = "Choose a scan first, or close the dataset"
COVERED_TEXT = "Another image lies over the template; close that one first."
REGISTERING_TEXT = "The registration is running; wait until it is done."
RUNNING_NEED = "Requires: the running work to end"
CONTRASTS = ("T2w",) + tuple(name for name in library.SUFFIXES if name != "T2w")
_LARGEST_TABLE = 4 << 20  # bytes; a larger file is not tried as a label table
_IMAGE_ENDINGS = (".nii", ".nii.gz", ".img", ".hdr")
PLANE_SIDE = 256
MASK_COLOR = (255, 230, 0)
ATLAS_ALPHA = 0.5
_UNKNOWN_COLOR = (128, 128, 128)
DETAIL_FIELDS = ("strain", "age", "sex", "weight", "source", "license", "authors", "references")
TEXT_FIELDS = (
    "name", "species", "strain", "age", "weight", "sex", "version", "suffix", "source",
    "license", "authors", "references",
)
OPTIONAL_FIELDS = tuple(key for key in TEXT_FIELDS if key not in ("name", "species", "suffix"))
BUTTONS = ("open", "close", "register", "add_image", "export", "import", "verify", "remove", "refresh")
NEEDED_CALLS = (
    "show_derived", "close_derived", "derived_name", "open_external", "close_external",
    "scan_identity", "layers.add_overlay", "layers.remove_overlay",
    "layers.get_image", "set_label_name", "set_label_color",
    "events.subscribe", "events.unsubscribe",
)


def error_text(error: BaseException) -> str:
    """The text of a refusal, word for word."""
    return str(error) or type(error).__name__


def missing_calls(api: Any) -> List[str]:
    """The calls of ``viewer_api`` that this viewer does not have."""
    if api is None:
        return ["viewer_api"]
    missing = []
    for name in NEEDED_CALLS:
        target = api
        parts = name.split(".")
        try:
            for part in parts[:-1]:
                target = getattr(target, part)
            # Looked up on the class, so that no property runs.
            last = parts[-1]
            if not (hasattr(type(target), last) or last in getattr(target, "__dict__", {})):
                missing.append(name)
        except AttributeError:
            missing.append(name)
    return missing


def missing_members(app: Any) -> List[str]:
    """What the window needs of the viewer and does not find."""
    missing = missing_calls(getattr(app, "viewer_api", None))
    if not hasattr(getattr(getattr(app, "state", None), "dataset", None), "path"):
        missing.append("state.dataset.path")
    return missing


# ---- work in a thread ------------------------------------------------------------------


class Work:
    """One work at a time in a thread; the Tk thread takes the result over with :meth:`poll`."""

    def __init__(self) -> None:
        self.label: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._outcome: Tuple[Any, Optional[BaseException]] = (None, None)
        self._done: Optional[Callable[[Any, Optional[BaseException]], None]] = None
        self.listeners: List[Callable[[], Any]] = []

    @property
    def busy(self) -> bool:
        return self.label is not None

    def start(
        self,
        label: str,
        work: Callable[[], Any],
        done: Callable[[Any, Optional[BaseException]], None],
    ) -> bool:
        """Run ``work`` in a thread; False (and nothing happens) while another one runs."""
        if self.busy:
            return False

        def run() -> None:
            try:
                self._outcome = (work(), None)
            except BaseException as exc:  # shown by ``done``
                self._outcome = (None, exc)

        self.label, self._done = label, done
        self._thread = threading.Thread(target=run, name="brkraw-tmpl-work")
        self._thread.start()
        self.changed()
        return True

    def poll(self) -> bool:
        """Hand a finished result to ``done``; True when nothing runs any more."""
        if self._thread is None:
            return True
        if self._thread.is_alive():
            return False
        result, error = self._outcome
        done = self._done
        self._thread, self._done, self.label, self._outcome = None, None, None, (None, None)
        try:
            if done is not None:
                done(result, error)
        finally:
            self.changed()
        return not self.busy

    def changed(self) -> None:
        """Tell the listeners; one that returns False is forgotten."""
        for listener in list(self.listeners):
            if listener() is False and listener in self.listeners:
                self.listeners.remove(listener)


# ---- the list --------------------------------------------------------------------------


@dataclass
class Row:
    """One version of one entry of the library, as the table shows it."""

    species: str
    name: str
    version: str
    resolutions: List[str] = field(default_factory=list)
    atlases: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    newest: bool = True

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.species, self.name, self.version)

    @property
    def resolution(self) -> str:
        return "; ".join(self.resolutions)

    @property
    def image_order(self) -> List[int]:
        """The positions of the images as listed: by modality, the default first."""
        items = self.metadata.get("underlays", [])
        if not items:
            return list(range(len(self.resolutions)))
        return [number for _, numbers in image_groups(items) for number in numbers]

    @property
    def image_choices(self) -> List[str]:
        """One choice per image, in the order of :attr:`image_order`."""
        if self.error:
            return []
        items = self.metadata.get("underlays", [])
        if not items:
            return list(self.resolutions)
        return [_image_label(items[number]) for number in self.image_order]

    def cells(self) -> Tuple[str, ...]:
        resolution = f"cannot be read: {self.error}" if self.error else self.resolution
        return (self.name, self.species, self.version, resolution, ", ".join(self.atlases))


def image_groups(items: Sequence[Dict[str, Any]]) -> List[Tuple[str, List[int]]]:
    """(modality, positions) of the underlays; the default, which is the first, leads."""
    groups: Dict[str, Tuple[str, List[int]]] = {}
    for number, item in enumerate(items):
        modality = str(item.get("contrast") or item.get("name"))
        groups.setdefault(modality.lower(), (modality, []))[1].append(number)
    return list(groups.values())


def _image_label(item: Dict[str, Any]) -> str:
    name, modality = item.get("name"), item.get("contrast") or item.get("name")
    return str(modality) if not name or name == modality else f"{modality}: {name}"


def _size_text(sizes: Sequence[float]) -> str:
    return " x ".join(f"{float(size):g}" for size in sizes) + " mm"


def _read_row(folder: Path, species: str, name: str) -> Row:
    row = Row(species, name, folder.name)
    try:
        template = library._read_template(library._template_folder(folder, name))
        row.metadata = template.metadata
        row.atlases = [str(atlas) for atlas in template.metadata.get("atlases", {})]
        paths = template.image_paths
        # Named underlays share the default image's grid.
        row.resolutions = [
            _size_text(voxel_sizes(nib.load(str(path)).affine))
            for path in (paths[:1] if template.image_names else paths)
        ]
        if not row.resolutions:
            raise TemplateError("the record names no image")
    except Exception as exc:  # a damaged record or image raises many types
        row.error = error_text(exc)
    return row


def read_library(root: Any = None) -> List[Row]:
    """Every version of every entry, sorted by species, name and version."""
    base = library.library_root(root)
    rows: List[Row] = []
    if not base.is_dir():
        return rows
    for folder in sorted(base.iterdir()):
        if folder.name.startswith(".") or not folder.is_dir():
            continue
        try:
            entries = sorted(folder.iterdir())
        except OSError as exc:
            rows.append(Row(folder.name, "", "", error=error_text(exc)))
            continue
        for entry in entries:
            try:
                versions = [] if entry.name.startswith(".") else library._versions(entry)
            except OSError as exc:  # the other entries are listed all the same
                rows.append(Row(folder.name, entry.name, "", error=error_text(exc)))
                continue
            for version in versions:
                row = _read_row(entry / version, folder.name, entry.name)
                row.newest = version == versions[-1]
                rows.append(row)
    return rows


def visible_rows(rows: Sequence[Row], text: str = "", all_versions: bool = False) -> List[Row]:
    """The rows that hold every word of ``text`` in their species or name."""
    words = text.lower().split()
    return [
        row for row in rows
        if (all_versions or row.newest)
        and all(word in f"{row.species} {row.name}".lower() for word in words)
    ]


def list_message(rows: Sequence[Row], shown: Sequence[Row]) -> str:
    if not rows:
        return EMPTY_TEXT
    return "" if shown else NO_MATCH_TEXT


def _value_text(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item) for item in value)
    return "" if value is None else str(value)


def details_text(row: Optional[Row]) -> str:
    if row is None:
        return ""
    lines = [f"{row.species}/{row.name} version {row.version}"]
    if row.error:
        lines.append(f"cannot be read: {row.error}")
    else:
        for key in DETAIL_FIELDS:
            text = _value_text(row.metadata.get(key))
            if key == "license":
                text = text or NO_LICENSE_TEXT
            if text:
                lines.append(f"{key.capitalize()}: {text}")
        items = row.metadata.get("underlays", [])
        if len(items) > 1:
            lines.append("Images by modality:")
            for modality, numbers in image_groups(items):
                names = [
                    (items[number].get("name") or "one image") + (" (default)" if number == 0 else "")
                    for number in numbers
                ]
                lines.append(f"  {modality}: {', '.join(names)}")
    return "\n".join(lines)


def button_states(row: Optional[Row], busy: bool, opened: bool) -> Dict[str, bool]:
    """Which buttons are enabled."""
    # Without a known version, or when unreadable, nothing is done with an entry.
    readable = row is not None and not row.error and bool(row.version)
    states = {
        "open": readable, "close": opened, "register": True, "add_image": readable,
        "export": readable,
        "import": True, "verify": readable, "remove": readable, "refresh": True,
    }
    return {key: bool(value) and not busy for key, value in states.items()}


def button_needs(row: Optional[Row], busy: bool, opened: bool) -> Dict[str, str]:
    """What each gray button requires; nothing for an enabled one."""
    if row is None:
        chosen = "Requires: a selected template"
    else:
        chosen = "Requires: a template that can be read"
    needs = {}
    for key, enabled in button_states(row, busy, opened).items():
        if enabled:
            needs[key] = ""
        elif busy:
            needs[key] = RUNNING_NEED
        else:
            needs[key] = "Requires: an opened template" if key == "close" else chosen
    return needs


def remove_question(row: Row) -> str:
    return (
        f"Remove the template {row.species}/{row.name} version {row.version} from the library?\n"
        "The originals stay; the copy in the library is moved to its .trash folder."
    )


# ---- work on an entry ------------------------------------------------------------------


@contextmanager
def _collected() -> Iterator[List[str]]:
    """The ``UserWarning`` texts raised inside."""
    texts: List[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield texts
        finally:
            texts.extend(f"warning: {w.message}" for w in caught if issubclass(w.category, UserWarning))


def run_export(row: Row, folder: str, root: Any = None) -> str:
    with _collected() as texts:
        path = package.export_template(row.name, folder, row.species, row.version, root=root)
    return "\n".join([f"Exported to {path}"] + texts)


def run_import(source: str, root: Any = None) -> Tuple[Tuple[str, str, str], str]:
    """The key of the imported entry and the text to show."""
    with _collected() as texts:
        template = package.import_template(source, root=root)
    lines = [f"Imported {template.species}/{template.name} version {template.version}"]
    lines += [str(finding) for finding in template.findings if str(finding) not in texts] + texts
    return (template.species, template.name, str(template.version)), "\n".join(lines)


def run_verify(row: Row, root: Any = None) -> str:
    findings = library.verify(row.name, row.species, row.version, root=root)
    title = f"{row.species}/{row.name} version {row.version}"
    if not findings:
        return f"{title}: all files are as registered."
    return "\n".join([f"{title}:"] + [str(finding) for finding in findings])


def run_remove(row: Row, root: Any = None) -> str:
    if not row.version:  # never more than the version that the question named
        raise TemplateError(f"{row.species}/{row.name} has no known version; nothing was removed")
    target = library.remove(row.name, row.species, row.version, root=root)
    return f"Removed {row.species}/{row.name} version {row.version}; it is now in {target}"


# ---- an image added to a registered template -------------------------------------------


def next_version(rows: Sequence[Row], row: Row) -> str:
    """The number after the largest numbered version of the template; "" without numbers."""
    numbers = [
        int(other.version) for other in rows
        if other.key[:2] == row.key[:2] and other.version.isdigit()
    ]
    return str(max(numbers) + 1) if numbers else ""


@dataclass(frozen=True)
class Addition:
    """What the "Add image" window holds for the template of a row."""

    file: str = ""
    modality: str = "T2w"
    name: str = ""
    first_name: str = ""
    source: str = ""
    license: str = ""
    references: str = ""  # one per line
    version: str = ""

    def _same(self, row: Row) -> List[Dict[str, Any]]:
        """The images of the template that have the modality of the new one."""
        items = row.metadata.get("underlays") or [{"contrast": row.metadata.get("suffix")}]
        wanted = self.modality.strip().lower()
        return [item for item in items if str(item.get("contrast")).lower() == wanted]

    def name_asked(self, row: Row) -> bool:
        return bool(self._same(row))

    def first_name_asked(self, row: Row) -> bool:
        return any(not item.get("name") for item in self._same(row))

    def missing(self, row: Row) -> List[str]:
        missing = [] if self.file.strip() else ["image"]
        modality = self.modality.strip()
        if not library.is_contrast(modality):
            missing.append("contrast (letters and digits)")
        if self.name_asked(row) and not self.name.strip():
            missing.append(f"name of the new {modality} image")
        if self.first_name_asked(row) and not self.first_name.strip():
            missing.append(f"name of the present {modality} image")
        if not self.version.strip():
            missing.append("new version")
        return missing

    def keywords(self, row: Row) -> Dict[str, Any]:
        """Build arguments for :func:`~brkraw_tmpl.library.new_version`."""
        image: Dict[str, Any] = {"file": self.file.strip(), "contrast": self.modality.strip()}
        if self.name_asked(row):
            image["name"] = self.name.strip()
        image.update({key: getattr(self, key) for key in ("source", "license") if getattr(self, key)})
        if _lines(self.references):
            image["references"] = _lines(self.references)
        return {
            "version": self.version.strip(), "species": row.species, "from_version": row.version,
            "add_image": image,
            "first_name": self.first_name.strip() if self.first_name_asked(row) else None,
        }


def run_add_image(
    row: Row, addition: Addition, root: Any = None,
) -> Tuple[Tuple[str, str, str], str]:
    """The key of the new version and the text to show."""
    with _collected() as texts:
        template = library.new_version(row.name, root=root, **addition.keywords(row))
    lines = [f"Added the image: {template.species}/{template.name} version {template.version}"]
    lines += [str(finding) for finding in template.findings] + texts
    return (template.species, template.name, str(template.version)), "\n".join(lines)


# ---- the registration form -------------------------------------------------------------


def _image_stem(path: str) -> str:
    """The file name of an image without ``.nii`` or ``.nii.gz``."""
    name = Path(path).name
    for ending in (".nii.gz", ".nii"):
        if name.lower().endswith(ending):
            return name[: -len(ending)]
    return Path(path).stem


def suggested_name(image: str) -> str:
    """A name from the file name of ``image``: its letters and digits, or nothing."""
    text = re.sub(r"[^A-Za-z0-9]+", "", _image_stem(image))
    try:
        return library._name(text)
    except TemplateError:
        return ""


def label_table_beside(image: str) -> str:
    """The one other file with the stem of ``image`` in the same folder, when it is a label table.

    Every file of that stem counts but images and folders, whatever it holds; with two or more
    the user chooses and none is opened. Called on the Tk thread when an image is chosen, so a
    file that is too large is not read.
    """
    stem = _image_stem(image)
    if not stem:
        return ""
    try:
        (path,) = (
            path
            for path in Path(image).parent.iterdir()
            if stem in (path.name, path.stem)
            and path != Path(image)
            and not path.name.lower().endswith(_IMAGE_ENDINGS)
            and not os.path.isdir(path)
        )
        if os.path.isfile(path) and os.stat(path).st_size <= _LARGEST_TABLE:
            read_labels(path)
            return str(path)
    except Exception:  # none, two or more, or no table: any file may lie there
        pass
    return ""


class Filled:
    """What the form filled itself from an image, so that it follows when the image changes.

    An empty entry is filled. An entry that the form wrote last is filled anew, and emptied
    when nothing fits. Every other entry is the user's and stays. Who wrote it decides, not
    what it says: the window calls :meth:`keep` at every change that it does not make itself.
    """

    def __init__(self) -> None:
        self._own: Set[str] = set()  # the entries that the form wrote last

    def keep(self, key: str) -> None:
        """The user wrote this entry, also when it says what the form had filled."""
        self._own.discard(key)

    def _fill(self, key: str, value: str, suggest: Callable[[], str]) -> str:
        if value.strip() and key not in self._own:
            return value
        self._own.add(key)
        return suggest()

    def name(self, name: str, images: Sequence[str]) -> str:
        """The name of the template, for its images as they are now."""
        return self._fill("name", name, lambda: suggested_name(images[0]) if images else "")

    def atlas(self, name: str, image: str, table: str) -> Tuple[str, str]:
        """The name and the label table of an atlas, for its image as it is now.

        Nothing fits a path without a file, as while a path is typed.
        """
        image = image.strip()
        there = os.path.isfile(image)
        return (
            self._fill("name", name, lambda: suggested_name(image) if there else ""),
            self._fill("table", table, lambda: label_table_beside(image) if there else ""),
        )


def contrast_note(contrast: str) -> str:
    """The note at the contrast field."""
    text = contrast.strip()
    return "not a BIDS name" if library.is_contrast(text) and text not in CONTRASTS else ""


def details_title(entries: "Entries", opened: bool) -> str:
    """The heading of the optional details, which names how many of them are filled."""
    filled = sum(bool(getattr(entries, key).strip()) for key in OPTIONAL_FIELDS)
    return f"Details ({filled} filled)" if filled and not opened else "Details (optional)"


@dataclass(frozen=True)
class ImageInfo:
    """What the form holds for one image; empty values are those of the template."""

    modality: Optional[str] = None  # None: the contrast of the template
    name: str = ""
    source: str = ""
    license: str = ""
    references: str = ""  # one per line

    @property
    def has_details(self) -> bool:
        return any(value.strip() for value in (self.source, self.license, self.references))


def _lines(text: str) -> List[str]:
    """Skip blank lines and trim leading and trailing blanks."""
    return [line.strip() for line in text.splitlines() if line.strip()]


@dataclass(frozen=True)
class Entries:
    """What the form holds."""

    images: Tuple[str, ...] = ()
    mask: str = ""
    atlases: Tuple[Tuple[str, str, str], ...] = ()  # (name, image, table)
    name: str = ""
    species: str = ""
    strain: str = ""
    age: str = ""
    weight: str = ""
    sex: str = ""
    version: str = ""
    suffix: str = "T2w"
    source: str = ""
    license: str = ""
    authors: str = ""  # one per line
    references: str = ""  # one per line
    image_info: Tuple[ImageInfo, ...] = ()  # in the order of ``images``
    default_image: int = 0  # the position of the image to show first

    def info(self, number: int) -> ImageInfo:
        return self.image_info[number] if number < len(self.image_info) else ImageInfo()

    def modality(self, number: int) -> str:
        own = self.info(number).modality
        return (self.suffix if own is None else own).strip()

    def name_asked(self, number: int) -> bool:
        """Whether the modality of this image occurs twice or more."""
        wanted = self.modality(number).lower()
        return sum(self.modality(i).lower() == wanted for i in range(len(self.images))) > 1

    def resolutions_only(self) -> bool:
        """Several files of one modality without names or own details: resolutions of one image."""
        numbers = range(len(self.images))
        return (
            len(numbers) > 1
            and len({self.modality(number).lower() for number in numbers}) == 1
            and not any(self.info(i).name.strip() or self.info(i).has_details for i in numbers)
        )

    def order(self) -> List[int]:
        """The positions of the images, the default first."""
        return sorted(range(len(self.images)), key=lambda number: number != self.default_image)

    def atlas_sources(self) -> List[AtlasSource]:
        return [
            AtlasSource(*(part.strip() for part in item))
            for item in self.atlases
            if any(part.strip() for part in item)
        ]

    def missing(self, numbers: Sequence[int] = ()) -> List[str]:
        """What a registration still needs, in the order of the form.

        ``numbers`` are those the form shows for ``atlases``; 1, 2, ... unless given.
        """
        missing = [] if self.images else ["image"]
        missing += [key for key in ("name", "species") if not getattr(self, key).strip()]
        contrasts = [self.modality(i) for i in range(len(self.images))] or [self.suffix.strip()]
        if not all(library.is_contrast(contrast) for contrast in contrasts):
            missing.append("contrast (letters and digits)")
        elif not self.resolutions_only():
            missing += [
                f"name of image {i + 1} ({self.modality(i)})" for i in range(len(self.images))
                if self.name_asked(i) and not self.info(i).name.strip()
            ]
        for number, atlas in zip(numbers or range(1, len(self.atlases) + 1), self.atlases):
            name, image, table = (part.strip() for part in atlas)
            if name or image or table:  # a box without any entry is no atlas
                parts = (("image", image), ("labels", table), ("name", name))
                missing += [f"atlas {number} {what}" for what, value in parts if not value]
        return missing

    def keywords(self) -> Dict[str, Any]:
        """Build arguments for :func:`~brkraw_tmpl.library.register`.

        Skip blank lines and trim leading and trailing blanks from each author and reference.
        """
        values: Dict[str, Any] = {key: getattr(self, key) or None for key in TEXT_FIELDS}
        for key in ("authors", "references"):
            values[key] = [line.strip() for line in getattr(self, key).splitlines() if line.strip()]
        values["version"] = self.version.strip() or None
        order = self.order()
        # An empty contrast is refused, not replaced.
        values["suffix"] = self.modality(order[0]) if order else self.suffix.strip()
        values["name"] = self.name.strip()
        values["species"] = self.species.strip()
        values["image"] = [self.images[number] for number in order]
        values["images"] = None
        if not self.resolutions_only() and (
            len(order) > 1 or any(self.info(number).has_details for number in order)
        ):
            values["image"], values["images"] = None, [self._item(number) for number in order]
        values["mask"] = self.mask.strip() or None
        values["atlases"] = self.atlas_sources()
        return values

    def _item(self, number: int) -> Dict[str, Any]:
        """One image for ``images`` of :func:`~brkraw_tmpl.library.register`."""
        info = self.info(number)
        item: Dict[str, Any] = {"file": self.images[number], "contrast": self.modality(number)}
        if self.name_asked(number) and info.name.strip():
            item["name"] = info.name.strip()
        item.update({key: getattr(info, key) for key in ("source", "license") if getattr(info, key)})
        if _lines(info.references):
            item["references"] = _lines(info.references)
        return item


@dataclass
class Preview:
    """The arrays of the orientation view, reoriented so that the axes point R, A, S."""

    image: np.ndarray
    sizes: Tuple[float, float, float]
    window: Tuple[float, float]
    mask: Optional[np.ndarray]
    atlases: Dict[str, np.ndarray]
    colors: Dict[str, Dict[int, Tuple[int, int, int]]]


@dataclass
class CheckResult:
    findings: List[Finding]
    preview: Optional[Preview]

    @property
    def passed(self) -> bool:
        return not any(finding.level == ERROR for finding in self.findings)


def _rgb(color: Optional[str]) -> Tuple[int, int, int]:
    if not color:
        return _UNKNOWN_COLOR
    return (int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16))


def _to_ras(data: np.ndarray, affine: np.ndarray) -> np.ndarray:
    return nib.orientations.apply_orientation(data, nib.orientations.io_orientation(affine))


def make_preview(inspection: Any) -> Preview:
    """The preview of inputs that passed :func:`~brkraw_tmpl.checks.inspect`."""
    first = inspection.images[0].image
    affine = np.asarray(first.affine, float)
    shape = tuple(int(n) for n in first.shape[:3])
    data = np.asanyarray(first.dataobj)
    while data.ndim > 3:
        data = data[..., 0]
    data = np.array(data, dtype=np.float32)  # in memory: the Tk thread reads no file
    finite = data[np.isfinite(data)]
    low, high = (np.percentile(finite, (1, 99)) if finite.size else (0.0, 1.0))
    orientation = nib.orientations.io_orientation(affine)
    sizes = [1.0, 1.0, 1.0]
    for axis, (target, _) in enumerate(orientation):
        sizes[int(target)] = float(voxel_sizes(affine)[axis])

    def onto_image(volume: Any) -> np.ndarray:
        values = volume.data
        source = np.asarray(volume.image.affine, float)
        if values.shape != shape or not np.allclose(source, affine):
            values = resample_nearest(values, source, shape, affine)
        return _to_ras(values, affine)

    return Preview(
        image=_to_ras(data, affine),
        sizes=(sizes[0], sizes[1], sizes[2]),
        window=(float(low), float(high)),
        mask=None if inspection.mask is None else onto_image(inspection.mask) != 0,
        atlases={volume.name: onto_image(volume) for volume in inspection.atlases},
        colors={
            volume.name: {label.number: _rgb(label.color) for label in volume.labels}
            for volume in inspection.atlases
        },
    )


def run_check(entries: Entries) -> CheckResult:
    """:func:`~brkraw_tmpl.checks.inspect` on the entries, errors first."""
    values = entries.keywords()
    mask, atlases = values["mask"], values["atlases"]
    if values["images"] is None:
        inspection = inspect(values["image"], mask, atlases)
        name_the_modality(inspection, values["suffix"])
    else:
        items = named_images(values["images"])
        inspection = inspect_images(
            [item["file"] for item in items], mask, atlases, [image_key(item) for item in items]
        )
    findings = sorted(inspection.findings, key=lambda finding: finding.level != ERROR)
    preview = None if inspection.failed else make_preview(inspection)
    return CheckResult(findings, preview)


def run_register(entries: Entries, root: Any = None) -> Tuple[str, str, str]:
    template = library.register(root=root, **entries.keywords())
    return (template.species, template.name, str(template.version))


class Form:
    """The state of the registration form."""

    def __init__(self) -> None:
        self.entries = Entries()
        self.result: Optional[CheckResult] = None
        self.orientation_ok = False
        self.registering = False  # while True the form is locked and stays open

    def can_edit(self) -> bool:
        """False while the registration runs: what is typed then would be lost."""
        return not self.registering

    def close_refusal(self) -> str:
        """Why the form is not closed now, or nothing."""
        return REGISTERING_TEXT if self.registering else ""

    def set(self, entries: Entries) -> None:
        """Take over what the form holds; any change voids the check."""
        if entries != self.entries:
            self.entries = entries
            self.result = None
            self.orientation_ok = False

    def start_check(self, entries: Entries) -> None:
        """Take over the entries of a new check; the earlier result is void from here on."""
        self.entries = entries
        self.result = None
        self.orientation_ok = False

    def checked(self, entries: Entries, result: CheckResult) -> bool:
        """Take over the result of a check; dropped when the entries changed meanwhile."""
        if entries != self.entries:
            return False
        self.result = result
        self.orientation_ok = False
        return True

    @property
    def dirty(self) -> bool:
        return self.entries != Entries()

    def can_check(self, busy: bool) -> bool:
        return not busy and bool(self.entries.images)

    def can_confirm(self) -> bool:
        return self.result is not None and self.result.preview is not None

    def can_register(self, busy: bool) -> bool:
        return (
            not busy and self.can_confirm() and self.result.passed
            and self.orientation_ok and not self.entries.missing()
        )

    def requires_text(self, numbers: Sequence[int] = ()) -> str:
        """One line that names at most three missing things; empty when all is there."""
        missing = self.entries.missing(numbers)
        more = f" and {len(missing) - 3} more" if len(missing) > 3 else ""
        return f"Requires: {', '.join(missing[:3])}{more}" if missing else ""

    def check_need(self, busy: bool) -> str:
        """Why "Check" is gray, or nothing."""
        if self.can_check(busy):
            return ""
        return RUNNING_NEED if busy else "Requires: image"

    def confirm_need(self, busy: bool) -> str:
        """Why the orientation cannot be confirmed now, or nothing."""
        if busy:
            return RUNNING_NEED
        return "" if self.can_confirm() else "Requires: a check without errors"

    def register_need(self, busy: bool, numbers: Sequence[int] = ()) -> str:
        """Why "Register" is gray, or nothing."""
        if self.can_register(busy):
            return ""
        if busy:
            return RUNNING_NEED
        return (
            self.requires_text(numbers) or self.confirm_need(busy)
            or "Requires: the orientation confirmed"
        )

    def findings_text(self) -> str:
        if self.result is None:
            return "" if self.entries.missing() else 'Not checked yet; press "Check".'
        if not self.result.findings:
            return "No findings."
        return "\n".join(str(finding) for finding in self.result.findings)


@dataclass
class Plane:
    title: str
    rgb: np.ndarray  # (height, width, 3), uint8, top row first
    left: str
    right: str
    top: str
    bottom: str


# title, horizontal axis, vertical axis, the slicing axis, letters left, right, top, bottom
_PLANES = (
    ("axial", 0, 1, 2, "L", "R", "A", "P"),
    ("coronal", 0, 2, 1, "L", "R", "S", "I"),
    ("sagittal", 1, 2, 0, "P", "A", "S", "I"),
)


def _inner(mask: np.ndarray) -> np.ndarray:
    """The voxels whose neighbors along every axis are inside too."""
    inner = mask.copy()
    for axis in range(mask.ndim):
        for step in (1, -1):
            moved = np.roll(mask, step, axis)
            edge = [slice(None)] * mask.ndim
            edge[axis] = 0 if step == 1 else -1
            moved[tuple(edge)] = False
            inner &= moved
    return inner


def outline(mask: np.ndarray) -> np.ndarray:
    """The voxels of the mask that touch the outside."""
    mask = np.asarray(mask) != 0
    return mask & ~_inner(mask)


def _middle(shape: Sequence[int], mask: Optional[np.ndarray]) -> List[int]:
    """The voxel in the middle of the mask, else (no mask, or an empty one) of the grid."""
    if mask is not None and mask.any():
        return [int((index.min() + index.max()) // 2) for index in np.nonzero(mask)[:3]]
    return [int(n) // 2 for n in shape[:3]]


def planes(preview: Preview, atlas: Optional[str] = None, side: int = PLANE_SIDE) -> List[Plane]:
    """Three planes through the middle of the mask (else of the image), at most ``side`` pixels."""
    side = max(1, min(int(side), PLANE_SIDE))
    shape = preview.image.shape
    center = _middle(shape, preview.mask)
    low, high = preview.window
    result = []
    for title, across, up, through, left, right, top, bottom in _PLANES:
        def cut(volume: np.ndarray) -> np.ndarray:
            return np.take(volume, center[through], axis=through).T[::-1]

        wide, tall = shape[across] * preview.sizes[across], shape[up] * preview.sizes[up]
        scale = side / max(wide, tall)
        width = min(side, max(1, int(round(wide * scale))))
        height = min(side, max(1, int(round(tall * scale))))
        rows = (np.arange(height) * shape[up]) // height
        columns = (np.arange(width) * shape[across]) // width

        def shown(volume: np.ndarray) -> np.ndarray:
            return cut(volume)[np.ix_(rows, columns)]

        gray = np.nan_to_num((shown(preview.image) - low) / max(high - low, 1e-12))
        rgb = np.repeat((np.clip(gray, 0, 1) * 255)[:, :, None], 3, axis=2)
        if atlas in preview.atlases:
            labels = shown(preview.atlases[atlas])
            for number in np.unique(labels):
                if number:
                    color = preview.colors[atlas].get(int(number), _UNKNOWN_COLOR)
                    where = labels == number
                    rgb[where] = (1 - ATLAS_ALPHA) * rgb[where] + ATLAS_ALPHA * np.array(color)
        if preview.mask is not None:
            rgb[outline(shown(preview.mask))] = MASK_COLOR
        result.append(Plane(title, rgb.astype(np.uint8), left, right, top, bottom))
    return result


# ---- opening in the viewer -------------------------------------------------------------


@dataclass
class OpenData:
    """The selected underlay and its layers, read into memory."""

    title: str
    image: np.ndarray
    affine: np.ndarray
    mask: Optional[np.ndarray] = None
    mask_affine: Optional[np.ndarray] = None
    atlases: Dict[str, Tuple[np.ndarray, np.ndarray, List[Any]]] = field(default_factory=dict)


def load_open(row: Row, resolution: int = 0, root: Any = None) -> OpenData:
    """Verify the selected underlay and all its layers before loading them."""
    template = library.load(row.name, row.species, row.version, root=root)
    filename = template.metadata["images"][resolution]
    files = [filename]
    if template.metadata.get("mask"):
        files.append(template.metadata["mask"])
    for item in template.metadata.get("atlases", {}).values():
        files.extend((item["image"], item["labels"]))
    for name in files:
        finding = library._verify_file(template, name)
        if finding:
            raise TemplateError("nothing was opened: " + finding.message)
    image = nib.load(str(template.path / filename))
    data = OpenData(f"template {row.species}/{row.name} {row.version}",
                    np.asarray(image.dataobj), np.array(image.affine, float))
    if template.mask_path is not None:
        data.mask, data.mask_affine = library._read_layer(template.mask_path)
    for name, atlas in template.atlases.items():
        values, place = library._read_layer(atlas.image_path)
        data.atlases[name] = (values, place, atlas.labels)
    return data


@dataclass
class Opened:
    """What the window added to the viewer."""

    data: OpenData
    mode: str  # "derived" or "external"
    mask_id: Optional[str] = None
    atlas_id: Optional[str] = None
    atlas: Optional[str] = None
    arrived: bool = False  # the viewer announced the image
    lost: bool = False  # another image was shown or this one closed; our layers went with it
    covered: bool = False  # a derived image of somebody else lies on the external image
    tokens: List[Any] = field(default_factory=list)
    on_lost: Optional[Callable[["Opened"], None]] = None  # told when ``lost`` becomes true

    @property
    def ours(self) -> bool:
        """True while the shown image is the one this window opened, whatever its title."""
        return not (self.lost or self.covered)

    def watch(self, api: Any) -> None:
        """Follow the viewer's events; what this window opened is not known by its title.

        Events before the image arrives are our own call closing what was shown. When the image
        goes afterwards, its layers are removed, the events are left at once and ``on_lost``
        is called.
        """
        own = "derived_shown" if self.mode == "derived" else "external_opened"

        def follow(event: str) -> Callable[..., None]:
            def seen(**_payload: Any) -> None:
                if not self.arrived:
                    self.arrived = event == own
                elif self.mode == "external" and event.startswith("derived_"):
                    self.covered = event == "derived_shown"
                else:
                    self.lost = True
                    self.remove_layers(api)
                    self.release(api)
                    if self.on_lost is not None:
                        self.on_lost(self)

            return seen

        self.tokens = [
            api.events.subscribe(event, follow(event))
            for event in ("external_opened", "external_closed", "derived_shown", "derived_closed")
        ]

    def remove_layers(self, api: Any) -> None:
        _remove_layer(api, self.atlas_id)
        _remove_layer(api, self.mask_id)
        self.atlas_id = self.mask_id = None

    def release(self, api: Any) -> None:
        tokens, self.tokens = self.tokens, []
        for token in tokens:
            api.events.unsubscribe(token)


def _on_grid(api: Any, values: np.ndarray, affine: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``values`` on the grid the viewer shows, by nearest neighbor."""
    shown, target = api.layers.get_image(copy=False)
    while values.ndim > 3:
        values = values[..., 0]
    return resample_nearest(values, affine, shown.shape[:3], target), target


def _add_layer(api: Any, values: np.ndarray, affine: np.ndarray, name: str, alpha: float) -> str:
    return api.layers.add_overlay(
        values, affine, name=name, kind="label", alpha=alpha,
        layer_id=f"brkraw-tmpl-{uuid.uuid4().hex}",
    )


def _remove_layer(api: Any, layer_id: Optional[str]) -> None:
    if layer_id is not None:
        try:
            api.layers.remove_overlay(layer_id)
        except ValueError:  # the viewer dropped it already
            pass


def _one_line(name: str) -> str:
    """``name`` as it is, only with each tab or line break as one space."""
    return re.sub(r"\r\n|[\t\r\n]", " ", name)


def set_atlas(api: Any, opened: Opened, name: str) -> None:
    """Show this atlas as the one label layer, in place of the one shown."""
    if not opened.ours:
        raise TemplateError("the template is not shown any more; open it again")
    values, affine, labels = opened.data.atlases[name]
    values, target = _on_grid(api, values, affine)
    values = values.astype(np.int32)
    _remove_layer(api, opened.atlas_id)
    opened.atlas_id, opened.atlas = None, None
    opened.atlas_id = _add_layer(api, values, target, name, ATLAS_ALPHA)
    opened.atlas = name
    present = {int(number) for number in np.unique(values) if number > 0}
    for label in labels:
        if label.number in present:
            api.set_label_name(opened.atlas_id, label.number, _one_line(label.name))
            api.set_label_color(opened.atlas_id, label.number, _rgb(label.color))


def open_refusal(api: Any, dataset_path: Any) -> str:
    """Why nothing may be opened now, else "".

    ``open_external`` closes a dataset, so one that is open without a chosen scan is refused.
    """
    if dataset_path is not None and api.scan_identity() is None:
        return CHOOSE_SCAN_TEXT
    return ""


def foreign_external(api: Any, opened: Optional[Opened]) -> str:
    """The name of a shown external image that this window did not open, else "".

    An image opened by somebody else since is foreign, also under the same title.
    """
    identity = api.scan_identity()
    if identity is None or "external" not in identity:
        return ""
    name = str(identity["external"])
    ours = (
        opened is not None and opened.mode == "external" and opened.ours
        and opened.data.title == name
    )
    return "" if ours else name


def replace_question(name: str) -> str:
    return (
        f"The viewer shows the external image {name!r}, which this window did not open.\n"
        "Replace it with the template?"
    )


def open_in_viewer(
    api: Any, data: OpenData, dataset_path: Any = None, replace: bool = False
) -> Opened:
    """The image with ``show_derived`` over an open dataset, else with ``open_external``.

    What the window showed before is closed first. ``replace`` is the user's yes to
    :func:`replace_question`.
    """
    refusal = open_refusal(api, dataset_path)
    if not refusal and not replace:
        name = foreign_external(api, None)
        refusal = replace_question(name) if name else ""
    if refusal:
        raise TemplateError(refusal)
    identity = api.scan_identity()
    dataset = identity is not None and "external" not in identity
    opened = Opened(data, "derived" if dataset else "external")
    opened.watch(api)
    try:
        if dataset:
            api.show_derived(data.image, data.affine, name=data.title)
        else:
            api.open_external(data.image, data.affine, name=data.title)
        if not opened.arrived:  # the user declined the viewer's own question
            raise TemplateError("the viewer kept what it shows")
    except BaseException:
        opened.release(api)
        raise
    mask = None  # on the shown grid
    try:
        if data.mask is not None:
            values, target = _on_grid(api, data.mask, data.mask_affine)
            opened.mask_id = _add_layer(
                api, outline(values).astype(np.uint8), target, "mask", 1.0
            )
            mask = values
            if np.any(values):
                api.set_label_name(opened.mask_id, 1, "mask outline")
                api.set_label_color(opened.mask_id, 1, MASK_COLOR)
        if data.atlases:
            set_atlas(api, opened, next(iter(data.atlases)))
    except BaseException:
        close_in_viewer(api, opened)
        raise
    _center_crosshair(api, mask)
    return opened


def _center_crosshair(api: Any, mask: Optional[np.ndarray]) -> None:
    """Put the crosshair in the middle of the template; a viewer that refuses is left as it is."""
    try:
        shown = api.layers.get_image(copy=False)[0]
        api.view.crosshair = tuple(_middle(shown.shape, mask))
    except Exception:  # the template stays open and nothing is said
        pass


def close_refusal(opened: Optional[Opened]) -> str:
    """Why "Close" may do nothing now, else "".

    Closing the external template would take a derived image of somebody else with it.
    """
    covering = opened is not None and opened.mode == "external" and opened.covered
    if covering and not opened.lost:
        return COVERED_TEXT
    return ""


def close_in_viewer(api: Any, opened: Opened) -> None:
    """Take away exactly what :func:`open_in_viewer` and :func:`set_atlas` added.

    An image that somebody else opened since stays.
    """
    opened.remove_layers(api)
    ours = opened.ours
    opened.release(api)
    if not ours:
        return
    if opened.mode == "derived":
        if api.derived_name == opened.data.title:
            api.close_derived()
    else:
        identity = api.scan_identity()
        if identity is not None and identity.get("external") == opened.data.title:
            api.close_external()
