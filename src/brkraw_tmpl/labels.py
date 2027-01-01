"""Label tables: read the common kinds, write BIDS ``dseg.tsv``.

The written table follows BIDS 1.11.2: ``src/derivatives/imaging.md``, "Common image-derived
labels", and in the schema (2.0.1)
``rules.tabular_data.derivatives.common_derivatives.SegmentationLookup``:
``index`` and ``name`` are required, ``abbreviation`` and ``color`` (hexadecimal) optional.
``hemisphere`` (``L`` or ``R``) is an added column of this library.
"""

from __future__ import annotations

import colorsys
import csv
import io
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional, Sequence, Union

from .errors import TemplateError

_ITKSNAP = re.compile(
    r'^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+(\d+)\s+(\d+)\s+"(.*)"\s*$'
)
_FREESURFER = re.compile(r"^\s*(\d+)\s+([^\s\",]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
_SIDE = re.compile(r"(?:[\s_.\-]+|\s*\()(left|right|l|r)\)?$", re.IGNORECASE)
_NUMBER_COLUMNS = ("index", "id", "number", "label", "value")
_EMPTY = ("", "n/a")


@dataclass(frozen=True)
class Label:
    """One region: number in the label image, name, color and, if known, the side."""

    number: int
    name: str
    color: Optional[str] = None
    hemisphere: Optional[str] = None
    abbreviation: Optional[str] = None


def read_labels(path: Union[str, Path]) -> List[Label]:
    """Read a label table; its kind is recognized from the content, not the file ending.

    Known kinds: ITK-SNAP description file, FreeSurfer color table, BIDS ``dseg.tsv``,
    CSV with a header and JSON ``{number: name}``. Every label gets a color. A hemisphere
    comes from a ``hemisphere`` column, or from the names when all of them end in a side.
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise TemplateError(f"label table {path}: cannot read it as UTF-8 text ({exc})") from exc
    if text.lstrip().startswith("{"):
        labels = _read_json(path, text)
    else:
        first = next(
            (line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")),
            None,
        )
        if first is None:
            raise TemplateError(f"label table {path}: it holds no label")
        if _ITKSNAP.match(first):
            labels = _read_itksnap(path, text)
        elif _FREESURFER.match(first):
            labels = _read_freesurfer(path, text)
        else:
            labels = _read_delimited(path, text, first)
    if not labels:
        raise TemplateError(f"label table {path}: it holds no label")
    seen = set()
    for label in labels:
        if label.number in seen:
            raise TemplateError(f"label table {path}: number {label.number} is listed twice")
        seen.add(label.number)
    labels = sorted(labels, key=lambda item: item.number)
    return _complete(labels)


def _unreadable(path: Path, number: int, why: str) -> TemplateError:
    return TemplateError(f"label table {path}: line {number} is unreadable: {why}")


def _rgb(path: Path, line: int, values: Sequence[str]) -> str:
    try:
        parts = [int(value) for value in values]
    except ValueError:
        raise _unreadable(path, line, "a color value is not a whole number") from None
    if any(part < 0 or part > 255 for part in parts):
        raise _unreadable(path, line, "color values must be 0 to 255")
    return "#{:02x}{:02x}{:02x}".format(*parts)


def _data_lines(text: str):
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip() and not line.lstrip().startswith("#"):
            yield number, line


def _read_itksnap(path: Path, text: str) -> List[Label]:
    labels = []
    for number, line in _data_lines(text):
        match = _ITKSNAP.match(line)
        if not match:
            raise _unreadable(path, number, 'expected IDX R G B A VIS MSH "NAME"')
        index = int(match.group(1))
        name = match.group(8).strip()
        if index == 0 and name == "Clear Label":
            continue
        labels.append(_label(path, number, index, name, _rgb(path, number, match.group(2, 3, 4))))
    return labels


def _read_freesurfer(path: Path, text: str) -> List[Label]:
    labels = []
    for number, line in _data_lines(text):
        match = _FREESURFER.match(line)
        if not match:
            raise _unreadable(path, number, "expected number name R G B A")
        color = _rgb(path, number, match.group(3, 4, 5))
        labels.append(_label(path, number, int(match.group(1)), match.group(2), color))
    return labels


def _read_json(path: Path, text: str) -> List[Label]:
    try:
        pairs = json.loads(text, object_pairs_hook=list)
    except json.JSONDecodeError as exc:
        raise _unreadable(path, exc.lineno, exc.msg) from None
    labels = []
    for key, name in pairs:
        line = next((n for n, s in enumerate(text.splitlines(), 1) if f'"{key}"' in s), 1)
        if not re.fullmatch(r"\s*\d+\s*", key) or not isinstance(name, str):
            raise _unreadable(path, line, 'expected "number": "name"')
        labels.append(_label(path, line, int(key), name.strip(), None))
    return labels


def _read_delimited(path: Path, text: str, first: str) -> List[Label]:
    delimiter = "\t" if "\t" in first else ","
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=delimiter,
        quoting=csv.QUOTE_NONE if delimiter == "\t" else csv.QUOTE_MINIMAL,
    )
    header: Optional[List[str]] = None
    labels = []
    for row in reader:
        line = reader.line_num
        if not any(cell.strip() for cell in row) or row[0].lstrip().startswith("#"):
            continue
        if header is None:
            header = [cell.strip().lower() for cell in row]
            number_column = next((c for c in _NUMBER_COLUMNS if c in header), None)
            if number_column is None or "name" not in header:
                raise _unreadable(
                    path,
                    line,
                    "not a known label table (ITK-SNAP, FreeSurfer, dseg.tsv, csv with the "
                    "columns index and name, or JSON)",
                )
            continue
        if len(row) != len(header):
            raise _unreadable(path, line, f"{len(row)} fields where the header has {len(header)}")
        cells = {key: value.strip() for key, value in zip(header, row)}
        try:
            index = int(cells[number_column])
        except ValueError:
            raise _unreadable(path, line, f"{number_column!r} is not a whole number") from None
        color = None
        if cells.get("color", "").lower() not in _EMPTY:
            color = cells["color"].lower()
            if not color.startswith("#"):
                color = "#" + color
            if not re.fullmatch(r"#[0-9a-f]{6}", color):
                raise _unreadable(path, line, "color must be #rrggbb")
        elif all(cells.get(key, "").lower() not in _EMPTY for key in ("r", "g", "b")):
            color = _rgb(path, line, [cells["r"], cells["g"], cells["b"]])
        side = None
        value = cells.get("hemisphere", "").lower()
        if value not in _EMPTY:
            side = {"l": "L", "left": "L", "r": "R", "right": "R"}.get(value)
            if side is None:
                raise _unreadable(path, line, "hemisphere must be L or R")
        abbreviation = cells.get("abbreviation", "")
        label = _label(path, line, index, cells["name"], color)
        labels.append(
            replace(
                label,
                hemisphere=side,
                abbreviation=None if abbreviation.lower() in _EMPTY else abbreviation,
            )
        )
    return labels


def _label(path: Path, line: int, number: int, name: str, color: Optional[str]) -> Label:
    if number < 0:
        raise _unreadable(path, line, "a label number cannot be negative")
    name = " ".join(name.split()) if re.search(r"[\t\r\n]", name) else name.strip()
    if not name:
        raise _unreadable(path, line, "the name is empty")
    return Label(number=number, name=name, color=color)


def default_color(number: int) -> str:
    """A stable, well separated color for a label without one."""
    red, green, blue = colorsys.hsv_to_rgb((number * 0.618033988749895) % 1.0, 0.65, 0.95)
    return "#{:02x}{:02x}{:02x}".format(round(red * 255), round(green * 255), round(blue * 255))


def _complete(labels: List[Label]) -> List[Label]:
    regions = [label for label in labels if label.number != 0]
    from_names = (
        bool(regions)
        and all(label.hemisphere is None for label in labels)
        and all(_SIDE.search(label.name) for label in regions)
    )
    out = []
    for label in labels:
        side = label.hemisphere
        if from_names and label.number != 0:
            match = _SIDE.search(label.name)
            side = match.group(1)[0].upper()
        color = label.color or default_color(label.number)
        out.append(replace(label, color=color, hemisphere=side))
    return out


def format_tsv(labels: Sequence[Label]) -> str:
    """The BIDS ``dseg.tsv`` text of a table; missing values are ``n/a``."""
    columns = ["index", "name"]
    if any(label.abbreviation for label in labels):
        columns.append("abbreviation")
    columns.append("color")
    if any(label.hemisphere for label in labels):
        columns.append("hemisphere")
    lines = ["\t".join(columns)]
    for label in labels:
        values = {
            "index": str(label.number),
            "name": label.name,
            "abbreviation": label.abbreviation,
            "color": label.color,
            "hemisphere": label.hemisphere,
        }
        lines.append("\t".join(values[column] or "n/a" for column in columns))
    return "\n".join(lines) + "\n"
