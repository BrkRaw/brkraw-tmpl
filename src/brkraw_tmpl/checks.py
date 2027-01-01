"""Checks of image, mask and atlases before anything is written."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import nibabel as nib
import numpy as np

from .errors import ERROR, WARNING, Finding, TemplateError
from .labels import Label, read_labels

LEFT_RIGHT_NOTE = (
    "Left and right mixed up cannot be detected by any check: compare a known one-sided "
    "structure by eye."
)
_GRID_TOLERANCE = 0.05  # of the smallest voxel size
_LARGEST_LABEL = 2**31 - 1


@dataclass(frozen=True)
class AtlasSource:
    """An atlas to register: its name, its label image and its label table."""

    name: str
    image: Union[str, Path]
    labels: Union[str, Path]


@dataclass(eq=False)
class Volume:
    """An input image that passed reading."""

    path: Path
    image: Any
    what: str
    grid: int = 0
    data: Optional[np.ndarray] = None  # whole numbers, for mask and atlases
    labels: List[Label] = field(default_factory=list)
    name: str = ""


@dataclass
class Inspection:
    """What the checks read, so that registration does not read it again."""

    findings: List[Finding]
    images: List[Volume]
    mask: Optional[Volume]
    atlases: List[Volume]
    grids: List[Tuple[Tuple[int, int, int], np.ndarray]]

    @property
    def failed(self) -> bool:
        return any(finding.level == ERROR for finding in self.findings)


def voxel_sizes(affine: np.ndarray) -> np.ndarray:
    return np.sqrt((affine[:3, :3] ** 2).sum(axis=0))


def _corners(shape: Sequence[int], affine: np.ndarray, edge: float) -> np.ndarray:
    ranges = [(-edge, size - 1 + edge) for size in shape]
    points = np.array([(*index, 1.0) for index in itertools.product(*ranges)])
    return (points @ affine.T)[:, :3]


def _same_grid(a, b) -> bool:
    if a[0] != b[0]:
        return False
    limit = _GRID_TOLERANCE * min(voxel_sizes(a[1]).min(), voxel_sizes(b[1]).min())
    distance = np.linalg.norm(_corners(a[0], a[1], 0.0) - _corners(b[0], b[1], 0.0), axis=1)
    return bool(distance.max() <= limit)


def _same_voxel_size(a, b) -> bool:
    za, zb = voxel_sizes(a[1]), voxel_sizes(b[1])
    return bool(np.all(np.abs(za - zb) <= 0.01 * np.minimum(za, zb)))


def _other_resolution(a, b) -> bool:
    """Same space at another voxel size: same axis directions and same field of view."""
    if _same_voxel_size(a, b):
        return False
    da = a[1][:3, :3] / voxel_sizes(a[1])
    db = b[1][:3, :3] / voxel_sizes(b[1])
    if np.any((da * db).sum(axis=0) < 0.999):
        return False
    limit = max(voxel_sizes(a[1]).max(), voxel_sizes(b[1]).max())
    distance = np.linalg.norm(_corners(a[0], a[1], 0.5) - _corners(b[0], b[1], 0.5), axis=1)
    return bool(distance.max() <= limit)


def resample_nearest(
    data: np.ndarray, affine: np.ndarray, shape: Sequence[int], target: np.ndarray
) -> np.ndarray:
    """Nearest-neighbor values of ``data`` at the voxel centers of another grid."""
    matrix = np.linalg.inv(affine) @ target
    out = np.zeros(tuple(shape), dtype=data.dtype)
    i, j = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    for k in range(shape[2]):
        index = [
            np.rint(matrix[a, 0] * i + matrix[a, 1] * j + matrix[a, 2] * k + matrix[a, 3]).astype(int)
            for a in range(3)
        ]
        inside = np.ones(i.shape, dtype=bool)
        for a in range(3):
            inside &= (index[a] >= 0) & (index[a] < data.shape[a])
        plane = out[:, :, k]
        plane[inside] = data[index[0][inside], index[1][inside], index[2][inside]]
    return out


def _orientation(volume: Volume, findings: List[Finding]) -> None:
    header = volume.image.header
    codes = "".join(str(code) for code in nib.aff2axcodes(volume.image.affine))
    shown = f"{volume.what} ({volume.path.name}, axes {codes})"
    sform, sform_code = header.get_sform(coded=True)
    qform, qform_code = header.get_qform(coded=True)
    problems = []
    if not sform_code and not qform_code:
        problems.append("has no orientation: sform and qform are both unset")
    elif not sform_code:
        problems.append("has no sform (code 0)")
    elif not qform_code:
        problems.append("has no qform (code 0)")
    elif not np.allclose(sform, qform, atol=_GRID_TOLERANCE * voxel_sizes(volume.image.affine).min()):
        problems.append("has sform and qform that differ")
    if codes not in ("RAS", "LAS"):
        problems.append("has an unusual orientation (RAS or LAS is usual)")
    for problem in problems:
        findings.append(Finding(WARNING, f"{shown} {problem}. {LEFT_RIGHT_NOTE}"))


def _read(path: Union[str, Path], what: str, findings: List[Finding], labels: bool) -> Optional[Volume]:
    path = Path(path).expanduser()

    def refuse(why: str) -> None:
        findings.append(Finding(ERROR, f"{what} ({path}): {why}"))

    if not path.is_file():
        refuse("no such file")
        return None
    try:
        image = nib.load(str(path))
        if not isinstance(image, nib.Nifti1Image):
            refuse("not a single-file NIfTI image (.nii or .nii.gz); convert it first")
            return None
        data = np.asanyarray(image.dataobj)
    except Exception as exc:  # nibabel, gzip and zlib raise many types for a bad file
        refuse(f"cannot be read as an image ({exc})")
        return None
    affine = image.affine
    if data.ndim < 3:
        refuse("has fewer than three dimensions")
        return None
    if not np.all(np.isfinite(affine)) or abs(np.linalg.det(affine[:3, :3])) < 1e-12:
        refuse("has an affine that cannot be inverted")
        return None
    if data.dtype.kind not in "biuf":
        refuse("does not hold plain numbers (RGB and complex images are not supported)")
        return None
    volume = Volume(path=path, image=image, what=what)
    if labels:
        if any(size != 1 for size in data.shape[3:]):
            refuse("holds more than one volume; a mask or label image must be 3D")
            return None
        data = data.reshape(data.shape[:3])
        if data.dtype.kind == "f" and not (np.all(np.isfinite(data)) and np.all(data == np.rint(data))):
            refuse("holds values that are not whole numbers; resample with nearest neighbor")
            return None
        if data.size and (data.min() < 0 or data.max() > _LARGEST_LABEL):
            refuse("holds negative or too large values for labels")
            return None
        volume.data = data.astype(np.int32)
    return volume


def inspect(
    image: Union[str, Path, Sequence[Union[str, Path]]],
    mask: Optional[Union[str, Path]] = None,
    atlases: Sequence[Any] = (),
) -> Inspection:
    """Read every input and collect the findings; nothing is written."""
    findings: List[Finding] = []
    paths = [image] if isinstance(image, (str, Path)) else list(image or [])
    if not paths:
        findings.append(Finding(ERROR, "no template image was given"))
    images = []
    for position, path in enumerate(paths):
        what = "image" if position == 0 else f"image {position + 1}"
        volume = _read(path, what, findings, labels=False)
        if volume is not None:
            images.append(volume)
    mask_volume = None
    if mask is not None:
        mask_volume = _read(mask, "mask", findings, labels=True)
    volumes = []
    for source in atlases:
        source = atlas_source(source)
        volume = _read(source.image, f"atlas {source.name}", findings, labels=True)
        try:
            table = read_labels(source.labels)
        except TemplateError as exc:
            findings.append(Finding(ERROR, f"atlas {source.name}: {exc}"))
            table = None
        if volume is not None and table is not None:
            volume.name, volume.labels = source.name, table
            volumes.append(volume)

    grids: List[Tuple[Tuple[int, int, int], np.ndarray]] = []
    everything = images + ([mask_volume] if mask_volume else []) + volumes
    for volume in everything:
        grid = (tuple(int(n) for n in volume.image.shape[:3]), np.asarray(volume.image.affine, float))
        match = next((n for n, known in enumerate(grids) if _same_grid(grid, known)), None)
        if match is None:
            new = not grids or (
                _other_resolution(grid, grids[0])
                and not any(_same_voxel_size(grid, known) for known in grids)
            )
            if not new:
                findings.append(
                    Finding(
                        ERROR,
                        f"{volume.what} ({volume.path.name}) is not on the grid of "
                        f"{everything[0].what}: shape {grid[0]} against {grids[0][0]}, or another "
                        "affine; resample it to the template grid",
                    )
                )
                volume.grid = -1
                continue
            if grids:
                sizes = " x ".join(f"{size:g}" for size in voxel_sizes(grid[1]))
                findings.append(
                    Finding(
                        WARNING,
                        f"{volume.what} has another resolution ({sizes} mm) in the same space; "
                        "it is kept as a further resolution",
                    )
                )
            grids.append(grid)
            match = len(grids) - 1
        elif volume in images and any(other.grid == match for other in images[: images.index(volume)]):
            findings.append(Finding(ERROR, f"{volume.what} has the same grid as another image"))
        volume.grid = match

    for volume in images:
        _orientation(volume, findings)
    if images:
        for volume in ([mask_volume] if mask_volume else []) + volumes:
            if volume.grid < 0 or volume.grid != images[0].grid:
                _orientation(volume, findings)

    if mask_volume is not None:
        values = np.unique(mask_volume.data)
        if not np.any(values != 0):
            findings.append(Finding(ERROR, "the mask is empty; give a mask with voxels, or none"))
        elif not np.all(np.isin(values, (0, 1))):
            findings.append(
                Finding(WARNING, "the mask holds values other than 0 and 1; all nonzero voxels count")
            )

    for volume in volumes:
        present = [int(n) for n in np.unique(volume.data) if n != 0]
        if not present:
            findings.append(Finding(ERROR, f"{volume.what} has no labeled voxel"))
            continue
        named = {label.number for label in volume.labels}
        unnamed = [n for n in present if n not in named]
        if unnamed:
            findings.append(
                Finding(ERROR, f"{volume.what}: labels without a name in the table: {_some(unnamed)}")
            )
        unused = [n for n in sorted(named) if n != 0 and n not in set(present)]
        if unused:
            findings.append(
                Finding(WARNING, f"{volume.what}: names without a voxel in the image: {_some(unused)}")
            )
        if mask_volume is None or not mask_volume.data.any() or min(volume.grid, mask_volume.grid) < 0:
            continue
        inside = mask_volume.data
        if volume.grid != mask_volume.grid:
            inside = resample_nearest(
                inside, mask_volume.image.affine, volume.data.shape, volume.image.affine
            )
        labeled = volume.data != 0
        outside = int(np.count_nonzero(labeled & (inside == 0)))
        if outside:
            share = 100.0 * outside / int(np.count_nonzero(labeled))
            findings.append(
                Finding(WARNING, f"{volume.what}: {share:.2f}% of its voxels are outside the mask")
            )
    return Inspection(findings, images, mask_volume, volumes, grids)


def _some(numbers: Sequence[int]) -> str:
    shown = ", ".join(str(n) for n in numbers[:10])
    return shown if len(numbers) <= 10 else f"{shown} and {len(numbers) - 10} more"


def atlas_source(value: Any) -> AtlasSource:
    """Accept an :class:`AtlasSource`, a mapping or a (name, image, labels) sequence."""
    if isinstance(value, AtlasSource):
        return value
    try:
        if isinstance(value, dict):
            return AtlasSource(**value)
        return AtlasSource(*value)
    except TypeError:
        raise TemplateError("an atlas needs exactly name, image and labels") from None


def check(
    image: Union[str, Path, Sequence[Union[str, Path]]],
    mask: Optional[Union[str, Path]] = None,
    atlases: Sequence[Any] = (),
) -> List[Finding]:
    """The findings for these inputs, without writing anything.

    Errors stop a registration; warnings do not. Swapped left and right cannot be detected.
    """
    return inspect(image, mask, atlases).findings
