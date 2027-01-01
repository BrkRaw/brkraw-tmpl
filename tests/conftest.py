"""Small images made by the tests; no template or atlas of anybody is used."""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

finished = 0


def pytest_runtest_logfinish(nodeid, location):
    """Count each finished test, so a suite run in parts can be checked against the whole."""
    global finished
    finished += 1


def pytest_sessionfinish(session, exitstatus):
    """Write the number of finished tests where the check asks for it."""
    if path := os.environ.get("GILJOBY_TEST_COUNT"):
        Path(path).write_text(str(finished))


def pytest_terminal_summary(terminalreporter):
    """On GitHub, name every failed test in error annotations, which are public unlike the log."""
    failed = terminalreporter.stats.get("failed", []) + terminalreporter.stats.get("error", [])
    if os.environ.get("GITHUB_ACTIONS") != "true" or not failed:
        return
    entries = []
    for report in failed:
        crash = getattr(report.longrepr, "reprcrash", None)
        lines = str(crash.message if crash else report.longrepr).strip().splitlines() or [""]
        # The first line has the assert message. Without a crash line it may be a path: left out.
        error = lines[-1] if not crash or len(lines) == 1 else f"{lines[0][:98]} ... {lines[-1]}"
        entries.append(f"{report.nodeid}: {error[:200]}")
    size = -(-len(entries) // 10)  # GitHub shows at most 10 annotations of a step
    for start in range(0, len(entries), size):
        text = "\n".join(entries[start:start + size])
        text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        terminalreporter.write_line(f"::error ::{text}")


def write_image(path, data, voxel=1.0, affine=None):
    """A NIfTI file centered on the world origin, with sform and qform set."""
    if affine is None:
        affine = np.diag([voxel, voxel, voxel, 1.0])
        affine[:3, 3] = [-(n - 1) * voxel / 2 for n in data.shape[:3]]
    image = nib.Nifti1Image(data, affine)
    image.set_sform(affine, code=1)
    image.set_qform(affine, code=1)
    nib.save(image, str(path))
    return path


@pytest.fixture
def inputs(tmp_path):
    folder = tmp_path / "originals"
    folder.mkdir()
    image = np.arange(8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8) / 7
    mask = np.zeros((8, 8, 8), np.uint8)
    mask[1:7, 1:7, 1:7] = 1
    atlas = np.zeros((8, 8, 8), np.int16)
    atlas[1:4, 1:7, 1:7] = 1
    atlas[4:7, 1:7, 1:7] = 2
    table = folder / "labels.json"
    table.write_text('{"1": "cortex", "2": "thalamus"}', encoding="utf-8")
    return {
        "image": write_image(folder / "image.nii.gz", image),
        "mask": write_image(folder / "mask.nii", mask),
        "atlases": [("regions", write_image(folder / "atlas.nii.gz", atlas), table)],
        "folder": folder,
    }


@pytest.fixture
def library(tmp_path):
    return tmp_path / "library"


def make_bids_dataset(target):
    """A derivative dataset with two template folders side by side, made from small images.

    For the BIDS validator: ``python tests/conftest.py NEW_FOLDER``.
    """
    import brkraw_tmpl

    target = Path(target)
    target.mkdir(parents=True)
    data = np.arange(8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8)
    mask = np.zeros((8, 8, 8), np.uint8)
    mask[1:7, 1:7, 1:7] = 1
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        image = write_image(work / "image.nii.gz", data)
        layer = write_image(work / "mask.nii.gz", mask)
        table = work / "labels.json"
        table.write_text('{"1": "brain"}', encoding="utf-8")
        for name in ("MadeA", "MadeB"):
            made = brkraw_tmpl.register(
                name, "mouse", image, mask=layer, atlases=[("regions", layer, table)],
                authors="Test", license="CC0", references="made for a test",
                spatial_reference="orig", skull_stripped=True, root=work / "library",
            )
            shutil.copytree(made.path, target / made.path.name)
    (target / "dataset_description.json").write_text(json.dumps({
        "Name": "Made templates", "BIDSVersion": "1.11.2", "DatasetType": "derivative",
        "GeneratedBy": [{"Name": "brkraw-tmpl"}],
    }) + "\n", encoding="utf-8")
    (target / "README").write_text("Two templates made from small test images.\n", encoding="utf-8")


if __name__ == "__main__":
    make_bids_dataset(sys.argv[1])
