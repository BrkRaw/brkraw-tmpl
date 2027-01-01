import numpy as np
from conftest import write_image

from brkraw_tmpl import check


def messages(findings, level):
    return " | ".join(f.message for f in findings if f.level == level)


def run(inputs, **change):
    args = {key: inputs[key] for key in ("image", "mask", "atlases")}
    args.update(change)
    return check(args["image"], args["mask"], args["atlases"])


def atlas_of(inputs, data, voxel=1.0):
    path = write_image(inputs["folder"] / "other.nii.gz", data, voxel=voxel)
    return [("regions", path, inputs["folder"] / "labels.json")]


def test_good_inputs_have_no_finding(inputs):
    assert run(inputs) == []


def test_grid_mismatch(inputs):
    data = np.ones((8, 8, 7), np.uint8)
    assert "not on the grid" in messages(run(inputs, atlases=atlas_of(inputs, data)), "error")


def test_shifted_affine(inputs):
    affine = np.eye(4)
    path = write_image(inputs["folder"] / "shifted.nii.gz", np.ones((8, 8, 8), np.uint8), affine=affine)
    assert "not on the grid" in messages(run(inputs, mask=path), "error")


def test_other_resolution_is_no_error(inputs):
    data = np.zeros((4, 4, 4), np.uint8)
    data[1:3, 1:3, 1:3] = 1
    data[2, 2, 2] = 2
    findings = run(inputs, atlases=atlas_of(inputs, data, voxel=2.0))
    assert not messages(findings, "error")
    assert "another resolution" in messages(findings, "warning")


def test_unnamed_label_and_unused_name(inputs):
    data = np.zeros((8, 8, 8), np.uint8)
    data[2:4, 2:4, 2:4] = 1
    data[4:6, 4:6, 4:6] = 9
    findings = run(inputs, atlases=atlas_of(inputs, data))
    assert "without a name in the table: 9" in messages(findings, "error")
    assert "without a voxel in the image: 2" in messages(findings, "warning")


def test_not_whole_labels(inputs):
    data = np.full((8, 8, 8), 0.5, np.float32)
    assert "not whole" in messages(run(inputs, atlases=atlas_of(inputs, data)), "error")


def test_empty_mask(inputs):
    path = write_image(inputs["folder"] / "empty.nii.gz", np.zeros((8, 8, 8), np.uint8))
    assert "mask is empty" in messages(run(inputs, mask=path), "error")


def test_voxels_outside_mask(inputs):
    data = np.ones((8, 8, 8), np.uint8)
    data[0, 0, 0] = 2
    findings = run(inputs, atlases=atlas_of(inputs, data))
    assert "outside the mask" in messages(findings, "warning")


def test_orientation(inputs):
    affine = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])
    path = write_image(inputs["folder"] / "turned.nii.gz", np.ones((8, 8, 8)), affine=affine)
    text = messages(run(inputs, image=path, mask=None, atlases=[]), "warning")
    assert "axes ASR" in text and "Left and right mixed up cannot be detected" in text


def test_qform_and_sform(inputs):
    import nibabel as nib

    image = nib.Nifti1Image(np.ones((8, 8, 8), np.float32), None)  # both codes stay 0
    path = inputs["folder"] / "none.nii.gz"
    nib.save(image, str(path))
    assert "no orientation" in messages(check(path), "warning")


def test_missing_file(inputs):
    assert "no such file" in messages(run(inputs, mask=inputs["folder"] / "gone.nii"), "error")
