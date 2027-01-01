import argparse
from pathlib import Path
from typing import Optional

import pytest
import yaml

from brkraw_tmpl import cli, load


def spec(inputs):
    name, image, table = inputs["atlases"][0]
    path = inputs["folder"] / "template.yaml"
    path.write_text(yaml.safe_dump({
        "name": "T1", "species": "mouse", "image": inputs["image"].name, "mask": inputs["mask"].name,
        "atlases": [{"name": name, "image": image.name, "labels": table.name}],
    }), encoding="utf-8")
    return str(path)


def test_commands(inputs, library, capsys):
    where = ["--library", str(library)]
    assert cli.main(["check", "--from", spec(inputs)] + where) == 0
    assert not library.exists()
    assert cli.main(["add", "--from", spec(inputs)] + where) == 0
    assert cli.main(["add", "--from", spec(inputs)] + where) == 1
    assert "--version" in capsys.readouterr().err
    assert cli.main(["list"] + where) == 0
    assert "mouse/T1" in capsys.readouterr().out
    assert cli.main(["show", "T1", "--verify"] + where) == 0
    assert "checksums match" in capsys.readouterr().out
    assert cli.main(["remove", "T1"] + where) == 0
    assert cli.main(["show", "T1"] + where) == 1


def test_missing_input_says_what_to_do(capsys):
    assert cli.main(["add", "--name", "T1"]) == 2
    assert "--species" in capsys.readouterr().err


def test_plugin_registration(library):
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers())
    args = parser.parse_args(["tmpl", "list", "--library", str(library)])
    assert args.func(args) == 0


def test_a_contrast_of_ones_own(inputs, library, capsys):
    where = ["--library", str(library)]
    assert cli.main(["add", "--from", spec(inputs), "--suffix", "SOR_DINO"] + where) == 1
    error = capsys.readouterr().err
    assert "letters and digits only" in error and error.count("\n") == 1
    assert cli.main(["add", "--from", spec(inputs), "--suffix", "SORDINO"] + where) == 0
    assert cli.main(["list"] + where) == 0
    assert "SORDINO" in capsys.readouterr().out


def test_image_options(inputs: dict, library: Path) -> None:
    args = ["--library", str(library), "--name", "Demo", "--species", "mouse",
            "--image", f"T1w={inputs['image']}", "--image", f"T2w={inputs['mask']}",
            "--default-image", "T2w"]
    assert cli.main(["check"] + args) == 0
    assert not library.exists()
    assert cli.main(["add"] + args) == 0
    template = load("Demo", root=library)
    assert template.image_names == ["T2w", "T1w"]
    assert template.image_path.name == "tpl-Demo_T2w.nii.gz"


def test_single_file_with_equals_sign(inputs: dict, library: Path) -> None:
    image = inputs["image"].rename(inputs["folder"] / "echo=2.nii.gz")
    args = ["--library", str(library), "--name", "Demo", "--species", "mouse",
            "--image", str(image)]
    assert cli.main(["add"] + args) == 0
    template = load("Demo", root=library)
    assert template.image_names == []
    assert template.image_path.name == "tpl-Demo_T2w.nii.gz"


@pytest.mark.parametrize("names, default, message", [
    (["bad-name"], None, "letters and digits"),
    ([""], None, "letters and digits"),
    (["A", "a"], None, "repeated image name"),
    (["A", "A"], None, "repeated image name"),
    (["A", "B"], "C", "unknown default image"),
])
def test_image_errors_before_writing(
    inputs: dict, library: Path, capsys: pytest.CaptureFixture, names: list,
    default: Optional[str], message: str,
) -> None:
    args = ["--library", str(library), "--name", "Demo", "--species", "mouse"]
    for name in names:
        args += ["--image", f"{name}={inputs['image']}"]
    if default:
        args += ["--default-image", default]
    for command in ("check", "add"):
        assert cli.main([command] + args) == 1
        assert message in capsys.readouterr().err
        assert not library.exists()


def test_bids_options(inputs: dict, library: Path, capsys: pytest.CaptureFixture) -> None:
    args = ["--from", spec(inputs), "--library", str(library), "--resolution", "100um",
            "--spatial-reference", "orig", "--skull-stripped", "yes"]
    assert cli.main(["check"] + args) == 0
    assert "BIDS requires" not in capsys.readouterr().out
    assert cli.main(["add"] + args) == 0
    path = load("T1", root=library).image_path
    assert path.name == "tpl-T1_res-100um_T2w.nii.gz"
    data = yaml.safe_load(path.with_name(path.name[:-7] + ".json").read_text(encoding="utf-8"))
    assert data["SpatialReference"] == "orig" and data["SkullStripped"] is True


def test_bids_keys_of_the_yaml_file(inputs: dict, library: Path, capsys: pytest.CaptureFixture) -> None:
    path = Path(spec(inputs))
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    content.update(skull_stripped=False, sources=["bids:raw:a.nii"])
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    args = ["--from", str(path), "--library", str(library)]
    assert cli.main(["add"] + args) == 1
    assert "not in dataset_links" in capsys.readouterr().err and not library.exists()
    content["dataset_links"] = {"raw": "https://example.org/raw"}
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    assert cli.main(["add"] + args) == 0
    assert "warning: spatial_reference is missing" in capsys.readouterr().out
    template = load("T1", root=library)
    assert template.metadata["sources"] == ["bids:raw:a.nii"]
    assert template.metadata["skull_stripped"] is False
