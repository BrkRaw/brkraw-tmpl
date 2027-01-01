"""``brkraw tmpl`` and ``python -m brkraw_tmpl``."""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .checks import LEFT_RIGHT_NOTE
from .errors import ERROR, CheckError, TemplateError
from .library import (
    _inspect_inputs, _verify_template, list_templates, load, load_folder, new_version, remove,
)
from .library import register as register_template
from .package import _export, _import, convert

_FIELDS = (
    "name", "species", "suffix", "strain", "age", "weight", "sex", "version", "source", "license",
    "resolution", "spatial_reference", "skull_stripped",
)
_FILE_KEYS = _FIELDS + (
    "image", "images", "default_image", "mask", "atlases", "authors", "references",
    "sources", "dataset_links",
)


def _path(value: Any, base: Path) -> str:
    path = Path(str(value)).expanduser()
    return str(path if path.is_absolute() else base / path)


def _from_file(filename: str) -> Dict[str, Any]:
    """The inputs of a YAML file; relative paths start at its folder."""
    path = Path(filename).expanduser()
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise TemplateError(f"cannot read {path}: {exc}") from exc
    if not isinstance(content, dict):
        raise TemplateError(f"{path} must hold keys and values; known keys: {', '.join(_FILE_KEYS)}")
    unknown = sorted(str(key) for key in set(content) - set(_FILE_KEYS))
    if unknown:
        raise TemplateError(f"{path}: unknown keys {', '.join(unknown)}; known keys: {', '.join(_FILE_KEYS)}")
    base = path.parent
    if content.get("image") is not None:
        images = content["image"] if isinstance(content["image"], list) else [content["image"]]
        content["image"] = [_path(item, base) for item in images]
    if "images" in content:
        # The items are checked with the other inputs, after the command line is applied.
        if isinstance(content["images"], list):
            suffix = {"contrast": content["suffix"]} if content.get("suffix") else {}
            content["images"] = [
                {**suffix, **item, "file": _path(item["file"], base)}
                if isinstance(item, dict) and item.get("file") else item
                for item in content["images"]
            ]
    if content.get("mask") is not None:
        content["mask"] = _path(content["mask"], base)
    atlases = []
    for item in content.get("atlases") or []:
        if not isinstance(item, dict) or set(item) != {"name", "image", "labels"}:
            raise TemplateError(f"{path}: each atlas needs exactly name, image and labels")
        atlases.append(
            {"name": item["name"], "image": _path(item["image"], base), "labels": _path(item["labels"], base)}
        )
    content["atlases"] = atlases
    return content


def _inputs(args: argparse.Namespace) -> Dict[str, Any]:
    """The YAML file, overridden by what the command line gives."""
    values = _from_file(args.from_file) if args.from_file else {}
    for key in _FIELDS + ("default_image", "mask"):
        value = getattr(args, key)
        if value is not None:
            values[key] = value
    if args.skull_stripped is not None:
        values["skull_stripped"] = args.skull_stripped == "yes"
    if args.image:
        values.pop("image", None)
        values.pop("images", None)
        # An existing file or one of its parent folders may itself contain "=".
        named = ["=" in value and not os.path.isfile(os.path.expanduser(value)) for value in args.image]
        if any(named):
            suffix = values.get("suffix")
            values["images"] = []
            for value, has_name in zip(args.image, named):
                if has_name:
                    name, path = value.split("=", 1)
                    values["images"].append({"name": name, "file": path, "contrast": suffix or name})
                else:
                    values["images"].append({"file": value, "contrast": suffix or "T2w"})
        else:
            values["image"] = args.image
    for key, value in (("authors", args.author), ("references", args.reference)):
        if value:
            values[key] = value
    if args.atlas:
        values["atlases"] = list(values.get("atlases", [])) + [
            {"name": name, "image": image, "labels": labels} for name, image, labels in args.atlas
        ]
    return {key: value for key, value in values.items() if value is not None}


def _print_findings(findings) -> None:
    for finding in findings:
        print(finding)


def _add(args: argparse.Namespace) -> int:
    values = _inputs(args)
    missing = [key for key in ("name", "species") if not values.get(key)]
    if not (values.get("image") or values.get("images")):
        missing.append("image")
    if missing:
        print(f"error: missing {', '.join(missing)}; give --{' --'.join(missing)} or put them in --from FILE",
              file=sys.stderr)
        return 2
    template = register_template(root=args.library, **values)
    _print_findings(template.findings)
    print(f"registered {template.species}/{template.name} version {template.version} in {template.path}")
    print(f"note: {LEFT_RIGHT_NOTE}")
    print(f"next: brkraw tmpl show {template.name} --species {template.species}")
    return 0


def _check(args: argparse.Namespace) -> int:
    values = _inputs(args)
    if not (values.get("image") or values.get("images")):
        print("error: missing image; give --image or put it in --from FILE", file=sys.stderr)
        return 2
    inspection, _ = _inspect_inputs(
        values.get("image"), values.get("images"), values.get("default_image"),
        values.get("mask"), values.get("atlases", ()),
        {key: value for key, value in values.items()
         if key not in ("image", "images", "mask", "atlases")},
    )
    findings = inspection.findings
    _print_findings(findings)
    errors = sum(finding.level == ERROR for finding in findings)
    print(f"{errors} errors, {len(findings) - errors} warnings; nothing was written")
    print(f"note: {LEFT_RIGHT_NOTE}")
    print("next: fix the errors and check again" if errors else "next: brkraw tmpl add with the same options")
    return 1 if errors else 0


def _list(args: argparse.Namespace) -> int:
    templates = list_templates(args.species, root=args.library)
    if not templates:
        print("no template registered; add one with 'brkraw tmpl add --from FILE'")
    for template in templates:
        atlases = ", ".join(template.atlases) or "no atlas"
        print(f"{template.species}/{template.name}  version {template.version}  "
              f"{template.metadata.get('suffix')}  {atlases}")
    return 0


def _show(args: argparse.Namespace) -> int:
    if args.folder is not None:
        if any(v is not None for v in (args.template, args.species, args.version, args.library)):
            raise TemplateError("--folder reads that folder alone; give no name, --species, "
                                "--version or --library with it")
        template = load_folder(args.folder)
    elif args.template is None:
        raise TemplateError("give a template name, or --folder DIR")
    else:
        template = load(args.template, args.species, args.version, root=args.library)
    shown = {k: v for k, v in template.metadata.items() if k not in ("sha256", "originals")}
    print(f"folder: {template.path}")
    print(yaml.safe_dump(shown, sort_keys=False).rstrip())
    for atlas in template.atlases.values():
        print(f"atlas {atlas.name}: {len(atlas.labels)} labels")
    if not args.verify:
        return 0
    findings = _verify_template(template)
    _print_findings(findings)
    failed = any(finding.level == ERROR for finding in findings)
    print("files differ from the registration; register a new version" if failed else "checksums match")
    return 1 if failed else 0


# What a new version may change; sources and dataset_links come from a YAML file only.
_CHANGEABLE = (
    "source", "authors", "license", "references", "resolution", "spatial_reference",
    "skull_stripped", "sources", "dataset_links",
)


def _new_version(args: argparse.Namespace) -> int:
    values: Dict[str, Any] = {}
    if args.from_file:
        values = _from_file(args.from_file)
        if not values.get("atlases"):
            values.pop("atlases", None)
        other = sorted(set(values) - set(_CHANGEABLE))
        if other:
            raise TemplateError(f"{args.from_file}: a new version cannot change {', '.join(other)}; "
                                f"it can change {', '.join(_CHANGEABLE)}")
    for key, value in (
        ("source", args.source), ("license", args.license), ("resolution", args.resolution),
        ("spatial_reference", args.spatial_reference), ("authors", args.author),
        ("references", args.reference),
    ):
        if value is not None:
            values[key] = value
    if args.skull_stripped is not None:
        values["skull_stripped"] = args.skull_stripped == "yes"
    template = new_version(args.template, args.version, species=args.species,
                           from_version=args.from_version, root=args.library, **values)
    _print_findings(template.findings)
    print(f"made {template.species}/{template.name} version {template.version} in {template.path}")
    print(f"next: brkraw tmpl show {template.name} --species {template.species}")
    return 0


def _add_image(args: argparse.Namespace) -> int:
    image = {"file": args.file, "contrast": args.suffix, "name": args.image_name,
             "source": args.source, "license": args.license, "references": args.reference}
    template = new_version(
        args.template, args.version, species=args.species, from_version=args.from_version,
        add_image={key: value for key, value in image.items() if value is not None},
        first_name=args.first_name, root=args.library,
    )
    _print_findings(template.findings)
    print(f"made {template.species}/{template.name} version {template.version} in {template.path}")
    print(f"note: {LEFT_RIGHT_NOTE}")
    print(f"next: brkraw tmpl show {template.name} --species {template.species}")
    return 0


def _remove(args: argparse.Namespace) -> int:
    target = remove(args.template, args.species, args.version, root=args.library)
    print(f"moved to {target}; nothing was deleted (move it back to restore it)")
    return 0


def _convert(args: argparse.Namespace) -> int:
    print(f"converted {convert(args.library, report=print)} template versions")
    return 0


def _rows(*rows) -> None:
    for key, value in rows:
        print(f"{key + ':':<11}{value}")


def _export_file(args: argparse.Namespace) -> int:
    path, template, findings = _export(args.template, args.output, args.species, args.version, args.library)
    _print_findings(findings)
    _rows(
        ("exported", f"{template.species}/{template.name} version {template.version}"),
        ("file", path),
        ("license", template.metadata.get("license") or "none recorded"),
        ("next", "copy the file and run 'brkraw tmpl import FILE' there"),
    )
    return 0


def _import_file(args: argparse.Namespace) -> int:
    template, written = _import(args.file, args.library)
    _print_findings(template.findings)
    name = f"{template.species}/{template.name} version {template.version}"
    if not written:
        name += " is already there with the same content; nothing was written"
    _rows(
        ("imported" if written else "unchanged", name),
        ("folder", template.path),
        ("license", template.metadata.get("license") or "none recorded"),
        ("next", f"brkraw tmpl show {template.name} --species {template.species}"),
    )
    return 0


def _run(handler):
    def run(args: argparse.Namespace) -> int:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("always", UserWarning)
                return handler(args)
        except CheckError as exc:
            _print_findings(exc.findings)
            print("error: nothing was written; fix the errors above, then run 'brkraw tmpl check'",
                  file=sys.stderr)
        except (TemplateError, OSError) as exc:
            filename = getattr(args, "from_file", None)
            context = f"{filename}: " if filename and str(filename) not in str(exc) else ""
            print(f"error: {context}{exc}", file=sys.stderr)
        return 1

    return run


def _input_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--from", dest="from_file", metavar="FILE", help="YAML file with all inputs.")
    parser.add_argument("--name", help="Template name (letters and digits).")
    parser.add_argument("--species", help="Species, for example mouse.")
    parser.add_argument("--image", action="append", metavar="[NAME=]FILE",
                        help="Repeat NAME=FILE for underlays (the file names use a name only "
                             "where two have one modality) or FILE for resolutions.")
    parser.add_argument("--default-image", metavar="NAME", help="Underlay to show first.")
    parser.add_argument("--mask", help="Brain mask on the grid of the image.")
    parser.add_argument("--atlas", action="append", nargs=3, metavar=("NAME", "IMAGE", "LABELS"),
                        help="Atlas name, label image and label table (repeatable).")
    parser.add_argument("--suffix", help="Contrast: a BIDS suffix (default T2w) or a name of your "
                                         "own (letters and digits).")
    for key in ("strain", "age", "weight", "sex", "version", "source", "license"):
        parser.add_argument(f"--{key}", help=f"Template {key}.")
    parser.add_argument("--resolution", metavar="LABEL",
                        help="Label for res- in the file names, for example 100um (one grid only).")
    parser.add_argument("--spatial-reference", metavar="VALUE",
                        help="orig, a URI or a path relative to the dataset.")
    parser.add_argument("--skull-stripped", choices=("yes", "no"),
                        help="Whether the images are skull stripped.")
    parser.add_argument("--author", action="append", help="Author (repeatable).")
    parser.add_argument("--reference", action="append", help="Reference or link (repeatable).")


def _configure(parser: argparse.ArgumentParser) -> None:
    parser.set_defaults(func=lambda args: (parser.print_help(), 2)[1])
    commands = parser.add_subparsers(dest="tmpl_command", metavar="COMMAND")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--library", metavar="DIR",
                        help="Template library folder (default: templates in the brkraw config folder).")

    def command(name: str, handler, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text, parents=[common])
        sub.set_defaults(func=_run(handler))
        return sub

    _input_options(command("add", _add, "Register a template."))
    command("convert", _convert, "Move registrations of an older layout into tpl-<name>/ folders. "
            "Keep the old files in old-format/ of the version folder and warn about absolute local paths "
            "in the new folder. Rerun to resume.")
    listing = command("list", _list, "List the registered templates.")
    listing.add_argument("--species", help="Only this species.")
    show = command("show", _show, "Show one template.")
    delete = command("remove", _remove, "Move a template to the library trash.")
    for sub in (show, delete):
        sub.add_argument("template", help="Template name.", nargs="?" if sub is show else None)
        sub.add_argument("--species", help="Species, when the name exists for more than one.")
        sub.add_argument("--version", help="One version (show: default is the newest).")
    show.add_argument("--folder", metavar="DIR",
                      help="Read the template in this tpl-<name>/ folder; no library is needed.")
    derive = command("new-version", _new_version, "Make a new version with changed metadata and "
                     "the same images; the old version stays.")
    derive.add_argument("template", metavar="NAME", help="Template name.")
    derive.add_argument("--species", help="Species, when the name exists for more than one.")
    derive.add_argument("--version", required=True, help="The new version.")
    derive.add_argument("--from-version", metavar="VERSION",
                        help="Start from this one (default: the newest).")
    derive.add_argument("--from", dest="from_file", metavar="FILE",
                        help="YAML file with the values to change; also sources and dataset_links.")
    for key in ("source", "license", "resolution", "spatial-reference"):
        derive.add_argument(f"--{key}", help=f"New {key.replace('-', ' ')}.")
    derive.add_argument("--skull-stripped", choices=("yes", "no"),
                        help="Whether the images are skull stripped.")
    derive.add_argument("--author", action="append", help="New authors (repeatable; all of them).")
    derive.add_argument("--reference", action="append",
                        help="New references (repeatable; all of them).")
    more = command("add-image", _add_image, "Make a new version with one more image; the old "
                   "version stays.")
    more.add_argument("template", metavar="NAME", help="Template name.")
    more.add_argument("file", metavar="FILE", help="Image on the grid of the default image.")
    more.add_argument("--suffix", required=True, help="Its modality, for example T1w or SORDINO.")
    more.add_argument("--version", required=True, help="The new version.")
    more.add_argument("--image-name", help="Its name; needed when the template has this modality.")
    more.add_argument("--first-name", help="Name for the image of this modality that has none.")
    more.add_argument("--species", help="Species, when the name exists for more than one.")
    more.add_argument("--from-version", metavar="VERSION",
                      help="Start from this one (default: the newest).")
    more.add_argument("--source", help="Its source (default: that of the template).")
    more.add_argument("--license", help="Its license (default: that of the template).")
    more.add_argument("--reference", action="append", help="Its references (repeatable).")
    show.add_argument("--verify", action="store_true", help="Compare the files with their checksums.")
    _input_options(command("check", _check, "Check inputs without writing anything."))
    export = command("export", _export_file, "Write a zip with the folder tpl-<name>/ and "
                     "package.json: source text, references and checksums. Original paths are omitted.")
    export.add_argument("template", metavar="NAME", help="Template name.")
    export.add_argument("--species", help="Species, when the name exists for more than one.")
    export.add_argument("--version", help="One version (default: the newest).")
    export.add_argument("--output", default=".", metavar="FILE_OR_FOLDER",
                        help="New file, or a folder (default: the current folder).")
    loading = command("import", _import_file, "Import a template zip. Keep files from older flat "
                      "archives in old-format/ of the version folder and warn about absolute local paths "
                      "in the converted folder.")
    loading.add_argument("file", metavar="FILE", help="File written by 'brkraw tmpl export'.")


def register(subparsers: Any) -> argparse.ArgumentParser:
    """Add ``tmpl`` to the argparse subparsers of ``brkraw`` (entry point ``brkraw.cli``)."""
    parser = subparsers.add_parser("tmpl", help="Template and atlas library.")
    _configure(parser)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m brkraw_tmpl", description="Template and atlas library.")
    _configure(parser)
    args = parser.parse_args(argv)
    return args.func(args)
