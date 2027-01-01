"""brkraw-tmpl: register templates and atlases once and use them everywhere."""

from .checks import AtlasSource, check
from .errors import CheckError, Finding, TemplateError
from .labels import Label, read_labels
from .library import (
    Atlas,
    Template,
    library_root,
    list_templates,
    load,
    load_folder,
    new_version,
    register,
    remove,
    split_hemispheres,
    verify,
)
from .package import export_template, import_template

__version__ = "0.1.0.dev0"

__all__ = [
    "Atlas",
    "AtlasSource",
    "CheckError",
    "Finding",
    "Label",
    "Template",
    "TemplateError",
    "check",
    "export_template",
    "import_template",
    "library_root",
    "list_templates",
    "load",
    "load_folder",
    "new_version",
    "read_labels",
    "register",
    "remove",
    "split_hemispheres",
    "verify",
]
