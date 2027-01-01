# Release v0.1.0rc1

brkraw-tmpl keeps your rat and mouse templates and atlases in one library. You register a template once
and then choose it by name in the BrkRaw viewer. You move it to another computer as one file.

## Added

- Command `brkraw tmpl`: `check`, `add`, `list`, `show`, `new-version`, `add-image`, `export`, `import`,
  `remove`, and `convert`.
- A **Templates** window in the viewer (**Extensions** menu): register, check, add an image, open,
  verify, export, import, and remove.
- A library of templates with species and versions. A template holds images, an optional brain mask,
  and atlases with label tables. The originals are only read.
- Checks of the input files before registration, and checksums to verify them later.
- Export of one version to one .zip file, and import with checks.
- Registration from a YAML file (`add --from`). Its relative paths start at its folder, for example
  a study folder. `show --folder` reads a template copy in a study folder, without the library.
- Images by modality: several images on one grid, chosen by modality and name.
- A Python library, `brkraw_tmpl`, with `register`, `load`, `load_folder`, `check`, and more.
- brkraw-fmri 0.2.0 or newer can choose a template of the library by name.

## Install

This release candidate comes from TestPyPI, brkraw from PyPI. Python 3.9 or newer is needed.

```sh
pip install "brkraw-tmpl==0.1.0rc1" \
    --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/
```

With the window in the viewer (brkraw-viewer 0.6.0 or newer, below 0.7), use
`"brkraw-tmpl[viewer]==0.1.0rc1"` as the package in the same command.

## Notes

- No check can detect mixed-up left and right. Compare a known one-sided structure by eye.
- Files in the coordinate frame of the scanner show wrong direction letters. Turn them first.
- Images are not aligned or resampled. Masks and atlases must be on the grid of their image.
- A template with several resolutions cannot take another image.
- The window has no fields for resolution label, spatial reference, or skull-stripped value.
- **Add image...** in the window shows no planes and asks for no orientation confirmation.
- License warnings look for a few words only. Check the license before you pass a file on.
- The automatic tests on GitHub run without the viewer, so they do not test the window in it.
- brkraw-fmri 0.2.0 was not on PyPI when these notes were written.
