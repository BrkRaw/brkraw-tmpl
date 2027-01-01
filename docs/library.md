# The library and exported files

## Where the library is

The library is the folder `templates` in the BrkRaw config folder. That folder is
`BRKRAW_CONFIG_HOME` when it is set, and `~/.brkraw` otherwise.

To use another library:

- in a terminal, add `--library DIR` to a command;
- for the window, set `BRKRAW_CONFIG_HOME` before you start the viewer. This moves the whole BrkRaw
  config folder, not only the templates.

## Layout

```text
templates/
  <species>/
    <name>/
      <version>/
        tpl-<name>/     one finished template, all files directly in it
  .trash/
```

The folder `tpl-<name>/` is the same in the library, in an exported file, and in a copy in a study
folder. The version stands in `template.yaml` and in no file name.

`<res>` below is `_res-<label>` for a template with a resolution label, `_res-1`, `_res-2` for several
resolutions, and empty otherwise. `<desc>` is `_desc-<image name>` only when two or more images have the
same modality, and empty otherwise.

| File | Content |
|---|---|
| `tpl-<name><res><desc>_<modality>.nii.gz` | Template image. |
| `tpl-<name><res>_desc-brain_mask.nii.gz` | Brain mask. |
| `tpl-<name>_atlas-<atlas><res>_dseg.nii.gz` | Atlas label image. |
| `tpl-<name>_atlas-<atlas><res>_dseg.tsv` | Label table in BIDS form. |
| A `.json` beside each `.nii.gz` | Values of that file, such as source, license, references, and the checksum of the source. |
| `atlas-<atlas>_description.json` | Atlas name, license, authors, references. |
| `template_description.json` | Name, species, resolution, authors, license, references. |
| `CHANGES` | What each version changed, the newest first. |
| `template.yaml` | The record of brkraw-tmpl: format version, values, file names, and checksums. |

The file names follow BIDS, except for modality names that you made up. `template.yaml` is not part of
BIDS.

Images are copied into the library; a file that is not compressed is compressed. A mask or atlas image
that is not stored as plain integers is written again as integers. Text fields and extensions of the
NIfTI header are removed from the copies. The originals are only read.

## A template folder elsewhere

Nothing that the template needs lies outside `tpl-<name>/`, so a copy of the folder carries the whole
template. To keep it with a study, copy it to `sourcedata/atlases/tpl-<name>/` of the study folder and
read it with `brkraw tmpl show --folder DIR`. No library is needed and nothing is written. Files can be
links (a DataLad dataset). `--verify` compares the checksums.

## Versions

The first version is `1` unless you give another. A version is not edited. To change metadata or to add
an image, make a new version with [`new-version`](commands.md#new-version) or
[`add-image`](commands.md#add-image). To change other files, register a new version. The older ones
stay. The newest version is the highest one in number and text order, not the latest by date.

## What Verify compares

Verify computes the checksum (SHA-256) of each file that `template.yaml` records.

- A missing or changed file is an error.
- A file in the folder that is not recorded is a warning.
- `template.yaml` itself has no checksum and is not compared.

## Exported files

An exported file is a .zip archive of one version. It holds:

- the folder `tpl-<name>/` with every recorded file and `template.yaml`;
- `package.json`, with the format, the program version, the name, species and version, and the size and
  checksum of each other file.

The import does not trust the file. It compares the file names, sizes, and checksums with the list,
reads the record, and runs the checks of a registration on the images and tables. It refuses a file
that fails, and it never replaces a version that you already have.

## Original paths

- **Left out:** where your original files were. A new registration records only the file names inside
  `tpl-<name>/` and the checksums of the sources.
- **Kept:** the texts you type (source, license, authors, references, label names, and so on). An
  absolute local path in them is refused at registration and stops an export.
- **Kept on your computer only:** after `convert`, or an import of a file of the oldest layout, the old
  files are in `old-format/` of the version folder, unchanged. They can hold original paths. Export
  skips this folder.

## Older layouts

An older brkraw-tmpl wrote the files into the version folder, or into `tpl-<name>/anat/`. `list` and
`show` refuse such a registration and name the command to run:

```sh no-run
brkraw tmpl convert
```

`convert` writes the present folder and moves the old files into `old-format/`. When it warns about an
absolute local path in a field, export refuses that version. Make a new version with the field
corrected, for example `brkraw tmpl new-version NAME --version 2 --source "own scans"`.

An exported file of an older layout can still be imported; it is converted on the way. From a file of
the oldest layout (flat file names), the old files are kept in `old-format/`.

## Whole or not at all

A registration, a new version, an export, and an import are prepared under a temporary name and put in
place when complete. When one of them fails, you get no half-written template and no half-written .zip
file. If the program is killed, a file or folder whose name starts with `.tmp-` can stay behind. It is
not listed as a template.

## Before you pass a file on

- **Check the license of the template and the atlas.** The program only records what was typed. It
  warns when no license is recorded or when the text holds certain words. No warning does not mean
  that you may pass the file on.
- The file holds the texts you typed, including names of people.
