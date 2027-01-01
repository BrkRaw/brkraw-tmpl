# Commands

All commands start with `brkraw tmpl`. `python -m brkraw_tmpl` runs the same commands. Add `--help`
to a command to see its options.

The examples run in a folder that holds `img.nii.gz`, `mask.nii.gz`, `atlas.nii.gz`, and
`labels.txt`. Run them from top to bottom.

Every command takes `--library DIR` to use another library folder than the default. See
[The library](library.md).

| Command | What it does |
|---|---|
| [`check`](#check) | Check the inputs. Nothing is written. |
| [`add`](#add) | Register a template. |
| [`list`](#list) | List the registered templates. |
| [`show`](#show) | Show one template, from the library or from a folder. |
| [`new-version`](#new-version) | Make a new version with changed metadata. |
| [`add-image`](#add-image) | Make a new version with one more image. |
| [`export`](#export) | Write one template to one .zip file. |
| [`import`](#import) | Add the template of an exported file. |
| [`remove`](#remove) | Move a template to the library trash. |
| [`convert`](#convert) | Move registrations of an older layout to the present one. |

## check

`brkraw tmpl check` reads the files and prints the findings.

```sh
brkraw tmpl check --image img.nii.gz --mask mask.nii.gz --atlas parts atlas.nii.gz labels.txt
```

It takes the same options as [`add`](#add): `--from`, `--name`, `--species`, `--image`,
`--default-image`, `--mask`, `--atlas`, `--suffix`, `--strain`, `--age`, `--weight`, `--sex`,
`--version`, `--source`, `--license`, `--resolution`, `--spatial-reference`, `--skull-stripped`,
`--author`, `--reference`, and `--library`. It needs only an image. It checks the images, the mask,
the atlases, the resolution label, the spatial reference, and texts that hold an absolute local path.
It does not check the name, the species, or the version.

A finding is an `error` or a `warning`. An error stops a registration; a warning does not. The command
ends with status 1 when there is an error.

Errors are, for example:

- a file that is missing, cannot be read, or is not a single-file NIfTI (`.nii` or `.nii.gz`);
- a mask or atlas with more than one volume, with negative values, or with values that are not whole
  numbers;
- a mask or atlas that is not on the grid of the image;
- a named image that is not on the grid of the default image;
- two images on one grid without names;
- an empty mask, or an atlas without a labeled voxel;
- a number in the atlas that the label table does not name.

Warnings are, for example:

- an unset sform or qform, sform and qform that differ, or axes other than RAS or LAS;
- a file with another voxel size in the same space (it is kept as a further resolution);
- mask values other than 0 and 1;
- names in the table that have no voxel;
- atlas voxels outside the mask;
- no spatial reference or no skull-stripped value (BIDS requires them);
- text fields or extensions in a NIfTI header (they are removed in the library copy).

Keep the mask and the atlases on the grid of the image. Resample them with nearest neighbor. A file
with another voxel size but the same axis directions and field of view is accepted with a warning.

No check can detect mixed-up left and right. Compare a known one-sided structure by eye.

## add

`brkraw tmpl add` checks the files and copies them into the library. The originals are only read.

```sh
brkraw tmpl add --name demo --species rat --image img.nii.gz --mask mask.nii.gz \
    --atlas parts atlas.nii.gz labels.txt --license "CC-BY-4.0" \
    --author "A. Author" --reference "Lab notes" \
    --resolution 200um --spatial-reference orig --skull-stripped yes
```

| Option | Meaning |
|---|---|
| `--from FILE` | YAML file with the inputs (see below). |
| `--name NAME` | Template name, letters and digits only. Required. |
| `--species SPECIES` | For example `rat` or `mouse`. Letters, digits, `-`, `_`. Stored in lower case. Required. |
| `--image [NAME=]FILE` | Template image. Required. Repeat it (see below). |
| `--default-image NAME` | The named image that is shown first. Default: the first. |
| `--mask MASK` | Brain mask. |
| `--atlas NAME IMAGE LABELS` | Atlas name (letters and digits), label image, label table. Repeatable. |
| `--suffix SUFFIX` | Modality (contrast) of the image. Default `T2w`. |
| `--strain STRAIN` | Strain. |
| `--age AGE` | Age. |
| `--weight WEIGHT` | Weight. |
| `--sex SEX` | Sex. |
| `--version VERSION` | Version. Default `1`. |
| `--source SOURCE` | Where the template comes from. |
| `--license LICENSE` | License text. |
| `--resolution LABEL` | Letters and digits, for example `100um`. Adds `res-<label>` to the file names. Only for a template with one grid. |
| `--spatial-reference VALUE` | `orig`, a URI, or a path relative to the dataset. No blanks, no absolute path. |
| `--skull-stripped yes\|no` | Whether the images are skull stripped. |
| `--author AUTHOR` | Author. Repeatable. |
| `--reference REFERENCE` | Reference or link. Repeatable. |
| `--library DIR` | Library folder. |

A name that is already registered needs a new `--version`. Older versions stay. Names that differ only
in upper and lower case are refused. A text with an absolute local path (for example in `--source`)
is refused.

`--suffix` takes a BIDS suffix or a name of your own in letters and digits, for example `SORDINO`,
which BIDS does not know. The BIDS suffixes offered are: `T1w`, `T2w`, `T2starw`, `PDw`, `PD`, `PDT2`,
`T2star`, `FLAIR`, `FLASH`, `inplaneT1`, `inplaneT2`, `angio`, `T1map`, `T2map`, `T2starmap`, `R1map`,
`R2map`, `R2starmap`, `PDmap`, `MTRmap`, `MTsat`, `UNIT1`, `bold`, `cbv`, `sbref`, `dwi`, `FA`, `ADC`,
`S0map`, `epi`, `pet`, `asl`.

### Several images

There are two ways to give `--image` more than once.

- `--image FILE` twice or more: the same image at several resolutions. The files are on different
  grids. They are named `res-1`, `res-2`.
- `--image NAME=FILE` for each: different images, for example one per modality, that you choose by
  name. All are on the grid of the default image. Without `--suffix`, the name is also the modality.
  With `--suffix`, all of them have that modality.

The file name of an image holds `desc-<name>` only when two or more images have the same modality.
Then each of them needs a name. An existing file whose path holds `=` is read as a file, not as
`NAME=FILE`.

This example uses one file twice to show the form:

```sh
brkraw tmpl add --name multi --species rat --image FLASH=img.nii.gz --image SORDINO=img.nii.gz \
    --default-image SORDINO --mask mask.nii.gz --atlas parts atlas.nii.gz labels.txt
```

### The YAML file of `--from`

```sh
cat > demo.yaml <<'END'
name: fromfile
species: rat
image: img.nii.gz          # or a list: one file for each resolution
mask: mask.nii.gz
atlases:
  - name: parts
    image: atlas.nii.gz
    labels: labels.txt
suffix: T2w
strain: Wistar
age: 12 weeks
weight: 300 g
sex: male
version: "1.0"             # quote a version with a point
source: own scans
license: CC-BY-4.0
authors:
  - A. Author
references:
  - Lab notes
resolution: 200um
spatial_reference: orig
skull_stripped: true
sources:
  - bids:raw:sub-01/anat/sub-01_T2w.nii.gz
dataset_links:
  raw: https://example.org/raw
END
brkraw tmpl add --from demo.yaml
```

For named images, write `images` and, if you like, `default_image` in place of `image`:

```sh
cat > images.yaml <<'END'
name: fromimages
species: rat
images:
  - file: img.nii.gz
    contrast: T2w
  - file: img.nii.gz
    contrast: SORDINO
    license: CC0-1.0
default_image: SORDINO
END
brkraw tmpl add --from images.yaml
```

The keys are: `name`, `species`, `image`, `images`, `default_image`, `mask`, `atlases`, `suffix`,
`strain`, `age`, `weight`, `sex`, `version`, `source`, `license`, `authors`, `references`,
`resolution`, `spatial_reference`, `skull_stripped`, `sources`, and `dataset_links`. Another key is
refused. Use `image` or `images`, not both.

- Each atlas needs exactly `name`, `image`, and `labels`.
- Each item of `images` needs `file`. It can have `name`, `contrast`, `source`, `license`,
  `references`, `spatial_reference`, `skull_stripped`, and `sources`. Without `contrast` it takes
  `suffix`, else its name, else `T2w`. An image is chosen by its name, else by its contrast.
- `sources` is a list of BIDS URIs (`bids:<dataset>:<path>` or `bids::<path>`). A dataset name that
  is used there must be listed in `dataset_links`.
- Relative file paths start at the folder of the YAML file.

Options on the command line replace the value in the file. `--image` replaces `image` and `images`.
`--atlas` is the exception: it adds to the atlases of the file.

### Label tables

The program recognizes the kind from the content, not from the file ending. The file is UTF-8 text.

| Kind | Form |
|---|---|
| ITK-SNAP description file | `IDX R G B A VIS MSH "NAME"`. The "Clear Label" line for 0 is skipped. |
| FreeSurfer color table | `number name R G B A`. The name has no spaces, quotes, or commas. |
| BIDS `dseg.tsv` | Tab-separated, with a header. |
| CSV | Comma-separated, with a header. |
| JSON | `{"1": "name", "2": "name"}` |

For `dseg.tsv` and CSV the header needs `name` and a number column: `index`, `id`, `number`, `label`,
or `value`. Optional columns are `abbreviation`, `color` (`#rrggbb`) or `r`, `g`, `b`, and
`hemisphere` (`L` or `R`).

A label without a color gets one. When there is no `hemisphere` value and every name ends in a side
(`left`, `right`, `L`, or `R`), the side is taken from the names. A number that is listed twice is
refused.

## list

`brkraw tmpl list` shows the newest version of each template.

```sh
brkraw tmpl list --species rat
```

Options: `--species` (only this species) and `--library`.

## show

`brkraw tmpl show` prints the folder and the recorded values of one template.

```sh
brkraw tmpl show demo --species rat --version 1 --verify
```

| Option | Meaning |
|---|---|
| `--species` | Needed when the name exists for more than one species. |
| `--version` | One version. Default: the newest. |
| `--verify` | Compare the files with their checksums. Status 1 when a file is missing or changed. |
| `--folder DIR` | Read the template in this `tpl-<name>/` folder. No library is needed. |
| `--library` | Library folder. |

The newest version is the highest one in number and text order, not the latest by date.

With `--folder`, give no name, `--species`, `--version`, or `--library`. The folder can be anywhere,
for example a copy in a study folder (see [The library](library.md#a-template-folder-elsewhere)).
A missing file, or a link or git-annex pointer whose content is not there, is refused. This example
registers into a folder `lib` and reads the template folder from there:

```sh
brkraw tmpl add --library lib --name plain --species rat --image img.nii.gz
brkraw tmpl show --folder lib/rat/plain/1/tpl-plain --verify
```

## new-version

`brkraw tmpl new-version` makes a new version with changed metadata and the same images. The old
version stays as it is.

```sh
brkraw tmpl new-version demo --species rat --version 2 --license "CC0-1.0"
```

| Option | Meaning |
|---|---|
| `--version VERSION` | The new version. Required. |
| `--from-version VERSION` | Start from this version. Default: the newest. |
| `--species` | Needed when the name exists for more than one species. |
| `--from FILE` | YAML file with the values to change. |
| `--source`, `--license` | New source or license text. |
| `--resolution LABEL` | New resolution label (one grid only). The files are renamed. |
| `--spatial-reference VALUE` | New spatial reference. |
| `--skull-stripped yes\|no` | New value. |
| `--author AUTHOR` | New authors. Repeatable; give all of them. |
| `--reference REFERENCE` | New references. Repeatable; give all of them. |
| `--library DIR` | Library folder. |

The `--from` file can change `source`, `license`, `authors`, `references`, `resolution`,
`spatial_reference`, `skull_stripped`, `sources`, and `dataset_links`. Other keys are refused. At
least one value must differ from the old one. An image with its own source, license, or references
keeps them. A damaged old version is refused.

## add-image

`brkraw tmpl add-image` makes a new version with one more image. The old version stays. The new image
must be on the grid of the default image.

```sh
brkraw tmpl add-image demo img.nii.gz --species rat --suffix T1w --version 3
```

| Option | Meaning |
|---|---|
| `NAME FILE` | Template name and the image to add. |
| `--suffix SUFFIX` | Its modality, for example `T1w` or `SORDINO`. Required. |
| `--version VERSION` | The new version. Required. |
| `--image-name NAME` | Its name. Needed when the template has an image of this modality. |
| `--first-name NAME` | Name for the image of this modality that has no name yet. |
| `--from-version VERSION` | Start from this version. Default: the newest. |
| `--species` | Needed when the name exists for more than one species. |
| `--source` | Its source. Default: that of the template. |
| `--license` | Its license. Default: that of the template. |
| `--reference` | Its references. Repeatable. Default: those of the template. |
| `--library DIR` | Library folder. |

A template that holds several resolutions cannot take another image. No check can detect that the new
image has left and right mixed up.

## export

`brkraw tmpl export` writes one version to one .zip file.

```sh
brkraw tmpl export demo --species rat --version 1 --output demo.zip
```

| Option | Meaning |
|---|---|
| `--species` | Needed when the name exists for more than one species. |
| `--version` | One version. Default: the newest. |
| `--output FILE_OR_FOLDER` | A new file, or an existing folder. Default: the current folder. In a folder the file is named `<species>_<name>_<version>.zip`. |
| `--library` | Library folder. |

An existing file is never replaced. A missing or changed file in the library stops the export.

**Before you pass the file on, check the license of the template and the atlas.** The program only
records what was typed. Its warnings about licenses look for a few words only; no warning does not
mean that you may pass the file on.

The file holds no record of where the original files were. It does hold the texts you typed. A text
with an absolute local path stops the export.

## import

`brkraw tmpl import` checks an exported file and adds its template. This example imports into a second
library folder, `other`, so that you can try it on one computer.

```sh
brkraw tmpl import demo.zip --library other
brkraw tmpl list --library other
```

On the other computer, leave out `--library`.

An exported file of an older layout is accepted too (see
[Older layouts](library.md#older-layouts)).

Options: `--library`. When the same version with the same content is already there, nothing is
written. When the version is there with other content, the import is refused and the message says what
to do.

## remove

`brkraw tmpl remove` moves a template into the `.trash` folder of the library. Nothing is deleted.

**Without `--version`, all versions of the template are moved.**

```sh
brkraw tmpl remove demo --species rat --version 1
```

| Option | Meaning |
|---|---|
| `--species` | Needed when the name exists for more than one species. |
| `--version` | Move only this version. |
| `--library` | Library folder. |

The command prints where the files are now. Move them back to restore the template.

## convert

`brkraw tmpl convert` moves registrations that an older brkraw-tmpl made into the present layout.
The old files stay in `old-format/` of the version folder. It warns about absolute local paths in the
new folder. If it stops, run it again. This example runs on the library `other`, which has nothing to
convert:

```sh
brkraw tmpl convert --library other
```

Options: `--library`. See [Older layouts](library.md#older-layouts).
