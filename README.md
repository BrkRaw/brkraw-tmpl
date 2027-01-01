# brkraw-tmpl

brkraw-tmpl keeps your rat and mouse templates and atlases in one library. You register a template
once and then choose it by name in the BrkRaw viewer and in brkraw-fmri 0.2.0 or newer. You move it to another
computer as one file.

## Install

brkraw-tmpl is not on PyPI yet. From 0.1.0 on:

```sh no-run
pip install brkraw-tmpl
```

With the window in the viewer (brkraw-viewer 0.6.0 or newer, below 0.7):

```sh no-run
pip install "brkraw-tmpl[viewer]"
```

## Example

You have a template image `img.nii.gz`, a brain mask `mask.nii.gz`, and an atlas `atlas.nii.gz` with
its label table `labels.txt`. The mask and the atlas are on the grid of the image.

Check the files. Nothing is written.

```sh
brkraw tmpl check --image img.nii.gz --mask mask.nii.gz --atlas parts atlas.nii.gz labels.txt
```

Register them, then look at the result.

```sh
brkraw tmpl add --name quickstart --species rat --image img.nii.gz --mask mask.nii.gz \
    --atlas parts atlas.nii.gz labels.txt
brkraw tmpl show quickstart --species rat --verify
```

Add an image of another modality, on the same grid. This makes version 2; version 1 stays
([add-image](docs/commands.md#add-image)).

```sh
brkraw tmpl add-image quickstart img.nii.gz --species rat --suffix T1w --version 2
```

Read a copy of the template in a study folder, without the library
([show --folder](docs/commands.md#show)).

```sh
mkdir -p study/sourcedata/atlases
cp -r "${BRKRAW_CONFIG_HOME:-$HOME/.brkraw}/templates/rat/quickstart/2/tpl-quickstart" \
    study/sourcedata/atlases/
brkraw tmpl show --folder study/sourcedata/atlases/tpl-quickstart
```

Open the template in the viewer:

```sh no-run
brkraw viewer
```

In the viewer, open the **Extensions** menu and choose **Templates**. Select `quickstart` and press
**Open**.

No check can detect mixed-up left and right. Compare a known one-sided structure by eye.

## Before you pass a template on

- Check the license of the template and the atlas first. The program only records what was typed.
- The program does not record where your original files were. The texts you type, such as the
  source and the authors, go into the exported file.

## Documents

- [Overview](docs/index.md)
- [Commands](docs/commands.md)
- [The window](docs/window.md)
- [The library and exported files](docs/library.md)

## License

The license declared in `pyproject.toml` is MIT.
