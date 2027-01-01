# The window in the viewer

## Where it is

The [README](../README.md) says how to install brkraw-tmpl with the viewer and how to start the
viewer. In the viewer, open the **Extensions** menu and choose **Templates**. You do not need an open
dataset. The window needs brkraw-viewer 0.6.0 or newer.

The window shows the default library. To use another one, set `BRKRAW_CONFIG_HOME` before you start
the viewer (see [The library](library.md)).

## The list

The table shows **Name**, **Species**, **Version**, **Resolution (mm)**, and **Atlases**. Below it are
the buttons and the details of the chosen template. When a template has several images, the details
list them under "Images by modality" and mark the default.

- **Filter** keeps the entries whose species or name holds every word you type.
- **All versions** shows every version. Without it you see the newest version of each template.
- **Refresh** reads the library again.

An entry that cannot be read is gray and says why. While a task runs, a moving bar is shown and the
buttons are gray.

## Register

Press **Register...**. A second window opens. Fields with `*` are required. The line at the bottom
that starts with "Requires:" names up to three things that are missing.

### Template

- **Image \***: press **Add...** and choose one or more images. **Remove** takes the chosen one out of
  the list.
- **Modality**: the modality of the chosen image, default `T2w`. Pick a BIDS suffix or type a name of
  your own in letters and digits; the note "not a BIDS name" then appears. A new image gets the
  modality that the field shows when you add it.
- **Image name \***: shown only when two or more images have the modality of the chosen one.
- **Default image, shown first**: shown only with several images.
- **Mask**: press **Browse...** (optional).
- **Name \*** (letters and digits) and **Species \*** (for example rat). The name is filled from the
  first image file; change it if you like.

Several images can mean two things:

- Images of one modality, without names and without own source, license, or references: the same
  image at several resolutions. They are on different grids.
- Otherwise: different images that you choose by modality and name. They are on the grid of the default
  image. Each of two or more images of one modality needs its own name. If two such images are on one
  grid, **Check** says that a name is missing.

### Atlases

Press **Add atlas** once per atlas. A box "Atlas 1" appears with **Image \***, **Labels \*** (the label
table), **Name \***, and **Remove**. The name is filled from the image file name. The table is filled
when exactly one other file in the folder of the image has its name stem and is a label table. A box
that is left empty is ignored. The kinds of label table are listed in
[Commands](commands.md#label-tables).

### Details

Press **Details (optional)** to open it: **Strain**, **Age**, **Weight**, **Sex**, **Version**,
**Source**, **License**, **Authors** (one per line), and **References** (one per line). With several
images, **Image source**, **Image license**, and **Image references** belong to the chosen image; left
empty, they are those of the template. When closed, the heading says how many details are filled.

The window has no fields for the resolution label, the spatial reference, or the skull-stripped value.
Use [`add`](commands.md#add) on the command line, or `new-version` afterwards.

The mask and the atlases belong on the grid of the image.

### Check and findings

Press **Check**. Nothing is written. The findings are listed, errors first.

- An `error` must be mended. Change the files or the entries and check again.
- A `warning` does not stop the registration. Read it.

Any change in the form removes the check result. Press **Check** again.

### The three planes

When there is no error, you see an axial, a coronal, and a sagittal plane of the default image through
the middle of the mask (without a mask: the middle of the image). The mask is a yellow outline. An
atlas is shown in color; **Atlas shown:** chooses one when there are several.

The letters come from the orientation in the file:

| Plane | Left side of the picture | Right side | Top | Bottom |
|---|---|---|---|---|
| axial | L | R | A (anterior) | P (posterior) |
| coronal | L | R | S (superior) | I (inferior) |
| sagittal | P | A | S | I |

L and R mean left and right of the animal.

**Compare each letter with the anatomy before you continue.** Files in the coordinate frame of the
scanner show wrong letters. In that case do not confirm the orientation. Turn the files first, then
register them.

No check can detect mixed-up left and right. Look at a known one-sided structure.

### Confirm and register

Tick **The orientation is right**. **Register** becomes active when the check has no errors, the
orientation is confirmed, and nothing is missing. The form closes and the new entry is selected. A name
that is already registered needs a new **Version**.

**Close** asks before it discards your entries. It refuses while the registration runs.

## Add an image

Select a template and press **Add image...**. A window "Add an image to ..." opens for the selected
version:

- **Image \***: **Browse...** for the image. It must be on the grid of the default image.
- **Modality**: default `T2w`.
- **Image name \***: shown when the template has an image of this modality.
- **Name of the present image \***: shown when that image has no name yet.
- **Source**, **License**, **References** (one per line): left empty, those of the template.
- **New version \***: filled with the number after the highest numbered version.

Press **Add**. A new version is made; the selected one stays. The line "Requires:" names what is
missing. **Close** refuses while the image is being added.

This window shows no planes and asks for no confirmation. Check the orientation of the image yourself
before you add it. A template with several resolutions cannot take another image.

## Open

Select a template and press **Open**. The files are compared with their checksums first; a changed or
missing file stops the opening.

- With nothing open, the template is shown as an image of its own.
- With a dataset open and a scan chosen, it is shown over the dataset.
- With a dataset open and no scan chosen, you are told to choose a scan or close the dataset.
- When the viewer shows another external image, you are asked before it is replaced.

The mask appears as an outline layer and the first atlas as a label layer with region names and colors.
When the template has several resolutions, choose one in the **Resolution:** box before or after
**Open**. When it has named images, the box is **Image:** and lists them as the modality, or as
"modality: name". The **Atlas:** box appears after **Open** when there are several atlases.

## Close

**Close** takes away what this window added. An image that was opened by something else since then
stays. **Close** refuses when another image lies over the template, because closing the template would
take that image with it. Close that image first.

The viewer can also close the template, or show another image in its place. The mask and atlas layers
of the template then go with it. The window removes no layer of others, though without a dataset the
viewer itself drops all layers with the image. The panel shows that nothing is open: **Close** is off
and the **Atlas** box is gone.

## Export

Press **Export...** and choose a folder. The file is named `<species>_<name>_<version>.zip`. An
existing file is not replaced. Read the warnings that are shown.

**Before you pass the file on, check the license of the template and the atlas.** The program only
records what was typed. The file holds no record of where the original files were, but it does hold
the texts you typed.

## Import

Press **Import...** and choose an exported file. It is checked before anything is added. The entry is
then selected.

## Verify

**Verify** compares the files of the selected version with the checksums from the registration.

## Remove

**Remove** asks first, then moves the selected version, and only that one, into the `.trash` folder of
the library. Nothing is deleted. The originals stay.
