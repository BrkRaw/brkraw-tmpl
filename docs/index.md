# brkraw-tmpl

A library for templates and atlases of small animals.

A **template** here is one or more reference images (NIfTI, for example one per modality or one per
resolution), an optional brain mask, and any number of atlases. An **atlas** is a label image plus a label table that names its numbers. You give each
template a name, a species, and a version.

- [Commands](commands.md): `brkraw tmpl` in a terminal.
- [The window](window.md): the same work in the BrkRaw viewer.
- [The library and exported files](library.md): where the files are and what is checked.
- [README](../README.md): install and a first example.

## The usual path

1. Check your files (`brkraw tmpl check`, or **Check** in the window).
2. Register them (`brkraw tmpl add`, or **Register**).
3. Choose the template by name in the viewer or in brkraw-fmri (0.2.0 or newer).
4. To use it on another computer, export one file and import it there.

## Warnings

- No check can detect mixed-up left and right. Compare a known one-sided structure by eye.
- Files in the coordinate frame of the scanner show wrong direction letters. Turn such files into the
  anatomical frame of the animal before you register them.
- The mask and the atlases belong on the grid of the template image.
- Before you pass an exported file on, check the license of the template and the atlas. The program
  only records what was typed.
- The program does not record where your original files were. The texts you type, such as the source
  and the authors, go into the exported file.
