#!/usr/bin/env python3
"""English-only check: no letters of a non-English script in tracked paths, text files or commit messages.

Usage: check_language.py [BASE [HEAD]]

The whole tracked tree is checked. Commit messages are those of BASE..HEAD, or of HEAD alone when BASE is empty
or all zeros (a new branch). Latin and Greek letters and the micro sign pass (names, units and symbols). Binary
files (a NUL byte in the first 8000 bytes) are skipped. Only places and code points are printed, never the text.
"""

from __future__ import annotations

import subprocess
import sys
import unicodedata

ALLOWED_PREFIXES = ("LATIN ", "GREEK ", "MICRO SIGN")


def findings(where: str, text: str) -> list[str]:
    """Return ``where:line U+XXXX`` for each letter outside the allowed scripts."""
    out = []
    for number, line in enumerate(text.splitlines(), 1):
        for char in line:
            if ord(char) < 128 or not unicodedata.category(char).startswith("L"):
                continue
            if not unicodedata.name(char, "").startswith(ALLOWED_PREFIXES):
                out.append(f"{where}:{number} U+{ord(char):04X}")
    return out


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def check(base: str = "", head: str = "HEAD") -> list[str]:
    out = []
    for raw in git("ls-files", "-z").split(b"\0"):
        if not raw:
            continue
        path = raw.decode("utf-8", "replace")
        out += findings("path", path)
        try:
            with open(raw, "rb") as handle:
                data = handle.read()
        except OSError:
            continue
        if b"\0" not in data[:8000]:
            out += findings(path, data.decode("utf-8", "replace"))
    selection = [f"{base}..{head}"] if base.strip("0") else ["-1", head]
    for sha in git("rev-list", *selection).decode().split():
        message = git("log", "-1", "--format=%B", sha).decode("utf-8", "replace")
        out += findings(f"commit {sha[:12]}", message)
    return out


def main(argv: list[str]) -> int:
    out = check(*argv[:2])
    for line in out:
        print(line.encode("ascii", "backslashreplace").decode("ascii"))
    print(f"language check: {len(out)} finding(s)")
    return 1 if out else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
