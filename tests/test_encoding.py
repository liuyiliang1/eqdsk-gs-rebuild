# -*- coding: utf-8 -*-
"""Scan every source file for a broken encoding: BOM, replacement chars, mojibake.

WHY THIS IS A TEST AND NOT A ONE-OFF
    Twice in this project's history a Chinese comment was written through a
    PowerShell round-trip and came back double-encoded, or with a BOM.
    Byte-for-byte the file still runs -- the comment just reads as garbage, and
    the only symptom is that nobody trusts the docs afterwards.

WHAT IS DETECTED, AND WHAT IS DELIBERATELY NOT
    Definitive signals only:
      1. a UTF-8 BOM in the first three bytes
      2. failure of a STRICT utf-8 decode
      3. U+FFFD (the replacement character) anywhere -- it never appears in
         text that was encoded correctly
      4. a handful of multi-character sequences that only arise when UTF-8 is
         decoded as GBK and re-encoded

    Single characters are NOT flagged.  An earlier version of this checker
    listed the whole U+951x block as suspicious and immediately raised a false
    alarm on the ordinary character U+9519 (cuo, "wrong") inside a comment that
    was perfectly valid.  That block is legitimate CJK; only SEQUENCES betray a
    bad round-trip.
"""
from __future__ import print_function

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# Multi-character artifacts.  Built from code points so this file stays ASCII
# and cannot itself be mistaken for damage.
SEQS = [
    ("".join(chr(c) for c in (0x951F, 0x65A4, 0x62F7)), "classic U+FFFD pair artifact"),
    ("".join(chr(c) for c in (0x9225, 0x003F)),        "U+9225 + '?' -- GBK round-trip"),
    ("".join(chr(c) for c in (0x9225, 0xFFFD)),        "U+9225 + replacement char"),
    (chr(0xFFFD),                                       "replacement character"),
]

EXTS = (".py", ".md", ".txt", ".csv")

# Directories that are never part of what ships: local scratch, build output,
# virtualenvs and caches.  A contributor's working tree must pass this check
# without having to delete their own experiments first -- what ships is what git
# tracks, not whatever happens to sit next to it.
SKIP_DIRS = {".git", "_regress", "_scratch", "__pycache__", "build", "dist",
             ".pytest_cache", "site-packages", "node_modules", "out"}


def _skipped_here(name):
    name = name.lower()
    return (name in SKIP_DIRS or "venv" in name
            or name.endswith((".egg-info", ".dist-info")))


def iter_sources():
    for base, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if not _skipped_here(d)]
        for n in names:
            if n.endswith(EXTS):
                yield os.path.join(base, n)


def main():
    bad = []
    files = list(iter_sources())

    print("=" * 78)
    print("ENCODING CHECK - %d source files" % len(files))
    print("=" * 78)

    for path in sorted(files):
        rel = os.path.relpath(path, ROOT)
        raw = open(path, "rb").read()
        if raw[:3] == b"\xef\xbb\xbf":
            bad.append((rel, "UTF-8 BOM in the first three bytes"))
            continue
        try:
            txt = raw.decode("utf-8", "strict")
        except UnicodeDecodeError as exc:
            bad.append((rel, "strict UTF-8 decode failed: %s" % exc))
            continue
        for seq, why in SEQS:
            if seq in txt:
                idx = txt.index(seq)
                line = txt.count("\n", 0, idx) + 1
                bad.append((rel, "mojibake at line %d: %s" % (line, why)))
                break

    for rel, why in bad:
        print("  FAIL  %-34s %s" % (rel, why))
    print("")
    if bad:
        print("  ENCODING CHECK FAILED (%d file(s))" % len(bad))
        return 1
    print("  ASSERT  all sources are strict UTF-8, no BOM, no replacement chars -> True")
    print("")
    print("  ENCODING CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
