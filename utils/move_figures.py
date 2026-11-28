#!/usr/bin/env python
# coding: utf-8
"""Set the current contents of figure/ aside in temp_figure/.

Moves every entry directly under <root>/figure/ into <root>/temp_figure/ (created when
missing, git-ignored). figure/ itself stays, empty. Nothing is overwritten: when a name
already exists in temp_figure/, nothing is moved at all. A training run still in
progress writes its figure and .npz into figure/ when it ends, as usual.

    python utils/move_figures.py
"""
import os
import shutil
from pathlib import Path

import _bootstrap  # exposes ROOT (the project root)


def move_figures(source=_bootstrap.ROOT / "figure", target=_bootstrap.ROOT / "temp_figure"):
    """Move every entry directly under `source` into `target`; return the new paths."""
    source, target = Path(source), Path(target)
    entries = sorted(source.iterdir()) if source.is_dir() else []
    taken = [entry.name for entry in entries if os.path.lexists(target / entry.name)]
    if taken:
        raise FileExistsError(
            f"{target} already holds {len(taken)} of these names (first: {taken[0]}); "
            "nothing was moved")
    target.mkdir(parents=True, exist_ok=True)
    return [Path(shutil.move(str(entry), str(target / entry.name))) for entry in entries]


if __name__ == "__main__":
    moved = move_figures()
    for path in moved:
        print(f"  {path.name}")
    print(f"Moved {len(moved)} item(s) from figure/ to temp_figure/.")
