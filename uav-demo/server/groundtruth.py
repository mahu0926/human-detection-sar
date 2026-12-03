"""Finds the YOLO label file that belongs to an uploaded image (by file-name stem)."""
from __future__ import annotations

import time
from pathlib import Path


class LabelIndex:
    """Index of `<stem>.txt` files under the configured label folders.

    Looks recursively, so you can drop the dataset's `labels/` folders (or the
    whole unzipped test folders) into demo_images/ as they are.  A lookup miss
    triggers one re-scan (at most every 2 s) so files added while the app is
    running are picked up without a restart.
    """

    def __init__(self, dirs: list[Path]):
        self.dirs = dirs
        self._map: dict[str, Path] = {}
        self._scanned = 0.0
        self.rescan()

    def rescan(self) -> None:
        found: dict[str, Path] = {}
        for d in self.dirs:
            if d.is_dir():
                for p in sorted(d.rglob("*.txt")):
                    found.setdefault(p.stem, p)
        self._map = found
        self._scanned = time.time()

    def find(self, stem: str) -> Path | None:
        p = self._map.get(stem)
        if p is None and time.time() - self._scanned > 2.0:
            self.rescan()
            p = self._map.get(stem)
        return p if p is not None and p.exists() else None

    def __len__(self) -> int:
        return len(self._map)
