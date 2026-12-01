"""Which photo an image file comes from. Roboflow-style names keep the original file's name before ".rf." —
`IMG_01_jpg.rf.<hash>_aug1.jpg` and `IMG_01_jpg.rf.<other>.jpg` are copies of the same photo. YAAP's own versions add
`_<id>` after the stem, which keeps this part intact. Names without ".rf." have no known source (→ None)."""
from __future__ import annotations

from pathlib import Path


def source_key(filename: str) -> str | None:
    name = Path(filename).name
    head, sep, _ = name.partition(".rf.")
    return head.lower() if sep and head else None
