"""Project ids are never handed out twice. SQLite reuses the id of a deleted last row, so a browser tab, an agent or a
bookmark still holding the old id would talk to a different project; the highest id ever used is kept in a file."""
from __future__ import annotations

from ..config import DATA_DIR

_FILE = DATA_DIR / "project_id_floor"


def _read() -> int:
    try:
        return int(_FILE.read_text().strip())
    except (OSError, ValueError):
        return 0


def next_id(db, model) -> int:
    from sqlalchemy import func
    top = max(db.query(func.max(model.id)).scalar() or 0, _read()) + 1
    try:
        _FILE.write_text(str(top))
    except OSError:
        pass                                  # read-only data dir: fall back to SQLite's own numbering
    return top
