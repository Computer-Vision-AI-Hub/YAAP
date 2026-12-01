"""Who an image is assigned to. While a member is working on it (assigned, or rejected and
sent back) nobody else — main, a job, an agent — may change it; once submitted, main reviews it."""
from __future__ import annotations

from sqlalchemy import exists

from ...db import Assignment, TeamMember

LOCKED = ("assigned", "rejected")              # the member is working on it
OPEN = ("assigned", "submitted", "rejected")   # not finished yet: at most one of these per image


def open_assignment(db, image_id: int) -> Assignment | None:
    return (db.query(Assignment).filter(Assignment.image_id == image_id, Assignment.state.in_(OPEN))
            .order_by(Assignment.id.desc()).first())


def locked_by(db, image_id: int) -> str | None:
    """The member's name if the image is theirs to work on right now, else None."""
    row = (db.query(TeamMember.name).join(Assignment, Assignment.member_id == TeamMember.id)
           .filter(Assignment.image_id == image_id, Assignment.state.in_(LOCKED)).first())
    return row[0] if row else None


def locked_ids(db, image_ids) -> set[int]:
    ids = list(image_ids)
    out: set[int] = set()
    for i in range(0, len(ids), 500):
        out.update(r[0] for r in db.query(Assignment.image_id)
                   .filter(Assignment.image_id.in_(ids[i:i + 500]), Assignment.state.in_(LOCKED)))
    return out


def not_locked_clause(image_id_col):
    """SQL condition: no member is working on this image."""
    return ~exists().where(Assignment.image_id == image_id_col, Assignment.state.in_(LOCKED))


def message(name: str) -> str:
    return f"This image is assigned to {name} — take it back (Reclaim) to change it yourself."
