"""Main's verdict on what a member handed over: approving the image accepts it, sending it to “fix”
gives it back to the member with the note. Called whenever anyone but the member changes an image's status."""
from __future__ import annotations

import datetime as dt
import json

from ...db import Assignment, Event, ImageAsset, TeamMember, now
from .. import jobs


def note_event(db, project_id: int, kind: str, m: TeamMember, text: str, actor: str):
    """One activity line per burst — “Ana finished 14 image(s)” — instead of one per image."""
    last = db.query(Event).filter(Event.project_id == project_id).order_by(Event.id.desc()).first()
    data = json.loads(last.data or "{}") if last is not None and last.kind == kind else {}
    if data.get("member_id") == m.id and (now() - last.created_at) < dt.timedelta(minutes=10):
        data["count"] += 1
        last.message, last.data, last.created_at = text.format(n=data["count"]), json.dumps(data), now()
    else:
        jobs.emit(db, project_id, kind, text.format(n=1), actor=actor,
                  data={"member_id": m.id, "member": m.name, "count": 1})


def after_status(db, im: ImageAsset):
    """Bring the image's assignment in line with its status after main (or a policy or agent) changed it."""
    a = (db.query(Assignment).filter(Assignment.image_id == im.id, Assignment.state.in_(("submitted", "rejected")))
         .order_by(Assignment.id.desc()).first())
    if a is None:
        return
    if a.state == "rejected":                       # still with the member: keep the note current
        if im.status == "fix":
            a.note = im.review_note or a.note
        return
    if im.status == "approved":
        a.state, a.reviewed_at = "approved", now()
        note_event(db, im.project_id, "team.approved", a.member, f"{{n}} image(s) from {a.member.name} approved", "human")
    elif im.status == "fix":
        a.state, a.reviewed_at, a.note = "rejected", now(), im.review_note or ""
        note_event(db, im.project_id, "team.rejected", a.member, f"{{n}} image(s) sent back to {a.member.name}", "human")


def approve_all(db, project_id: int, member_id: int) -> int:
    """Approve everything this member has handed over and main has not decided on yet."""
    from .. import status as status_svc
    rows = db.query(Assignment).filter_by(project_id=project_id, member_id=member_id, state="submitted").all()
    for a in rows:
        status_svc.set_status(db.get(ImageAsset, a.image_id), "approved", "human")
    return len(rows)
