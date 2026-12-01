"""Team mode on main (localhost only): members and keys, handing images out, taking them back, progress."""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..db import TeamEvent, TeamMember, get_db
from ..services.team import distribute as dist
from ..services.team import members as mem
from ..web import project_or_404

router = APIRouter(tags=["team"])


class MemberIn(BaseModel):
    name: str = Field(..., max_length=40)
    days: int = mem.DEFAULT_DAYS


class DaysIn(BaseModel):
    days: int = mem.DEFAULT_DAYS


class ShareIn(BaseModel):
    id: int
    share: float = 1


class DistributeIn(BaseModel):
    members: list[ShareIn]
    states: Optional[list[str]] = None
    image_ids: Optional[list[int]] = None
    strategy: str = "random"
    main_share: float = 0
    seed: int = 0


class HostingIn(BaseModel):
    on: bool
    addrs: Optional[list[str]] = None


class MemberRef(BaseModel):
    member_id: int


class ReclaimIn(BaseModel):
    member_id: Optional[int] = None
    image_ids: Optional[list[int]] = None


def _fail(e: mem.TeamError):
    raise HTTPException(409 if e.code in ("NAME_TAKEN", "KEY_REVOKED", "TEAM_OFF") else 422, str(e))


def _member(db, mid: int) -> TeamMember:
    m = db.get(TeamMember, mid)
    if m is None:
        raise HTTPException(404, "Member not found")
    return m


@router.get("/api/team/status")
def team_status(db: Session = Depends(get_db)):
    from ..services.team import hosting
    return {"enabled": mem.enabled(), **hosting.status(db),
            "members": db.query(TeamMember).filter_by(status="active").count()}


@router.post("/api/team/hosting")
def set_hosting(body: HostingIn, db: Session = Depends(get_db)):
    """Switch serving members on or off, and optionally correct main's addresses."""
    from ..services.team import hosting
    try:
        return {"enabled": mem.enabled(), **hosting.set_hosting(db, body.on, body.addrs)}
    except mem.TeamError as e:
        _fail(e)


@router.get("/api/team/members")
def list_members(db: Session = Depends(get_db)):
    return [mem.serialize(m) for m in db.query(TeamMember).order_by(TeamMember.id)]


@router.post("/api/team/members")
def add_member(body: MemberIn, db: Session = Depends(get_db)):
    """→ the member and their key. The key is in this answer only — it can't be read again."""
    try:
        m, key = mem.add(db, body.name, body.days)
    except mem.TeamError as e:
        _fail(e)
    db.commit()
    return {**mem.serialize(m), "key": key}


@router.post("/api/team/members/{mid}/extend")
def extend_member(mid: int, body: DaysIn, db: Session = Depends(get_db)):
    try:
        m = mem.extend(db, _member(db, mid), body.days)
    except mem.TeamError as e:
        _fail(e)
    db.commit()
    return mem.serialize(m)


@router.delete("/api/team/members/{mid}")
def revoke_member(mid: int, db: Session = Depends(get_db)):
    m = _member(db, mid)
    back = mem.revoke(db, m)
    db.commit()
    return {**mem.serialize(m), "reclaimed": back}


@router.get("/api/team/events")
def team_events(limit: int = 100, db: Session = Depends(get_db)):
    rows = db.query(TeamEvent).order_by(TeamEvent.id.desc()).limit(max(1, min(limit, 500))).all()
    return [{"id": e.id, "kind": e.kind, "message": e.message, "member_id": e.member_id,
             "created_at": e.created_at.isoformat() if e.created_at else None} for e in rows]


@router.post("/api/projects/{pid}/team/distribute/preview")
def distribute_preview(pid: int, body: DistributeIn, db: Session = Depends(get_db)):
    p = project_or_404(db, pid)
    try:
        return dist.preview(db, p, **body.model_dump())
    except mem.TeamError as e:
        _fail(e)


@router.post("/api/projects/{pid}/team/distribute")
def distribute(pid: int, body: DistributeIn, db: Session = Depends(get_db)):
    p = project_or_404(db, pid)
    try:
        out = dist.distribute(db, p, **body.model_dump())
    except mem.TeamError as e:
        db.rollback()
        _fail(e)
    db.commit()
    return out


@router.post("/api/projects/{pid}/team/reclaim")
def reclaim(pid: int, body: ReclaimIn, db: Session = Depends(get_db)):
    p = project_or_404(db, pid)
    try:
        n = dist.reclaim(db, p, member_id=body.member_id, image_ids=body.image_ids)
    except mem.TeamError as e:
        _fail(e)
    db.commit()
    return {"reclaimed": n}


@router.post("/api/projects/{pid}/team/approve-all")
def approve_all(pid: int, body: MemberRef, db: Session = Depends(get_db)):
    """Approve every image this member has handed over that is still waiting for a decision."""
    from ..services.team import review
    project_or_404(db, pid)
    _member(db, body.member_id)
    n = review.approve_all(db, pid, body.member_id)
    db.commit()
    return {"approved": n}


@router.get("/api/projects/{pid}/team/progress")
def progress(pid: int, db: Session = Depends(get_db)):
    return dist.progress(db, project_or_404(db, pid))
