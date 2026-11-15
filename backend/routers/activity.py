"""Activity feed: what jobs, agents and people did in a project, newest first."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..db import Event, get_db
from ..services import jobs
from .projects import project_or_404

router = APIRouter(prefix="/api/projects/{pid}/activity", tags=["activity"])


@router.get("")
def activity(pid: int, job_id: int = 0, actor: str = "", before_id: int = 0, limit: int = 100,
             db: Session = Depends(get_db)):
    project_or_404(db, pid)
    q = db.query(Event).filter(Event.project_id == pid)
    if job_id:
        q = q.filter(Event.job_id == job_id)
    if actor:
        q = q.filter(Event.actor == actor)
    if before_id:
        q = q.filter(Event.id < before_id)
    rows = q.order_by(Event.id.desc()).limit(max(1, min(limit, 500))).all()
    return {"events": [jobs.serialize_event(e) for e in rows],
            "next_before_id": rows[-1].id if len(rows) == max(1, min(limit, 500)) else None}
