"""The unified job list: every auto-label, find-all, Bootstrap, ranking and training run
of a project, with cancel and rollback."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import Job, get_db
from ..services import jobs
from ..web import project_or_404

router = APIRouter(prefix="/api/projects/{pid}/jobs", tags=["jobs"])


def _job(db: Session, pid: int, jid: int) -> Job:
    j = db.get(Job, jid)
    if not j or j.project_id != pid:
        raise HTTPException(404, "Job not found")
    return j


@router.get("")
def list_jobs(pid: int, status: str = "", type: str = "", limit: int = 50, offset: int = 0,
              db: Session = Depends(get_db)):
    project_or_404(db, pid)
    q = db.query(Job).filter(Job.project_id == pid, Job.parent_id.is_(None))   # not a Bootstrap round's steps
    if type:
        q = q.filter(Job.type == type)
    rows = q.order_by(Job.id.desc()).all()
    rows = [jobs.sync(db, j) for j in rows]
    if status:
        rows = [j for j in rows if j.status == status]
    limit = max(1, min(limit, 200))
    return {"total": len(rows), "jobs": [jobs.serialize_job(j) for j in rows[max(0, offset):max(0, offset) + limit]]}


@router.get("/{jid}")
def get_job(pid: int, jid: int, db: Session = Depends(get_db)):
    return jobs.serialize_job(jobs.sync(db, _job(db, pid, jid)))


@router.post("/{jid}/cancel")
def cancel_job(pid: int, jid: int, db: Session = Depends(get_db)):
    try:
        return jobs.serialize_job(jobs.cancel(db, _job(db, pid, jid)))
    except jobs.JobError as e:
        raise HTTPException(409, str(e))


@router.post("/{jid}/rollback")
def rollback_job(pid: int, jid: int, db: Session = Depends(get_db)):
    """Undo the job's annotations and put its images back to the status they had before.
    Annotations edited since are kept."""
    j = _job(db, pid, jid)
    try:
        result = jobs.rollback(db, j, actor="human")
    except jobs.JobError as e:
        raise HTTPException(409, str(e))
    return {"job": jobs.serialize_job(j), **result}
