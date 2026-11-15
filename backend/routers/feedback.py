"""Remarks from the reviewer to whoever tunes the strategy (an agent, or you later)."""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ..db import get_db
from ..services import feedback
from .projects import project_or_404

router = APIRouter(prefix="/api/projects/{pid}/feedback", tags=["feedback"])


class Remark(BaseModel):
    text: str = Field(max_length=feedback.MAX_REMARK * 2)
    class_id: Optional[int] = None
    image_id: Optional[int] = None


@router.get("")
def get_feedback(pid: int, job_id: int = 0, db: Session = Depends(get_db)):
    p = project_or_404(db, pid)
    return {**feedback.stats(db, p, job_id or None), "remarks": feedback.remarks(db, p)}


@router.post("")
def post_remark(pid: int, body: Remark, db: Session = Depends(get_db)):
    p = project_or_404(db, pid)
    if body.class_id is not None and body.class_id not in {c.id for c in p.classes}:
        raise HTTPException(400, "Unknown class")
    try:
        feedback.add_remark(db, p, body.text, class_id=body.class_id, image_id=body.image_id)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"remarks": feedback.remarks(db, p)}
