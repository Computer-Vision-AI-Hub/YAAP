"""Dataset health, validation (review flags + priority) and the review queue."""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..db import get_db
from ..services import checks, coverage, quality, rules
from .projects import project_or_404

router = APIRouter(prefix="/api/projects/{pid}/quality", tags=["quality"])


class ValidateRequest(BaseModel):
    image_ids: Optional[list[int]] = None
    statuses: Optional[list[str]] = None
    low_conf: float = quality.LOW_CONF


@router.get("/health")
def health(pid: int, db: Session = Depends(get_db)):
    return quality.dataset_health(db, project_or_404(db, pid))


@router.post("/validate")
def validate(pid: int, body: ValidateRequest, db: Session = Depends(get_db)):
    return quality.run_validation(db, project_or_404(db, pid), body.image_ids, body.statuses, body.low_conf)


@router.get("/queue")
def queue(pid: int, flag: str = "", limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    return quality.review_queue(db, project_or_404(db, pid), flag=flag, limit=max(1, min(limit, 500)),
                                offset=max(0, offset))


@router.get("/coverage")
def get_coverage(pid: int, db: Session = Depends(get_db)):
    """Per class: who labeled it (you / SAM 3 prompt / trained model), what is missing, and the next step."""
    return coverage.coverage(db, project_or_404(db, pid))


class CheckRequest(BaseModel):
    image_ids: Optional[list[int]] = None
    statuses: list[str] = ["auto"]
    route: bool = True
    remove_stray: bool = True


@router.post("/check")
def check(pid: int, body: CheckRequest, db: Session = Depends(get_db)):
    """Rule-check machine-labeled images and route them: review, or fix with the reason."""
    p = project_or_404(db, pid)
    wanted = set(body.image_ids or [])
    imgs = [im for im in p.images if (im.id in wanted if wanted else im.status in body.statuses)]
    try:
        return checks.check_images(db, p, imgs, actor="human", route=body.route, remove_stray=body.remove_stray)
    except checks.CheckError as e:
        raise HTTPException(400, str(e))


@router.post("/rules/learn")
def learn_rules(pid: int, db: Session = Depends(get_db)):
    """Learn each class's rules (count per image, required, inside) from the images a person labeled."""
    p = project_or_404(db, pid)
    try:
        rules.save(p, rules.learn(p))
    except rules.RulesError as e:
        raise HTTPException(400, str(e))
    db.commit()
    return rules.describe(p)
