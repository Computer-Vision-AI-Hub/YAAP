from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from ..db import get_db
from ..schemas import AnnotationsReplace, RestoreRequest
from ..serializers import serialize_ann
from ..services import annotations as ann_svc
from ..services import status as status_svc
from ..web import image_or_404, refuse_if_assigned, save_checked

router = APIRouter(prefix="/api/projects/{pid}/images/{iid}/annotations", tags=["annotations"])


@router.get("")
def get_annotations(pid: int, iid: int, db: Session = Depends(get_db)):
    im = image_or_404(db, pid, iid)
    return [serialize_ann(a) for a in im.annotations]


@router.put("")
def replace_annotations(pid: int, iid: int, body: AnnotationsReplace,
                        db: Session = Depends(get_db)):
    """The editor's autosave (see save_checked). 423 while a team member has the image."""
    im = image_or_404(db, pid, iid)
    refuse_if_assigned(db, im)
    return save_checked(db, im, body)


@router.get("/history")
def annotation_history(pid: int, iid: int, uid: str = "", db: Session = Depends(get_db)):
    """Newest first: every recorded change to this image's annotations (or to one, by uid)."""
    image_or_404(db, pid, iid)
    return [ann_svc.serialize_revision(r) for r in ann_svc.history(db, iid, uid or None)]


@router.post("/restore")
def restore(pid: int, iid: int, body: RestoreRequest, db: Session = Depends(get_db)):
    """Put one annotation back to a revision (revision_id), or the whole image back to a moment (at)."""
    im = image_or_404(db, pid, iid)
    refuse_if_assigned(db, im)
    try:
        if body.revision_id is not None:
            ann_svc.restore_revision(db, im, body.revision_id, actor="human")
            result = {"restored": 1, "removed": 0}
        elif body.at is not None:
            result = ann_svc.restore_image(db, im, body.at.replace(tzinfo=None), actor="human")
        else:
            raise HTTPException(422, "Give revision_id or at.")
    except ann_svc.AnnotationError as e:
        db.rollback()
        raise HTTPException(409, str(e))
    db.flush()
    db.expire(im, ["annotations"])
    status_svc.set_status(im, "labeled", "human")
    db.commit()
    return {**result, "status": im.status, "annotations": [serialize_ann(a) for a in im.annotations]}
