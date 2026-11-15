from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import update
from sqlalchemy.orm import Session

from ..db import Annotation, ImageAsset, LabelClass, get_db
from ..schemas import AnnotationsReplace, RestoreRequest
from ..services import annotations as ann_svc
from ..services import status as status_svc
from .images import _img

router = APIRouter(prefix="/api/projects/{pid}/images/{iid}/annotations", tags=["annotations"])


def serialize_ann(a: Annotation) -> dict:
    return {"id": a.id, "uid": a.uid, "class_id": a.class_id, "kind": a.kind, "data": a.data_obj,
            "source": a.source, "confidence": a.confidence, "origin": a.origin or "",
            "source_model": a.source_model or "", "source_agent": a.source_agent or "",
            "job_id": a.job_id, "revision": a.revision or 0}


@router.get("")
def get_annotations(pid: int, iid: int, db: Session = Depends(get_db)):
    im = _img(db, pid, iid)
    return [serialize_ann(a) for a in im.annotations]


@router.put("")
def replace_annotations(pid: int, iid: int, body: AnnotationsReplace,
                        db: Session = Depends(get_db)):
    """The editor autosaves by sending the full annotation set of an image; it is diffed against
    what is stored (by uid — services.annotations.save_set), so ids stay stable and every change
    leaves a revision. `source` in the body is not trusted: writes here are a person's.
    With expect_ids the save is refused (409) if the image no longer holds exactly the annotations the
    client last saw — a background job or another tab changed it; the editor then merges and retries.
    Boxes of a class deleted meanwhile are dropped (their class's other boxes are already gone) instead
    of refusing the whole save; the answer says how many."""
    im = _img(db, pid, iid)
    if body.expect_ids is not None:
        # the no-op UPDATE takes the write lock first, so nothing can change between check and write
        db.execute(update(ImageAsset).where(ImageAsset.id == iid).values(status=ImageAsset.status)
                   .execution_options(synchronize_session=False))
        db.expire(im)
        if sorted(a.id for a in im.annotations) != sorted(body.expect_ids):
            db.rollback()
            raise HTTPException(409, "This image was changed elsewhere (a job or another tab) — merging.")
    task = im.project.task_type
    if task == "classify":
        if any(a.kind != "classification" for a in body.annotations):
            raise HTTPException(422, "A classification project stores one class tag per image — no boxes or outlines.")
        if len(body.annotations) > 1:
            raise HTTPException(422, "A classification image has one class tag, not several.")
    elif any(a.kind == "classification" for a in body.annotations):
        raise HTTPException(422, f"A {task} project stores boxes/outlines, not image class tags.")
    valid_classes = {c.id for c in db.query(LabelClass).filter_by(project_id=pid)}
    keep = [a for a in body.annotations if a.class_id in valid_classes]
    anns = ann_svc.save_set(db, im, keep, actor="human")
    db.flush()
    db.expire(im, ["annotations"])
    status_svc.set_status(im, "labeled", "human")
    db.commit()
    # same order as sent (minus dropped ones), so the client can map the ids/uids onto its shapes
    return {"annotations": [serialize_ann(a) for a in anns], "status": im.status,
            "dropped_unknown_class": len(body.annotations) - len(keep)}


@router.get("/history")
def annotation_history(pid: int, iid: int, uid: str = "", db: Session = Depends(get_db)):
    """Newest first: every recorded change to this image's annotations (or to one, by uid)."""
    _img(db, pid, iid)
    return [ann_svc.serialize_revision(r) for r in ann_svc.history(db, iid, uid or None)]


@router.post("/restore")
def restore(pid: int, iid: int, body: RestoreRequest, db: Session = Depends(get_db)):
    """Put one annotation back to a revision (revision_id), or the whole image back to a moment (at)."""
    im = _img(db, pid, iid)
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
