"""Helpers for the HTTP layer, shared by main's routers (backend/routers/) and the members' app (team_app.py):
404 lookups, the team-mode lock as an HTTP answer, and the editor's checked save."""
from fastapi import HTTPException
from sqlalchemy import update
from sqlalchemy.orm import Session

from .db import ImageAsset, LabelClass, Project
from .schemas import AnnotationsReplace
from .serializers import serialize_ann
from .services import annotations as ann_svc
from .services import geometry
from .services import status as status_svc
from .services.team import locks


def project_or_404(db: Session, pid: int) -> Project:
    p = db.get(Project, pid)
    if not p:
        raise HTTPException(404, "Project not found")
    return p


def image_or_404(db: Session, pid: int, iid: int) -> ImageAsset:
    im = db.get(ImageAsset, iid)
    if not im or im.project_id != pid:
        raise HTTPException(404, "Image not found")
    return im


def refuse_if_assigned(db, im: ImageAsset):
    """423 (not 409 — the editor answers 409 by merging and retrying) while a team member has the image."""
    name = locks.locked_by(db, im.id)
    if name:
        raise HTTPException(423, locks.message(name))


def save_checked(db, im: ImageAsset, body: AnnotationsReplace, *, actor: str = "human", annotator: str = "") -> dict:
    """The editor's save, shared by main's app and the members' app: the full set of an image is diffed
    against what is stored (by uid — services.annotations.save_set), so ids stay stable and every change
    leaves a revision. `source` in the body is not trusted: writes here are a person's.
    With expect_ids the save is refused (409) if the image no longer holds exactly the annotations the
    client last saw — a background job or another tab changed it; the editor then merges and retries.
    Boxes of a class deleted meanwhile are dropped (their class's other boxes are already gone) instead
    of refusing the whole save; the answer says how many."""
    pid = im.project_id
    if body.expect_ids is not None:
        # the no-op UPDATE takes the write lock first, so nothing can change between check and write
        db.execute(update(ImageAsset).where(ImageAsset.id == im.id).values(status=ImageAsset.status)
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
    stored = {x.uid: (x.kind, x.data_obj) for x in im.annotations}
    for k, a in enumerate(body.annotations):            # inside the image, with an area, uncrossed, the project's kind
        if stored.get(a.uid) == (a.kind, a.data):         # untouched: an old shape never blocks saving the others
            continue
        try:
            a.kind, a.data = geometry.normalize(a.kind, a.data, im.width, im.height, task)
        except geometry.GeometryError as e:
            raise HTTPException(422, f"Shape {k + 1} of {im.filename}: {e}.")
    valid_classes = {c.id for c in db.query(LabelClass).filter_by(project_id=pid)}
    keep = [a for a in body.annotations if a.class_id in valid_classes]
    anns = ann_svc.save_set(db, im, keep, actor=actor, annotator=annotator)
    db.flush()
    db.expire(im, ["annotations"])
    was_fix = im.status == "fix"
    status_svc.set_status(im, "labeled", actor)
    if was_fix and actor != "member":          # fixed by hand: the reviewer's complaint no longer applies
        im.review_note = ""
    db.commit()
    # same order as sent (minus dropped ones), so the client can map the ids/uids onto its shapes
    return {"annotations": [serialize_ann(a) for a in anns], "status": im.status, "review_note": im.review_note or "",
            "dropped_unknown_class": len(body.annotations) - len(keep)}
