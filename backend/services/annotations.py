"""Every annotation write goes through here: stable uids, a revision per change, and
provenance decided by the channel the write came through (never by the request).

Actors: "human" (the browser), "agent" (MCP), "job" (a model run), "member" (a team member
annotating on main; counts as a person, and their name is kept in `annotator`). While an image
is assigned to a member, writes by anyone else are refused (IMAGE_ASSIGNED). A revision row holds
the annotation's state *after* the change — for a delete, its last state — so any point
in its history can be put back, and a whole job can be rolled back.
"""
from __future__ import annotations

import datetime as dt
import json

from sqlalchemy import func

from ..db import Annotation, AnnotationRevision, ImageAsset, LabelClass, new_uid, now
from .team import locks

ACTORS = ("human", "agent", "job", "member")
# a person dragging a box autosaves every 700 ms: their consecutive updates to one annotation
# within this window are one revision, not hundreds
COALESCE_SECONDS = 600
_SOURCE_ACTOR = {"manual": "human", "model": "job", "agent": "agent"}


class AnnotationError(ValueError):
    """A write that can't be done as asked; .code is machine-readable (MCP hands it to the agent)."""
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def guard(db, image_id: int, actor: str):
    """Refuse a write to an image a team member is working on, unless it is that member's own."""
    if actor == "member":
        return
    name = locks.locked_by(db, image_id)
    if name:
        raise AnnotationError("IMAGE_ASSIGNED", locks.message(name))


# ── revisions ────────────────────────────────────────────────────────
def _record(db, a: Annotation, op: str, actor: str, job_id: int | None = None) -> AnnotationRevision:
    a.revision = (a.revision or 0) + 1
    rev = AnnotationRevision(
        annotation_uid=a.uid, image_id=a.image_id, revision=a.revision, op=op, class_id=a.class_id,
        kind=a.kind, data=a.data, confidence=a.confidence, source=a.source, origin=a.origin or "",
        source_model=a.source_model or "", source_agent=a.source_agent or "", annotator=a.annotator or "",
        actor=actor, job_id=job_id)
    db.add(rev)
    return rev


def _baseline(db, a: Annotation):
    """An annotation whose original state was never recorded (imported, or older than
    history) gets it written down just before its first change."""
    if not a.uid:
        a.uid = new_uid()
    if not a.revision:
        _record(db, a, "create", _SOURCE_ACTOR.get(a.source, "human"), a.job_id)


def _latest(db, a: Annotation) -> AnnotationRevision | None:
    return (db.query(AnnotationRevision)
            .filter_by(annotation_uid=a.uid, revision=a.revision).order_by(AnnotationRevision.id.desc()).first())


# ── single writes ────────────────────────────────────────────────────
def add(db, image_id: int, class_id: int, kind: str, data: dict, *, actor: str, source: str | None = None,
        confidence: float = 1.0, origin: str = "", source_model: str = "", source_agent: str = "",
        job_id: int | None = None, uid: str | None = None, op: str = "create", annotator: str = "") -> Annotation:
    guard(db, image_id, actor)
    a = Annotation(image_id=image_id, class_id=class_id, kind=kind, data=json.dumps(data), annotator=annotator,
                   source=source or {"human": "manual", "member": "manual", "agent": "agent", "job": "model"}[actor],
                   confidence=confidence, origin=origin, uid=uid or new_uid(), source_model=source_model,
                   source_agent=source_agent, job_id=job_id, revision=0)
    db.add(a)
    _record(db, a, op, actor, job_id)
    return a


def change(db, a: Annotation, *, actor: str, class_id: int | None = None, data: dict | None = None,
           source_agent: str = "", job_id: int | None = None, coalesce: bool = False, annotator: str = "") -> bool:
    """Change class and/or geometry. → False if nothing differs. The editor passes
    coalesce=True (see COALESCE_SECONDS). An edit by a person or an agent takes over
    `source`; `source_model` stays, so it still says which model first drew it."""
    new_data = a.data if data is None else json.dumps(data)
    new_class = a.class_id if class_id is None else class_id
    if new_class == a.class_id and json.loads(new_data) == a.data_obj:
        return False
    guard(db, a.image_id, actor)
    _baseline(db, a)
    last = _latest(db, a) if coalesce else None
    a.class_id, a.data = new_class, new_data
    if actor in ("human", "member"):
        a.source, a.confidence = "manual", 1.0
        a.annotator = annotator          # main's own edit clears the member's name
    elif actor == "agent":
        a.source, a.source_agent = "agent", source_agent or a.source_agent
    if (last is not None and last.op == "update" and last.actor == actor and last.job_id is None
            and (now() - last.created_at).total_seconds() < COALESCE_SECONDS):
        last.class_id, last.data, last.source, last.confidence = a.class_id, a.data, a.source, a.confidence
        last.source_agent, last.annotator = a.source_agent or "", a.annotator or ""
    else:
        _record(db, a, "update", actor, job_id)
    return True


def remove(db, a: Annotation, *, actor: str, job_id: int | None = None):
    guard(db, a.image_id, actor)
    _baseline(db, a)
    _record(db, a, "delete", actor, job_id)
    db.delete(a)


def remove_class(db, class_id: int, *, actor: str = "human"):
    """A class is being deleted: its annotations go with it (their history stays, but can
    only be read — there is no class left to restore them into). → the ids of the images that lost annotations."""
    touched: set[int] = set()
    for a in db.query(Annotation).filter(Annotation.class_id == class_id).all():
        touched.add(a.image_id)
        remove(db, a, actor=actor)
    return touched


# ── the editor's save ────────────────────────────────────────────────
def _same(a: Annotation, class_id: int, kind: str, data: dict) -> bool:
    return a.class_id == class_id and a.kind == kind and a.data_obj == data


def save_set(db, im: ImageAsset, incoming: list, *, actor: str = "human", source_agent: str = "",
             annotator: str = "") -> list[Annotation]:
    """Make the image hold exactly `incoming` (objects with class_id, kind, data, and
    optionally uid, source, confidence, origin) by diffing against what is stored:
    a known uid is updated in place, an unknown or missing one is inserted, and stored
    annotations that weren't sent are deleted. Shapes sent without a uid first claim an
    identical stored one, so a client that doesn't know uids causes no churn either.
    → the resulting annotations, in the order sent."""
    guard(db, im.id, actor)
    person = actor in ("human", "member")
    stored = list(im.annotations)
    by_uid = {a.uid: a for a in stored if a.uid}
    claimed: set[int] = set()
    plan: list[tuple] = []
    for item in incoming:                       # pass 1: by uid
        a = by_uid.get(getattr(item, "uid", None) or "")
        if a is not None and a.id not in claimed and a.kind == item.kind:
            claimed.add(a.id)
        else:
            a = None
        plan.append((item, a))
    for i, (item, a) in enumerate(plan):        # pass 2: by content
        if a is None:
            a = next((s for s in stored if s.id not in claimed and _same(s, item.class_id, item.kind, item.data)), None)
            if a is not None:
                claimed.add(a.id)
                plan[i] = (item, a)
    for a in stored:
        if a.id not in claimed:
            remove(db, a, actor=actor)
    out = []
    for item, a in plan:
        if a is None:
            # the browser may say a shape came from a model tool it ran for the user (SAM);
            # it can never claim more than that
            src = "model" if person and getattr(item, "source", "") == "model" else None
            a = add(db, im.id, item.class_id, item.kind, item.data, actor=actor, source=src,
                    confidence=float(getattr(item, "confidence", 1.0)) if src else 1.0,
                    origin=(getattr(item, "origin", "") or "") if src else "",
                    source_model="sam3.pt" if src and getattr(item, "origin", "") == "sam" else "",
                    source_agent=source_agent, annotator=annotator)
        else:
            change(db, a, actor=actor, class_id=item.class_id, data=item.data, source_agent=source_agent,
                   coalesce=person, annotator=annotator)
        out.append(a)
    return out


# ── history ──────────────────────────────────────────────────────────
def serialize_revision(r: AnnotationRevision) -> dict:
    return {"id": r.id, "uid": r.annotation_uid, "image_id": r.image_id, "revision": r.revision, "op": r.op,
            "class_id": r.class_id, "kind": r.kind, "data": json.loads(r.data or "{}"),
            "confidence": r.confidence, "source": r.source, "source_model": r.source_model or "",
            "source_agent": r.source_agent or "", "annotator": r.annotator or "", "actor": r.actor, "job_id": r.job_id,
            "created_at": r.created_at.isoformat() if r.created_at else None}


def history(db, image_id: int, uid: str | None = None, limit: int = 500) -> list[AnnotationRevision]:
    q = db.query(AnnotationRevision).filter_by(image_id=image_id)
    if uid:
        q = q.filter_by(annotation_uid=uid)
    return q.order_by(AnnotationRevision.id.desc()).limit(limit).all()


def _put_back(db, rev: AnnotationRevision, actor: str) -> Annotation:
    """Make the annotation `rev` describes exist in that state again."""
    guard(db, rev.image_id, actor)
    if db.get(LabelClass, rev.class_id) is None:
        raise AnnotationError("CLASS_GONE", "The class this annotation had was deleted — it can't be restored.")
    a = db.query(Annotation).filter_by(uid=rev.annotation_uid).first()
    if a is None:
        last = db.query(func.max(AnnotationRevision.revision)).filter_by(annotation_uid=rev.annotation_uid).scalar()
        a = Annotation(image_id=rev.image_id, uid=rev.annotation_uid, revision=last or 0)
        db.add(a)
    else:
        _baseline(db, a)
    a.class_id, a.kind, a.data, a.confidence = rev.class_id, rev.kind, rev.data, rev.confidence
    a.source, a.origin = rev.source, rev.origin or ""
    a.source_model, a.source_agent, a.job_id = rev.source_model or "", rev.source_agent or "", rev.job_id
    a.annotator = rev.annotator or ""
    _record(db, a, "restore", actor)
    return a


def restore_revision(db, im: ImageAsset, rev_id: int, *, actor: str = "human") -> Annotation:
    rev = db.get(AnnotationRevision, rev_id)
    if rev is None or rev.image_id != im.id:
        raise AnnotationError("REVISION_NOT_FOUND", "No such revision on this image.")
    return _put_back(db, rev, actor)


def _state_at(db, image_id: int, when: dt.datetime) -> dict[str, AnnotationRevision | None]:
    """uid → the revision that was current at `when` (None: didn't exist or was deleted)."""
    state: dict[str, AnnotationRevision | None] = {}
    for r in (db.query(AnnotationRevision).filter(AnnotationRevision.image_id == image_id)
              .order_by(AnnotationRevision.id).all()):
        if r.created_at <= when:
            state[r.annotation_uid] = None if r.op == "delete" else r
        else:
            state.setdefault(r.annotation_uid, None)
    return state


def restore_image(db, im: ImageAsset, when: dt.datetime, *, actor: str = "human") -> dict:
    """Put the image's annotations back to what they were at `when`. Annotations whose
    history starts later are removed; ones with no recorded history are left alone."""
    restored = removed = 0
    current = {a.uid: a for a in im.annotations}
    for uid, rev in _state_at(db, im.id, when).items():
        a = current.get(uid)
        if rev is None:
            if a is not None:
                remove(db, a, actor=actor)
                removed += 1
        elif a is None or not (_same(a, rev.class_id, rev.kind, json.loads(rev.data or "{}"))):
            _put_back(db, rev, actor)
            restored += 1
    return {"restored": restored, "removed": removed}


# ── job rollback ─────────────────────────────────────────────────────
def rollback_job(db, job_id: int, *, actor: str = "human") -> dict:
    """Undo what a job did to annotations: each one it touched goes back to its state
    just before the job (created ones are removed). An annotation somebody changed
    *after* the job is left as it is and counted in `kept_later_edits` — rolling a job
    back never destroys newer work. → counts and the image ids involved."""
    revs = (db.query(AnnotationRevision).filter(AnnotationRevision.job_id == job_id)
            .order_by(AnnotationRevision.id).all())
    first: dict[str, AnnotationRevision] = {}
    last: dict[str, AnnotationRevision] = {}
    for r in revs:
        first.setdefault(r.annotation_uid, r)
        last[r.annotation_uid] = r
    out = {"removed": 0, "restored": 0, "kept_later_edits": 0, "image_ids": set(), "kept_image_ids": set()}
    locked = locks.locked_ids(db, {r.image_id for r in revs})
    for uid, f in first.items():
        if f.image_id in locked:                     # a team member is working on it: leave it alone
            out["kept_later_edits"] += 1
            out["kept_image_ids"].add(f.image_id)
            continue
        later = (db.query(AnnotationRevision).filter(AnnotationRevision.annotation_uid == uid,
                                                     AnnotationRevision.revision > last[uid].revision).all())
        if later and not all(r.job_id == job_id for r in later):    # edited, deleted or restored by somebody else since
            out["kept_later_edits"] += 1
            out["kept_image_ids"].add(f.image_id)
            continue
        if later and db.query(Annotation).filter_by(uid=uid).first() is None and \
                (db.query(AnnotationRevision).filter(AnnotationRevision.annotation_uid == uid,
                                                     AnnotationRevision.revision < f.revision).first() is None):
            out["image_ids"].add(f.image_id)       # the job's own rule check removed it again: nothing left to undo
            continue
        before = (db.query(AnnotationRevision)
                  .filter(AnnotationRevision.annotation_uid == uid, AnnotationRevision.revision < f.revision)
                  .order_by(AnnotationRevision.revision.desc()).first())
        a = db.query(Annotation).filter_by(uid=uid).first()
        if before is None or before.op == "delete":
            if a is not None:
                remove(db, a, actor=actor)
                out["removed"] += 1
        else:
            try:
                _put_back(db, before, actor)
                out["restored"] += 1
            except AnnotationError:
                out["kept_later_edits"] += 1
                out["kept_image_ids"].add(f.image_id)
                continue
        out["image_ids"].add(f.image_id)
    out["image_ids"] = sorted(out["image_ids"])
    out["kept_image_ids"] = sorted(out["kept_image_ids"])
    return out
