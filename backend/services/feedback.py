"""What people corrected in machine output, and what they said about it — the signal an
agent tunes its strategy (prompts, thresholds, the next Bootstrap round) from, without
having to look at the images itself. Read from annotation history, so it needs nothing
extra from the reviewer; a typed remark adds the why."""
from __future__ import annotations

import json
from collections import defaultdict

from ..db import AnnotationRevision, Event, ImageAsset, Project
from . import jobs

REVIEWED = ("approved", "labeled", "fix")   # a person gave these a verdict
ADJUSTED_IOU = 0.85          # a human edit moving a box less than this much counts as "adjusted"
MAX_REMARK = 500


def _box(rev: AnnotationRevision):
    try:
        return jobs.box_of(rev.kind, json.loads(rev.data or "{}"))
    except ValueError:
        return None


def add_remark(db, project: Project, text: str, *, actor: str = "human", class_id: int | None = None,
               image_id: int | None = None) -> Event:
    text = " ".join(text.split())[:MAX_REMARK]
    if not text:
        raise ValueError("The remark is empty.")
    ev = jobs.emit(db, project.id, "feedback", text, actor=actor, data={"class_id": class_id, "image_id": image_id})
    db.commit()
    return ev


def remarks(db, project: Project, since_event_id: int = 0, limit: int = 50) -> list[dict]:
    rows = (db.query(Event).filter(Event.project_id == project.id, Event.kind == "feedback", Event.id > since_event_id)
            .order_by(Event.id.desc()).limit(limit).all())
    names = {c.id: c.name for c in project.classes}
    out = []
    for e in rows:
        d = json.loads(e.data or "{}")
        out.append({"id": e.id, "text": e.message, "actor": e.actor, "class": names.get(d.get("class_id")),
                    "image_id": d.get("image_id"), "created_at": e.created_at.isoformat() if e.created_at else None})
    return out


def stats(db, project: Project, job_id: int | None = None) -> dict:
    """Per class: of the machine-made objects on images a person gave a verdict, how many were
    kept as they were, adjusted, given another class, or deleted — and how many objects the
    person had to add that the machine missed. job_id limits it to one job's output."""
    status = dict(db.query(ImageAsset.id, ImageAsset.status).filter(ImageAsset.project_id == project.id))
    revs = (db.query(AnnotationRevision).filter(AnnotationRevision.image_id.in_(list(status) or [0]))
            .order_by(AnnotationRevision.id).all())
    by_uid: dict[str, list[AnnotationRevision]] = defaultdict(list)
    for r in revs:
        by_uid[r.annotation_uid].append(r)
    names = {c.id: c.name for c in project.classes}
    row = lambda: {"machine_objects": 0, "kept": 0, "adjusted": 0, "relabeled": 0, "deleted": 0,   # noqa: E731
                   "rejected_with_image": 0, "missed_by_machine": 0}
    per = defaultdict(row)
    machine_images: set[int] = set()
    for chain in by_uid.values():
        first = chain[0]
        if first.actor in ("job", "agent") and (job_id is None or first.job_id == job_id):
            machine_images.add(first.image_id)
    for uid, chain in by_uid.items():
        first, last = chain[0], chain[-1]
        if first.image_id not in machine_images:
            continue
        if first.actor in ("job", "agent"):
            if (job_id is not None and first.job_id != job_id) or status.get(first.image_id) not in REVIEWED:
                continue
            c = per[names.get(first.class_id, "?")]
            c["machine_objects"] += 1
            human = [r for r in chain[1:] if r.actor == "human"]
            if status[first.image_id] == "fix":
                c["rejected_with_image"] += 1
            elif last.op == "delete" and last.actor == "human":
                c["deleted"] += 1
            elif not human:
                c["kept"] += 1
            elif last.class_id != first.class_id:
                c["relabeled"] += 1
            else:
                a, b = _box(first), _box(last)
                c["adjusted" if a and b and jobs.iou(a, b) < ADJUSTED_IOU else "kept"] += 1
        elif first.actor == "human" and first.op == "create" and status.get(first.image_id) in REVIEWED:
            if last.op != "delete":
                per[names.get(last.class_id, "?")]["missed_by_machine"] += 1
    classes = []
    for name, c in sorted(per.items()):
        n = c["machine_objects"]
        classes.append({"class": name, **c, "keep_rate": round(c["kept"] / n, 3) if n else None})
    worst = sorted((c for c in classes if c["machine_objects"] >= 5 and c["keep_rate"] is not None),
                   key=lambda c: c["keep_rate"])
    return {"classes": classes, "images_with_machine_output": len(machine_images),
            "weakest_classes": [c["class"] for c in worst[:3] if c["keep_rate"] < 0.8]}
