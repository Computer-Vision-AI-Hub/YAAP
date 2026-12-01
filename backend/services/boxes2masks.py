"""Boxes → outlines: every box in a segmentation project becomes the outline SAM draws for it (a SAM box prompt per box).
A box SAM cannot match to a mask stays a box. The converted images go back to "auto" (the new outlines are unchecked),
the run is a normal job — log, cancel, roll back (the boxes come back)."""
from __future__ import annotations

import json

from sqlalchemy.exc import OperationalError

from ..db import AutolabelJob, ImageAsset, Project, SessionLocal
from ..log import log as _logger
from ..schemas import BoxesToOutlinesRequest
from . import annotations as ann_svc
from . import jobs, sam, status, storage

MIN_IOU = 0.5          # the mask's box must overlap the given box at least this much, else the mask is another object


class BoxesToOutlinesError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def as_box(a) -> dict | None:
    """The box an annotation is: a bbox, or the 4-point axis-aligned rectangle a box becomes in a segmentation project
    (an import or a saved box). → {x, y, w, h} or None for a real outline."""
    d = a.data_obj
    if a.kind == "bbox":
        return {"x": d["x"], "y": d["y"], "w": d["w"], "h": d["h"]}
    pts = d.get("points") or []
    if a.kind == "polygon" and len(pts) == 4:
        xs, ys = sorted({round(p[0], 3) for p in pts}), sorted({round(p[1], 3) for p in pts})
        if len(xs) == 2 and len(ys) == 2 and all((round(p[0], 3) in xs and round(p[1], 3) in ys) for p in pts) \
                and len({(round(p[0], 3), round(p[1], 3)) for p in pts}) == 4:
            return {"x": xs[0], "y": ys[0], "w": xs[1] - xs[0], "h": ys[1] - ys[0]}
    return None


def scope(p: Project, req: BoxesToOutlinesRequest) -> list[ImageAsset]:
    return [im for im in p.images if (not req.image_ids or im.id in req.image_ids)
            and any(as_box(a) for a in im.annotations)]


def start(db, p: Project, req: BoxesToOutlinesRequest, *, actor: str = "human", agent: str = "",
          request_key: str = "") -> tuple[AutolabelJob, list[int]]:
    again = jobs.find_by_key(db, p.id, request_key)
    if isinstance(again, AutolabelJob):
        return again, []
    busy = jobs.busy_with(db, p.id)
    if busy:
        raise BoxesToOutlinesError("JOB_RUNNING", busy)
    if p.task_type != "segment":
        raise BoxesToOutlinesError("NOT_SEGMENT", "Boxes become outlines only in a segmentation project.")
    if req.model_name not in sam.SAM_MODELS:
        raise BoxesToOutlinesError("BAD_MODEL", f"Unknown SAM model '{req.model_name}'.")
    images = scope(p, req)
    if not images:
        raise BoxesToOutlinesError("NO_BOXES", "No box to convert — every annotation here is already an outline.")
    job = jobs.open_job(db, p.id, "boxes_to_outlines", total=len(images), actor=actor, agent=agent,
                        params={"model_name": req.model_name, "simplify": req.simplify}, request_key=request_key,
                        cls=AutolabelJob, model_name=f"{req.model_name} · boxes → outlines")
    db.commit()
    return job, [im.id for im in images]


def _best(results: list[dict], box: dict) -> dict | None:
    scored = [(jobs.iou(r["bbox"], box), r) for r in results if r.get("bbox")]
    scored = [x for x in scored if x[0] >= MIN_IOU]
    return max(scored, key=lambda x: x[0])[1] if scored else None


def run(pid: int, jid: int, image_ids: list[int], req: BoxesToOutlinesRequest):
    db = SessionLocal()
    try:
        job = db.get(AutolabelJob, jid)
        skipped, labeled, log = [], [], []
        converted = kept = 0
        back = {s: 0 for s in status.PERSON}
        cancelled = False
        tracker = jobs.Tracker(db, job.job_id) if job.job_id else None
        seen = {im.id: im.status for im in db.query(ImageAsset).filter(ImageAsset.id.in_(image_ids))}
        for n, iid in enumerate(image_ids, 1):
            if job.job_id and jobs.is_cancelled(db, job.job_id):
                cancelled = True
                break
            im = db.get(ImageAsset, iid)
            if im is None:
                job.processed += 1
                continue
            path = storage.image_path(pid, im.filename)
            line = f"[{n}/{job.total}] {im.filename}"
            matches, todo = [], []                                 # (box annotation, SAM result) · the boxes it looked at
            try:
                if not path.exists():
                    raise sam.SamError("file missing")
                todo = [a for a in im.annotations if as_box(a)]
                for a in todo:
                    box = as_box(a)
                    res = sam.predict(str(path), req.model_name,
                                      {"type": "box", "box": [box["x"], box["y"], box["x"] + box["w"], box["y"] + box["h"]]},
                                      req.device, req.simplify)
                    best = _best(res, box)
                    if best and len(best.get("polygon") or []) >= 3:
                        matches.append((a, best))
            except sam.SamError as e:
                skipped.append(im.filename)
                log.append(f"{line} — failed: {e}")
                matches = []
            else:
                try:
                    if matches and not jobs.claim_image(db, iid, seen[iid]):
                        db.rollback()
                        log.append(f"{line} — changed by hand meanwhile, left alone")
                    elif matches:
                        db.expire(im, ["annotations"])
                        for a, r in matches:
                            ann_svc.add(db, im.id, a.class_id, "polygon", {"points": r["polygon"]}, actor="job",
                                        confidence=r["score"], origin="sam", source_model=req.model_name,
                                        job_id=job.job_id or None)
                            ann_svc.remove(db, a, actor="job", job_id=job.job_id or None)
                        db.flush()
                        db.expire(im, ["annotations"])
                        status.set_status(im, status.AUTO, "job")
                        labeled.append(iid)
                        job.images_labeled += 1
                        job.annotations_added += len(matches)
                        converted += len(matches)
                        total_boxes = sum(1 for _ in matches)
                        kept_here = len(todo) - len(matches)
                        kept += kept_here
                        if seen[iid] in status.PERSON:
                            back[seen[iid]] += 1
                        if tracker:
                            tracker.touched(iid, seen[iid])
                        log.append(f"{line} — {total_boxes} box(es) → outline(s)"
                                   + (f", {kept_here} kept as box(es): no matching mask" if kept_here else "")
                                   + (f" · was {seen[iid]}, now auto" if seen[iid] in status.PERSON else ""))
                    else:
                        kept += len(todo)
                        log.append(f"{line} — no mask matched, boxes kept")
                    db.commit()
                except OperationalError as e:              # e.g. "database is locked": this image only
                    db.rollback()
                    skipped.append(im.filename)
                    log.append(f"{line} — not saved, database busy ({e.orig}); run again to retry")
            job.processed += 1
            job.skipped = json.dumps(skipped)
            job.labeled_image_ids = json.dumps(labeled)
            job.log = "\n".join(log[-300:])
            if tracker:
                tracker.step(job.processed)
            db.commit()
        if job.job_id:
            jobs.close_job(db, job.job_id, "cancelled" if cancelled else "done", states=tracker.states,
                           result={"images_labeled": job.images_labeled, "annotations_added": job.annotations_added,
                                   "converted": converted, "kept_as_boxes": kept, "skipped": len(skipped),
                                   "labeled_image_ids": labeled[:2000], "back_to_review": back})
        db.commit()
    except Exception as e:
        _logger.exception("background job failed")
        db.rollback()
        job = db.get(AutolabelJob, jid)
        if job:
            if job.job_id:
                jobs.close_job(db, job.job_id, "failed", error=str(e))
            db.commit()
    finally:
        db.close()
