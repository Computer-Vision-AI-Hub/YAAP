"""SAM 3 "find all" over many images: validation + job registration, and the per-image
loops (class mode writes annotations, generic mode writes proposals). Called by the REST
router and the MCP tools alike."""
from __future__ import annotations

import json

from sqlalchemy.exc import OperationalError

from ..db import AutolabelJob, ImageAsset, Project, Proposal, SessionLocal
from ..log import log as _logger
from ..schemas import FindAllRequest
from . import annotations as ann_svc
from . import jobs, sam, status, storage


class FindAllError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def scope(project: Project, req: FindAllRequest) -> list[ImageAsset]:
    return [im for im in project.images
            if (not req.image_ids or im.id in req.image_ids)
            and (not req.only_unannotated or not im.annotations)]


def start(db, p: Project, req: FindAllRequest, *, actor: str = "human", agent: str = "",
          request_key: str = "") -> tuple[AutolabelJob, list[int]]:
    """Validate and register a run. → (its AutolabelJob, image ids in scope); the caller schedules run().
    A retried call with the same request_key returns the first run and no image ids (nothing to schedule)."""
    again = jobs.find_by_key(db, p.id, request_key)
    if isinstance(again, AutolabelJob):
        return again, []
    busy = jobs.busy_with(db, p.id)
    if busy:
        raise FindAllError("JOB_RUNNING", busy)
    if p.task_type == "classify":
        raise FindAllError("NOT_FOR_CLASSIFY", "Find-all produces boxes/polygons — not available for classification projects.")
    if req.model_name not in sam.SAM_MODELS:
        raise FindAllError("BAD_MODEL", f"Unknown SAM model '{req.model_name}'.")
    targets = req.all_targets()
    if req.mode == "generic":
        if not [x for x in req.phrases if x.strip()] and req.phrases:
            raise FindAllError("NO_PHRASES", "Give at least one generic phrase.")
    else:
        if not targets:
            raise FindAllError("NO_TARGETS", "Pick at least one class and phrase.")
        class_ids = {c.id for c in p.classes}
        if any(tg.class_id not in class_ids for tg in targets):
            raise FindAllError("CLASS_NOT_IN_PROJECT", "Unknown class")
    images = scope(p, req)
    if not images:
        raise FindAllError("NO_IMAGES", "No images match — nothing to search.")
    label = ("generic objects" if req.mode == "generic" else
             f"“{targets[0].text}”" if len(targets) == 1 else f"{len(targets)} classes")
    job = jobs.open_job(db, p.id, "find_proposals" if req.mode == "generic" else "find_all",
                        total=len(images), actor=actor, agent=agent,
                        params={"model_name": req.model_name, "mode": req.mode, "label": label,
                                "conf": req.conf, "phrases": [t.text for t in targets]},
                        request_key=request_key, cls=AutolabelJob, model_name=f"{req.model_name} · {label}")
    db.commit()
    return job, [im.id for im in images]


GENERIC_PHRASES = ["component", "part", "object"]   # SAM 3 answers noun phrases; bare "object" alone often finds little


def _run_generic(pid: int, jid: int, image_ids: list[int], req: FindAllRequest):
    """Outline everything, assign no class: results are Proposals, not Annotations."""
    db = SessionLocal()
    try:
        job = db.get(AutolabelJob, jid)
        # no nouns given: the project's class names say best what the images show ("car", "bus" find
        # vehicles, "object" doesn't); the generic nouns only for a project without classes
        phrases = ([x.strip() for x in req.phrases if x.strip()]
                   or [c.name for c in db.get(Project, pid).classes] or GENERIC_PHRASES)
        skipped, labeled, log = [], [], []
        cancelled = False
        for n, iid in enumerate(image_ids, 1):
            if job.job_id and jobs.is_cancelled(db, job.job_id):
                cancelled = True
                break
            im = db.get(ImageAsset, iid)
            if im is None:
                job.processed += 1
                continue
            path = storage.image_path(pid, im.filename)
            try:
                if not path.exists():
                    raise sam.SamError("file missing")
                by_phrase = sam.predict_phrases(str(path), req.model_name, phrases,
                                                conf=req.conf, device=req.device, simplify=req.simplify)
            except sam.SamError as e:
                skipped.append(im.filename)
                log.append(f"[{n}/{job.total}] {im.filename} — failed: {e}")
                by_phrase = None
            if by_phrase is not None:
                try:
                    # union of all phrases, one outline per object; objects already annotated are skipped
                    existing = [jobs.shape(a.class_id, a.kind, a.data_obj) for a in im.annotations]
                    kept, _ = jobs.drop_duplicates(
                        [{"cls": None, "box": r["bbox"], "poly": r["polygon"], "conf": r["score"], "r": r}
                         for rs in by_phrase.values() for r in rs], existing, req.max_overlap)
                    kept = [k["r"] for k in kept]
                    db.query(Proposal).filter(Proposal.image_id == im.id).delete()
                    for r in kept:
                        db.add(Proposal(image_id=im.id, score=r["score"],
                                        data=json.dumps({"polygon": r["polygon"], "bbox": r["bbox"]})))
                    db.commit()
                    if kept:
                        labeled.append(im.id)
                        job.images_labeled += 1
                        job.annotations_added += len(kept)
                    log.append(f"[{n}/{job.total}] {im.filename} — {len(kept)} object(s) outlined")
                except OperationalError as e:          # e.g. "database is locked": skip this image only
                    db.rollback()
                    job = db.get(AutolabelJob, jid)
                    skipped.append(im.filename)
                    log.append(f"[{n}/{job.total}] {im.filename} — not saved, database busy ({e.orig}); "
                               "run again to retry")
            job.processed += 1
            job.skipped = json.dumps(skipped)
            job.labeled_image_ids = json.dumps(labeled)
            job.log = "\n".join(log)
            if job.job_id:
                jobs.Tracker(db, job.job_id).step(job.processed)
            db.commit()
        if job.job_id:
            jobs.close_job(db, job.job_id, "cancelled" if cancelled else "done",
                           result={"images": job.images_labeled, "proposals": job.annotations_added,
                                   "skipped": len(skipped)})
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
        jobs.job_finished()


def run(pid: int, jid: int, image_ids: list[int], req: FindAllRequest):
    if req.mode == "generic":
        return _run_generic(pid, jid, image_ids, req)
    db = SessionLocal()
    try:
        job = db.get(AutolabelJob, jid)
        task = db.get(Project, pid).task_type
        targets = req.all_targets()
        skipped, labeled, log = [], [], []
        cancelled = False
        tracker = jobs.Tracker(db, job.job_id) if job.job_id else None
        # what the job saw; a change means a human edited the image meanwhile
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
            try:
                if not path.exists():
                    raise sam.SamError("file missing")
                by_phrase = sam.predict_phrases(str(path), req.model_name, [tg.text for tg in targets],
                                                conf=req.conf, device=req.device, simplify=req.simplify)
            except sam.SamError as e:
                skipped.append(im.filename)
                log.append(f"[{n}/{job.total}] {im.filename} — failed: {e}")
                by_phrase = None
            try:
                _save_matches(db, job, im, n, by_phrase, seen[iid], targets, task, req, labeled, log)
                if tracker and labeled and labeled[-1] == iid:
                    tracker.touched(iid, seen[iid])
                db.commit()
            except OperationalError as e:               # e.g. "database is locked": skip this image only
                db.rollback()
                if labeled and labeled[-1] == iid:
                    labeled.pop()
                job = db.get(AutolabelJob, jid)
                skipped.append(im.filename)
                log.append(f"[{n}/{job.total}] {im.filename} — not saved, database busy ({e.orig}); "
                           "run again to retry")
            job.processed += 1
            job.skipped = json.dumps(skipped)
            job.labeled_image_ids = json.dumps(labeled)
            job.log = "\n".join(log)
            if tracker:
                tracker.step(job.processed)
            db.commit()
        if job.job_id:
            jobs.close_job(db, job.job_id, "cancelled" if cancelled else "done", states=tracker.states,
                           result={"images_labeled": job.images_labeled, "annotations_added": job.annotations_added,
                                   "skipped": len(skipped), "labeled_image_ids": labeled[:2000],
                                   # images a person had labeled or approved: new boxes make them unchecked again
                                   "back_to_review": {s: sum(1 for i in labeled if seen.get(i) == s)
                                                      for s in status.PERSON}})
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
        jobs.job_finished()


def _save_matches(db, job, im, n, by_phrase, seen_status, targets, task, req, labeled, log):
    """Write one image's find-all matches (under the write lock taken by claim_image)."""
    iid = im.id
    if by_phrase is not None and any(by_phrase.values()) and not jobs.claim_image(db, iid, seen_status):
        db.rollback()
        log.append(f"[{n}/{job.total}] {im.filename} — changed by hand meanwhile, left alone")
        by_phrase = None
    if by_phrase is not None:
        db.expire(im, ["annotations"])          # re-read under the write lock
        existing = [jobs.shape(a.class_id, a.kind, a.data_obj) for a in im.annotations]
        # one box per object: two phrases hitting the same object, or an object already labeled
        # (segment projects store the outline, so they compare outlines)
        kept, dropped = jobs.drop_duplicates(
            [{"cls": tg.class_id, "box": r["bbox"], "poly": r["polygon"] if task == "segment" else None,
              "conf": r["score"], "r": r}
             for tg in targets for r in by_phrase.get(tg.text.strip(), [])], existing, req.max_overlap)
        added = 0
        for k in kept:
            r = k["r"]
            kind, data = ("bbox", r["bbox"]) if task == "detect" else ("polygon", {"points": r["polygon"]})
            ann_svc.add(db, im.id, k["cls"], kind, data, actor="job", confidence=r["score"], origin="sam",
                        source_model=req.model_name, job_id=job.job_id or None)
            added += 1
        if added:
            status.set_status(im, status.AUTO, "job")
            labeled.append(im.id)
            job.images_labeled += 1
            job.annotations_added += added
        log.append(f"[{n}/{job.total}] {im.filename} — {added} match(es)"
                   + (f", {dropped} duplicate(s) skipped" if dropped else "")
                   + (f" · was {seen_status}, now auto: the new boxes need a review"
                      if added and seen_status in status.PERSON else ""))
