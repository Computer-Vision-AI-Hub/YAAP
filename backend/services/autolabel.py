"""Auto-label, uncertainty ranking and model testing — the loops behind the Auto-label
page, callable from the REST routers and the MCP tools alike (no FastAPI in here)."""
from __future__ import annotations

import datetime as dt
import json
import random

from ..config import PALETTE, RFDETR_VARIANTS
from ..db import (
    AutolabelJob,
    DatasetVersion,
    ImageAsset,
    ImageScore,
    LabelClass,
    Project,
    SessionLocal,
    next_class_index,
)
from ..log import log
from . import annotations, exporter, inference, jobs, status, storage

UNCHECKED_STATUSES = status.UNCHECKED


class AutolabelError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def check_model(db, model_name: str):
    if model_name in RFDETR_VARIANTS:       # RF-DETR never loads a file
        return
    try:
        inference.resolve_weights(model_name, db)
    except inference.InferenceError as e:
        raise AutolabelError("MODEL_NOT_FOUND", str(e))


# the Auto-label page's words for a run's status: it only tells running, failed and finished apart
_AL_SHOWN = {"queued": "running", "partial": "done", "interrupted": "failed", "rolled_back": "done"}


def serialize_autolabel_job(j: AutolabelJob) -> dict:
    return {"id": j.id, "project_id": j.project_id, "model_name": j.model_name,
            "status": _AL_SHOWN.get(j.status, j.status), "job_status": j.status, "total": j.total, "processed": j.processed,
            "images_labeled": j.images_labeled, "annotations_added": j.annotations_added,
            "skipped": json.loads(j.skipped or "[]"), "log": j.log, "error": j.error,
            "job_id": j.job_id or None, "created_at": j.created_at.isoformat()}


# ── scope ────────────────────────────────────────────────────────────
def scope(db, project: Project, req) -> list[ImageAsset]:
    """The images a run would process — computed the same way before it starts (so the
    caller can be told the count) and when it runs."""
    if req.image_ids:
        images = (db.query(ImageAsset).filter(ImageAsset.id.in_(req.image_ids),
                                              ImageAsset.project_id == project.id).all())
    else:
        images = list(project.images)
    statuses = list(getattr(req, "statuses", None) or [])
    if statuses:
        images = [im for im in images if im.status in statuses]
    images.sort(key=lambda im: im.id)
    sample = int(getattr(req, "sample", 0) or 0)
    if sample and sample < len(images):
        # spread over the dataset, and the same sample for the same request (a retry, the run itself)
        rnd = random.Random(f"{project.id}:{len(images)}:{sample}:{getattr(req, 'sample_seed', 0)}")
        images = sorted(rnd.sample(images, sample), key=lambda im: im.id)
    return images


# ── auto-label ───────────────────────────────────────────────────────
def start(db, project: Project, req, *, actor: str = "human", agent: str = "",
          request_key: str = "") -> tuple[AutolabelJob, list[int]]:
    """Validate and register a run. → (its AutolabelJob, the image ids in scope). The caller
    schedules run() — nothing is processed here."""
    again = jobs.find_by_key(db, project.id, request_key)
    if isinstance(again, AutolabelJob):
        return again, []
    busy = jobs.busy_with(db, project.id)
    if busy:
        raise AutolabelError("JOB_RUNNING", busy)
    images = scope(db, project, req)
    if not images:
        raise AutolabelError("NO_IMAGES", "No images to label")
    check_model(db, req.model_name)
    try:
        inference.check_task(req.model_name, project.task_type, db)
    except inference.InferenceError as e:
        raise AutolabelError("WRONG_TASK", str(e))
    inference.announce_download(db, project.id, req.model_name)
    known = {c.name for c in project.classes}
    bad = sorted({v for v in (getattr(req, "class_map", None) or {}).values() if v and v not in known})
    if bad:
        raise AutolabelError("CLASS_NOT_IN_PROJECT", f"class_map points at classes this project doesn't have: "
                                                     f"{', '.join(bad)}")
    params = req.model_dump()
    params["image_ids"] = [] if len(images) > 200 else [im.id for im in images]
    aj = jobs.open_job(db, project.id, "autolabel", total=len(images), params=params, actor=actor, agent=agent,
                       request_key=request_key, cls=AutolabelJob, model_name=req.model_name)
    db.commit()
    return aj, [im.id for im in images]


def _map_predictions(preds: list[dict], req, by_name: dict) -> list[dict]:
    """Model class → project class (class_map; None drops it), class filter, per-class thresholds."""
    class_map = getattr(req, "class_map", None) or {}
    class_conf = getattr(req, "class_conf", None) or {}
    out = []
    for p in preds:
        name = p["class_name"]
        if req.class_filter and name not in req.class_filter:
            continue
        if name in class_map:
            if not class_map[name]:
                continue
            p = {**p, "class_name": class_map[name], "model_class": name}
        elif class_map and getattr(req, "class_map_only", False):
            continue
        if p["class_name"] not in by_name and not req.create_missing_classes:
            continue
        if p["confidence"] < class_conf.get(p["class_name"], 0.0):
            continue
        out.append(p)
    return out


def run(pid: int, autolabel_job_id: int, req, image_ids: list[int] | None = None):
    """The per-image loop. Runs after the response was sent, in its own DB session."""
    db = SessionLocal()
    job_id = None
    try:
        job = db.get(AutolabelJob, autolabel_job_id)
        job_id = job.job_id or None
        project = db.get(Project, pid)
        if image_ids:
            images = db.query(ImageAsset).filter(ImageAsset.id.in_(image_ids), ImageAsset.project_id == pid) \
                .order_by(ImageAsset.id).all()
        else:
            images = scope(db, project, req)
        by_name = {c.name: c for c in project.classes}
        names = {c.id: c.name for c in project.classes}
        labeled_ids, skipped, log_lines = [], [], []
        seen = {im.id: im.status for im in images}   # what the job saw; a change means a human edited it
        tracker = jobs.Tracker(db, job_id) if job_id else None
        replace_manual = getattr(req, "replace_manual", True)
        cancelled = False

        for im in images:
            if job_id and jobs.is_cancelled(db, job_id):
                cancelled = True
                log_lines.append(f"Cancelled after {job.processed}/{job.total} image(s).")
                break
            path = storage.image_path(pid, im.filename)
            head = f"[{job.processed + 1}/{job.total}] {im.filename}"
            if not path.exists():
                skipped.append(im.filename)
                log_lines.append(f"{head} — file missing, skipped")
            else:
                try:
                    preds = inference.predict(req.model_name, str(path), project.task_type,
                                              req.conf, req.iou, req.device, db)
                except inference.InferenceError as e:
                    skipped.append(im.filename)
                    log_lines.append(f"{head} — inference failed: {e}")
                    preds = None

                if preds is not None:
                    preds = _map_predictions(preds, req, by_name)

                if preds is not None and not preds:
                    # nothing to replace them with: existing annotations (and status) stay as they are
                    log_lines.append(f"{head} — nothing detected"
                                     + (", existing annotations kept" if req.replace_existing and im.annotations else ""))
                elif preds is not None and not jobs.claim_image(db, im.id, seen[im.id]):
                    db.rollback()
                    log_lines.append(f"{head} — changed by hand meanwhile, left alone")
                elif preds is not None:
                    db.expire(im, ["annotations"])         # re-read under the write lock
                    # "replace" swaps out what is there — a person's own annotations only if asked to
                    going = [a for a in im.annotations
                             if req.replace_existing and (replace_manual or a.source != "manual")]
                    staying = [a for a in im.annotations if a not in going]
                    existing = [jobs.shape(names.get(a.class_id), a.kind, a.data_obj) for a in staying]
                    # one box per object — a model torn between two classes, or a box already there
                    kept, dropped = jobs.drop_duplicates(
                        [jobs.shape(p["class_name"], p["kind"], p["data"], conf=p["confidence"], p=p) for p in preds],
                        existing, req.max_overlap)
                    note = f", {dropped} duplicate(s) skipped" if dropped else ""
                    if not kept:                           # every detection sits on an object already labeled
                        db.rollback()
                        log_lines.append(f"{head} — nothing new{note}")
                    else:
                        for a in going:
                            annotations.remove(db, a, actor="job", job_id=job_id)
                        added = 0
                        for k in kept:
                            p = k["p"]
                            cls = by_name.get(p["class_name"])
                            if cls is None:                # create_missing_classes (the only way here)
                                cls = LabelClass(project_id=pid, name=p["class_name"],
                                                 color=PALETTE[len(by_name) % len(PALETTE)],
                                                 order_idx=next_class_index(db, pid))
                                db.add(cls); db.flush()
                                by_name[cls.name], names[cls.id] = cls, cls.name
                            annotations.add(db, im.id, cls.id, p["kind"], p["data"], actor="job",
                                            confidence=p["confidence"], origin="autolabel",
                                            source_model=req.model_name, job_id=job_id)
                            added += 1
                        if tracker:
                            tracker.touched(im.id, seen[im.id])
                        status.set_status(im, status.AUTO, "job")
                        labeled_ids.append(im.id)
                        job.images_labeled += 1
                        job.annotations_added += added
                        log_lines.append(f"{head} — {added} object(s) found{note}")

            job.processed += 1
            job.skipped = json.dumps(skipped)
            job.labeled_image_ids = json.dumps(labeled_ids)
            job.log = "\n".join(log_lines)
            if tracker:
                tracker.step(job.processed)
            db.commit()
        job.log = "\n".join(log_lines)
        if job_id:
            jobs.close_job(db, job_id, "cancelled" if cancelled else "done", states=tracker.states,
                           result={"images_labeled": job.images_labeled, "annotations_added": job.annotations_added,
                                   "skipped": len(skipped), "labeled_image_ids": labeled_ids[:2000]})
        db.commit()
    except Exception as e:
        log.exception("background job failed")
        db.rollback()
        job = db.get(AutolabelJob, autolabel_job_id)
        if job:
            if job.job_id:
                jobs.close_job(db, job.job_id, "failed", error=str(e))
            db.commit()
    finally:
        db.close()
        jobs.job_finished()


# ── uncertainty ranking (active learning) ────────────────────────────
def start_scoring(db, project: Project, req, *, actor: str = "human", agent: str = "") -> tuple[AutolabelJob, list[int]]:
    check_model(db, req.model_name)
    # "new" = nobody has checked it yet: no labels, or only unreviewed model predictions
    # (after a Bootstrap round / find-all almost every image holds some — those are worth ranking too)
    images = [im for im in project.images if not req.only_unannotated or im.status in UNCHECKED_STATUSES]
    if not images:
        raise AutolabelError("NO_IMAGES", "No images to score.")
    aj = jobs.open_job(db, project.id, "score", total=len(images), params=req.model_dump(), actor=actor,
                       agent=agent, cls=AutolabelJob, model_name=f"uncertainty · {req.model_name}")
    db.commit()
    return aj, [im.id for im in images]


def run_scoring(pid: int, autolabel_job_id: int, image_ids: list[int], req):
    db = SessionLocal()
    try:
        job = db.get(AutolabelJob, autolabel_job_id)
        job_id = job.job_id or None
        task = db.get(Project, pid).task_type
        skipped, log = [], []
        cancelled = False
        tracker = jobs.Tracker(db, job_id) if job_id else None
        for n, iid in enumerate(image_ids, 1):
            if job_id and jobs.is_cancelled(db, job_id):
                cancelled = True
                break
            im = db.get(ImageAsset, iid)
            if im is not None:
                path = storage.image_path(pid, im.filename)
                try:
                    if not path.exists():
                        raise inference.InferenceError("file missing")
                    u = inference.uncertainty(req.model_name, str(path), task, req.device, db)
                    row = im.score or ImageScore(image_id=im.id)
                    row.uncertainty, row.model_name = u, req.model_name
                    row.created_at = dt.datetime.utcnow()
                    db.add(row)
                    job.images_labeled += 1
                    log.append(f"[{n}/{job.total}] {im.filename} — uncertainty {u:.2f}")
                except inference.InferenceError as e:
                    skipped.append(im.filename)
                    log.append(f"[{n}/{job.total}] {im.filename} — failed: {e}")
            job.processed += 1
            job.skipped = json.dumps(skipped)
            job.log = "\n".join(log[-200:])
            if tracker:
                tracker.step(job.processed)
            db.commit()
        if job_id:
            jobs.close_job(db, job_id, "cancelled" if cancelled else "done",
                           result={"scored": job.images_labeled, "skipped": len(skipped)})
        db.commit()
    except Exception as e:
        log.exception("background job failed")
        db.rollback()
        job = db.get(AutolabelJob, autolabel_job_id)
        if job:
            if job.job_id:
                jobs.close_job(db, job.job_id, "failed", error=str(e))
            db.commit()
    finally:
        db.close()
        jobs.job_finished()


# ── model testing ────────────────────────────────────────────────────
def test_model(db, project: Project, req) -> dict:
    """Read-only: a model's raw predictions on a dataset version's test-split images."""
    version = db.get(DatasetVersion, req.version_id)
    if not version or version.project_id != project.id:
        raise AutolabelError("VERSION_NOT_FOUND", "Version not found")
    if version.status != "ready":
        raise AutolabelError("VERSION_NOT_READY", f"Version is '{version.status}' — wait until it is ready.")
    # exactly the images the version put in its test split (re-deriving the split from the project's
    # current images showed training images as "test" as soon as anything had changed)
    test_ids = set(exporter.split_image_ids(version, "test"))
    test_images = sorted((im for im in project.images if im.id in test_ids), key=lambda im: im.id)
    if not test_images:
        raise AutolabelError("EMPTY_TEST_SPLIT", "This version's test split is empty — regenerate it with a "
                                                 "non-zero test ratio, or pin some images to the test split.")
    check_model(db, req.model_name)

    limit = max(1, min(req.limit or 20, 100))
    offset = max(0, req.offset)
    by_name = {c.name: c for c in project.classes}
    results, skipped = [], []
    for im in test_images[offset:offset + limit]:
        path = storage.image_path(project.id, im.filename)
        if not path.exists():
            skipped.append(im.filename)
            continue
        try:
            preds = inference.predict(req.model_name, str(path), project.task_type,
                                      req.conf, req.iou, req.device, db)
        except inference.InferenceError:
            skipped.append(im.filename)
            continue
        for p in preds:
            cls = by_name.get(p["class_name"])
            p["class_id"] = cls.id if cls else None
            p["color"] = cls.color if cls else "#999999"
            p["source"] = "model"
        results.append({"image": im, "predictions": preds})
    return {"version_id": version.id, "model_name": req.model_name, "test_split_total": len(test_images),
            "shown": len(results), "offset": offset, "limit": limit, "skipped": skipped, "images": results}
