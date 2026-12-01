"""Which text prompt does SAM 3 understand best for each class? Candidate phrases are
tried on the images a person labeled, and each is scored against those labels — so the
choice rests on numbers, not on anyone's guess about what SAM 3 will make of a phrase."""
from __future__ import annotations

import json

from ..db import ImageAsset, Job, Project, SessionLocal
from ..log import log
from . import jobs, sam, status, storage

REFERENCE_STATUSES = status.PERSON   # a person made or checked these
MAX_REFERENCE = 12            # images scored per run (each is one SAM encode + one cheap query per phrase)
MAX_PHRASES_PER_CLASS = 8
IOU_MATCH = 0.5               # a found box is "right" when it overlaps a labeled one this much
GOOD_F1 = 0.5                 # below this a prompt isn't worth auto-labeling with


class PromptError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def reference_images(project: Project, image_ids: list[int] | None = None,
                     limit: int = MAX_REFERENCE) -> list[ImageAsset]:
    """Human-labeled images with something to compare against, spread over the dataset."""
    wanted = set(image_ids or [])
    rows = [im for im in sorted(project.images, key=lambda im: im.id)
            if im.status in REFERENCE_STATUSES and im.annotations and (not wanted or im.id in wanted)
            and any(jobs.box_of(a.kind, a.data_obj) for a in im.annotations)]
    if len(rows) > limit:                       # an even spread, not just the first uploads
        step = len(rows) / limit
        rows = [rows[int(i * step)] for i in range(limit)]
    return rows


def match(found: list[dict], truth: list[dict]) -> tuple[int, int, int]:
    """Greedy one-to-one matching, best score first → (true, false, missed) counts."""
    free = list(range(len(truth)))
    tp = 0
    for f in sorted(found, key=lambda r: -r["score"]):
        best, best_iou = None, IOU_MATCH
        for i in free:
            o = jobs.iou(f["bbox"], truth[i])
            if o >= best_iou:
                best, best_iou = i, o
        if best is not None:
            free.remove(best)
            tp += 1
    return tp, len(found) - tp, len(free)


def _rate(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


rate = _rate                  # the same tp/fp/fn → precision/recall/F1, for other scorers


def clean(candidates: dict[int, list[str]]) -> dict[int, list[str]]:
    out = {}
    for cid, phrases in candidates.items():
        seen = []
        for ph in phrases:
            ph = " ".join(str(ph).split())
            if ph and len(ph) <= 80 and ph.lower() not in [x.lower() for x in seen]:
                seen.append(ph)
        if seen:
            out[cid] = seen[:MAX_PHRASES_PER_CLASS]
    return out


def start(db, project: Project, candidates: dict[int, list[str]], *, image_ids: list[int] | None = None,
          conf: float = 0.3, model_name: str = "sam3.pt", device: str = "auto", actor: str = "human",
          agent: str = "", request_key: str = "") -> tuple[Job, dict]:
    """Register a scoring run. → (job, the cleaned run parameters); the caller schedules run()."""
    again = jobs.find_by_key(db, project.id, request_key)
    if again is not None:
        return again, json.loads(again.params or "{}")
    if project.task_type == "classify":
        raise PromptError("NOT_FOR_CLASSIFY", "Text prompts find boxes/outlines, not image classes.")
    if model_name not in sam.SAM_MODELS:
        raise PromptError("BAD_MODEL", f"Unknown SAM model '{model_name}'.")
    known = {c.id for c in project.classes}
    bad = [c for c in candidates if c not in known]
    if bad:
        raise PromptError("CLASS_NOT_IN_PROJECT", f"Not classes of this project: {bad}.")
    cands = clean(candidates)
    if not cands:
        raise PromptError("NO_CANDIDATES", "Give at least one phrase for at least one class.")
    refs = reference_images(project, image_ids)
    if not refs:
        raise PromptError("NO_REFERENCE_IMAGES",
                          "No images a person labeled to score against — label a few images first "
                          "(status annotated or approved).")
    params = {"candidates": {str(k): v for k, v in cands.items()}, "image_ids": [im.id for im in refs],
              "conf": conf, "model_name": model_name, "device": device}
    j = jobs.open_job(db, project.id, "score_prompts", total=len(refs), params=params, actor=actor, agent=agent,
                      request_key=request_key)
    db.commit()
    return j, params


def summarize(project: Project, tally: dict, gt_counts: dict, n_images: int) -> dict:
    classes = {c.id: c for c in project.classes}
    out, suggested, uncovered, no_examples = {}, {}, [], []
    for cid, phrases in tally.items():
        c = classes[cid]
        rows = sorted(({"phrase": ph, **_rate(*t)} for ph, t in phrases.items()), key=lambda r: (-r["f1"], r["phrase"]))
        n_gt = gt_counts.get(cid, 0)
        best = rows[0] if rows else None
        if n_gt == 0:
            status = "no_reference_examples"
            no_examples.append(c.name)
        elif best and best["f1"] >= GOOD_F1:
            status = "covered"
            suggested[c.name] = [r["phrase"] for r in rows if r["f1"] >= GOOD_F1][:3]
        else:
            status = "uncovered"
            uncovered.append(c.name)
        out[c.name] = {"class_id": cid, "reference_objects": n_gt, "status": status, "phrases": rows}
    return {"reference_images": n_images, "good_f1": GOOD_F1, "classes": out, "suggested_prompts": suggested,
            "uncovered": uncovered, "no_reference_examples": no_examples}


def run(job_id: int, pid: int):
    """The scoring loop. Runs in the background, in its own DB session."""
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        p = json.loads(job.params)
        project = db.get(Project, pid)
        cands = {int(k): v for k, v in p["candidates"].items()}
        phrases = sorted({ph for v in cands.values() for ph in v})
        tally = {cid: {ph: [0, 0, 0] for ph in v} for cid, v in cands.items()}
        gt_counts = {cid: 0 for cid in cands}
        done, failed = 0, []
        for n, iid in enumerate(p["image_ids"], 1):
            if jobs.is_cancelled(db, job_id):
                break
            im = db.get(ImageAsset, iid)
            truth = {cid: [jobs.box_of(a.kind, a.data_obj) for a in im.annotations if a.class_id == cid
                           and jobs.box_of(a.kind, a.data_obj)] for cid in cands}
            try:
                found = sam.predict_phrases(str(storage.image_path(pid, im.filename)), p["model_name"], phrases,
                                            conf=p["conf"], device=p["device"])
            except sam.SamError as e:
                failed.append(f"{im.filename}: {e}")
                found = None
            if found is not None:
                for cid, v in cands.items():
                    gt_counts[cid] += len(truth[cid])
                    for ph in v:
                        t = match(found.get(ph, []), truth[cid])
                        for k in range(3):
                            tally[cid][ph][k] += t[k]
                done += 1
            jobs.Tracker(db, job_id).step(n)
            db.commit()
        if done == 0 and failed:
            jobs.close_job(db, job_id, "failed", error=f"SAM failed on every image — {failed[0]}")
        else:
            res = summarize(project, tally, gt_counts, done)
            if failed:
                res["failed_images"] = failed[:10]
            jobs.close_job(db, job_id, "cancelled" if jobs.is_cancelled(db, job_id) else "done", result=res)
        db.commit()
    except Exception as e:
        log.exception("background job failed")
        db.rollback()
        jobs.close_job(db, job_id, "failed", error=f"{type(e).__name__}: {e}")
        db.commit()
    finally:
        db.close()
        jobs.job_finished()
