"""Shared plumbing for background jobs: the unified job list (scope, progress, cancel,
rollback) and its activity feed, writing model output safely next to a user who keeps
editing, and the idle-shutdown handshake with watch-idle.sh."""
from __future__ import annotations

import json
import time

from sqlalchemy import update

from ..config import DATA_DIR
from ..db import AutolabelJob, BootstrapRun, Event, ImageAsset, Job, SessionLocal, TrainJob, now

LEAVE_MARKER = DATA_DIR / ".leave_at"         # watch-idle.sh stops the stack 60 s after this
LEAVE_PENDING = DATA_DIR / ".leave_pending"   # tab closed while a job ran: leave once it ends


SAME_CLASS_IOU = 0.5    # two boxes of one class overlapping this much are one object (as in NMS)


def box_of(kind: str, data: dict) -> dict | None:
    """The pixel box an annotation covers — polygons by their bounding box; None for a
    whole-image (classification) label."""
    if kind == "bbox":
        return data
    pts = data.get("points") or data.get("polygon")
    if kind == "polygon" and pts:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return {"x": min(xs), "y": min(ys), "w": max(xs) - min(xs), "h": max(ys) - min(ys)}
    return None


def shape(cls, kind: str, data: dict, **extra) -> dict:
    """An item for drop_duplicates: its class, box and — for polygons — the outline."""
    pts = (data.get("points") or data.get("polygon")) if kind == "polygon" else None
    return {"cls": cls, "box": box_of(kind, data), "poly": pts, **extra}


def poly_iou(p: list, q: list) -> float:
    """Overlap of two outlines by area: both filled into a small common raster. Two triangles
    that split one square have the same box (box IoU 1) but no shared area (polygon IoU 0)."""
    import cv2
    import numpy as np
    pts = np.asarray(list(p) + list(q), dtype=np.float32)
    lo, hi = pts.min(0), pts.max(0)
    scale = 256.0 / max(float((hi - lo).max()), 1.0)
    w, h = (np.ceil((hi - lo) * scale) + 3).astype(int)
    masks = []
    for poly in (p, q):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round((np.asarray(poly, np.float32) - lo) * scale).astype(np.int32)], 1)
        masks.append(m.astype(bool))
    union = np.count_nonzero(masks[0] | masks[1])
    return np.count_nonzero(masks[0] & masks[1]) / union if union else 0.0


def overlap(a: dict, b: dict) -> float:
    """IoU of two drop_duplicates items: by area when both are polygons, else by box."""
    o = iou(a["box"], b["box"])
    if o > 0 and a.get("poly") and b.get("poly"):
        return poly_iou(a["poly"], b["poly"])
    return o


def iou(a: dict, b: dict) -> float:
    ix = max(0.0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
    iy = max(0.0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
    union = a["w"] * a["h"] + b["w"] * b["h"] - ix * iy
    return ix * iy / union if union > 0 else 0.0


def drop_duplicates(new: list[dict], existing: list[dict], max_overlap: float = 0.7) -> tuple[list[dict], int]:
    """One annotation per object. `new` items ({"cls", "box", "conf", …}) are tried best-first
    against everything kept so far and against `existing` ({"cls", "box"}), which always wins.
    Returns (kept items, how many were dropped)."""
    ranked = sorted(new, key=lambda d: -d["conf"])
    if max_overlap >= 1:
        return ranked, 0
    taken, kept = list(existing), []
    for n in ranked:
        if n["box"] is None:
            dup = any(t["box"] is None for t in taken)
        else:
            dup = any(t["box"] is not None and (o := overlap(n, t)) > 0 and
                      (o >= max_overlap or (o >= SAME_CLASS_IOU and t["cls"] == n["cls"])) for t in taken)
        if not dup:
            kept.append(n)
            taken.append(n)
    return kept, len(ranked) - len(kept)


def claim_image(db, iid: int, seen: str) -> bool:
    """True if the image still has the status the job saw when it picked it. The no-op
    UPDATE takes SQLite's write lock, so this check and the job's writes that follow
    (until commit) are one atomic step against the editor and Review."""
    return db.execute(update(ImageAsset).where(ImageAsset.id == iid, ImageAsset.status == seen)
                      .values(status=seen).execution_options(synchronize_session=False)).rowcount == 1


# ── idle shutdown ────────────────────────────────────────────────────
# Open tabs announce themselves (POST /system/here) on load and every ~20 s; a tab that closes
# says so (/system/leaving). The stack is only stopped when no other tab has been seen recently —
# closing one of two tabs used to shut YAAP down under the user's feet.
TAB_TIMEOUT = 60.0                    # seconds without a heartbeat after which a tab counts as gone
_tabs: dict[str, float] = {}          # tab id → last heartbeat (time.monotonic)


def tab_seen(tab: str | None):
    if tab:
        _tabs[tab[:64]] = time.monotonic()


def other_tabs(tab: str | None) -> int:
    now = time.monotonic()
    for t, seen in list(_tabs.items()):
        if now - seen > TAB_TIMEOUT:
            _tabs.pop(t, None)
    return sum(1 for t in _tabs if t != tab)


def busy_reason(db) -> str | None:
    if agent_recently_active():
        return "an agent is connected"
    from . import trainer
    for job in db.query(TrainJob).filter(TrainJob.status.in_(["queued", "running"])).all():
        if trainer.refresh_status(db, job).status in ("queued", "running"):   # a dead worker isn't busy
            return "training job active"
    from . import bootstrap
    for run in db.query(BootstrapRun).filter(BootstrapRun.status.in_(bootstrap.ACTIVE)).all():
        if bootstrap.refresh(db, run).status in bootstrap.ACTIVE:     # its labeling outlives the TrainJob
            return "bootstrap running"
    if db.query(AutolabelJob).filter(AutolabelJob.status == "running").first():
        return "auto-label job running"
    if db.query(Job).filter(Job.status.in_(ACTIVE), Job.ref_table == "").first():   # e.g. prompt scoring
        return "a job is running"
    return None


def request_leave(db, tab: str | None = None) -> dict:
    """The tab was closed. Another tab still open → nothing; idle → arm the shutdown now;
    busy → arm it when the job ends."""
    if tab:
        _tabs.pop(tab[:64], None)
    if other_tabs(tab):
        return {"ok": False, "reason": "another YAAP tab is open"}
    reason = busy_reason(db)
    if reason:
        LEAVE_PENDING.write_text(str(int(time.time())))
        return {"ok": False, "reason": reason}
    LEAVE_PENDING.unlink(missing_ok=True)
    LEAVE_MARKER.write_text(str(int(time.time())))
    return {"ok": True}


def cancel_leave(tab: str | None = None):
    tab_seen(tab)
    LEAVE_PENDING.unlink(missing_ok=True)
    LEAVE_MARKER.unlink(missing_ok=True)


def job_finished(db=None):
    """Call when a background job ends: a shutdown deferred by it can go ahead now."""
    if not LEAVE_PENDING.exists():
        return
    own = db is None
    db = db or SessionLocal()
    try:
        if busy_reason(db) is None:
            LEAVE_PENDING.unlink(missing_ok=True)
            LEAVE_MARKER.write_text(str(int(time.time())))
    finally:
        if own:
            db.close()


def fail_interrupted_jobs():
    """At startup: in-process jobs (auto-label, find-all, ranking) died with the old
    server — without this they would show "running" forever. Bootstrap's labeling runs
    in its own worker and is checked by bootstrap.refresh() instead."""
    db = SessionLocal()
    try:
        owned = {r.autolabel_job_id for r in db.query(BootstrapRun).all() if r.autolabel_job_id}
        for job in db.query(AutolabelJob).filter(AutolabelJob.status == "running").all():
            if job.id not in owned:
                job.status, job.error = "failed", "Interrupted — the server stopped while this job ran."
        for j in db.query(Job).filter(Job.status.in_(ACTIVE), Job.ref_table != "bootstrap_runs",
                                      Job.ref_table != "train_jobs").all():
            j.status, j.finished_at = "interrupted", now()
            j.error = "Interrupted — the server stopped while this job ran."
            emit(db, j.project_id, "job.interrupted", f"{j.type} job {j.id} was interrupted by a restart "
                 f"after {j.processed}/{j.total} image(s)", job_id=j.id)
        db.commit()
        # a shutdown deferred until "the job ends" belonged to a job that just died with the old
        # server: drop it, or it fired at the end of some later, unrelated job
        LEAVE_PENDING.unlink(missing_ok=True)
    finally:
        db.close()


# ── the unified job list ─────────────────────────────────────────────
# Auto-label, find-all and Bootstrap keep their own tables (their logs and UI); every run
# also has a Job row — the one place that knows scope, progress, cancel and rollback.
ACTIVE = ("queued", "running")
FINISHED_OK = ("done", "partial")
STATES_EVERY = 25         # image_states is rewritten this often (and at the end), not per image


class JobError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def emit(db, project_id: int, kind: str, message: str, *, job_id: int | None = None,
         actor: str = "job", data: dict | None = None) -> Event:
    """One line in the activity feed. Short and structured — not a reasoning trace."""
    ev = Event(project_id=project_id, job_id=job_id, actor=actor, kind=kind,
               message=message[:500], data=json.dumps(data or {}))
    db.add(ev)
    return ev


def find_by_key(db, project_id: int, request_key: str) -> Job | None:
    if not request_key:
        return None
    return (db.query(Job).filter_by(project_id=project_id, request_key=request_key)
            .order_by(Job.id.desc()).first())


def open_job(db, project_id: int, type: str, *, total: int, params: dict | None = None, actor: str = "human",
             agent: str = "", request_key: str = "", ref_table: str = "", ref_id: int = 0) -> Job:
    """Register a run. `total` is its scope, fixed here before anything is processed."""
    j = Job(project_id=project_id, type=type, status="running", total=total, params=json.dumps(params or {}),
            actor=actor, agent=agent, request_key=request_key or "", ref_table=ref_table, ref_id=ref_id,
            started_at=now())
    db.add(j)
    db.flush()
    emit(db, project_id, "job.started", f"{type} job {j.id} started on {total} image(s)", job_id=j.id,
         actor=actor, data={"agent": agent} if agent else None)
    return j


def is_cancelled(db, job_id: int) -> bool:
    return bool(db.query(Job.cancel_requested).filter(Job.id == job_id).scalar())


class Tracker:
    """What a job loop holds: progress, and the status each image had before the job wrote it."""
    def __init__(self, db, job_id: int):
        self.db, self.job_id, self.states, self._dirty = db, job_id, {}, 0

    def touched(self, image_id: int, status_before: str):
        self.states.setdefault(str(image_id), status_before)
        self._dirty += 1

    def step(self, processed: int, force: bool = False):
        """Call once per image, before the loop's commit."""
        values = {"processed": processed}
        if self._dirty and (force or self._dirty >= STATES_EVERY):
            values["image_states"] = json.dumps(self.states)
            self._dirty = 0
        self.db.execute(update(Job).where(Job.id == self.job_id).values(**values)
                        .execution_options(synchronize_session=False))


def close_job(db, job_id: int, status: str, *, result: dict | None = None, error: str = "",
              states: dict | None = None):
    """End a run. A run that stopped early but wrote something is "partial", never "done"."""
    j = db.get(Job, job_id)
    if j is None or j.status not in ACTIVE:
        return
    db.refresh(j)
    if status == "done" and j.processed < j.total:
        status = "partial"
    j.status, j.finished_at, j.error = status, now(), error or ""
    if result is not None:
        j.result = json.dumps(result)
    if states is not None:
        j.image_states = json.dumps(states)
    emit(db, j.project_id, f"job.{status}", f"{j.type} job {j.id} {status}: {j.processed}/{j.total} image(s)"
         + (f" — {error}" if error else ""), job_id=j.id, data=result)


def sync(db, j: Job) -> Job:
    """A job that runs in the training worker (Bootstrap, training) reports through its own
    table; bring the Job row up to date with it."""
    if j.status not in ACTIVE or j.ref_table not in ("bootstrap_runs", "train_jobs"):
        return j
    result = None
    if j.ref_table == "bootstrap_runs":
        from . import bootstrap
        run = db.get(BootstrapRun, j.ref_id)
        if run is None:
            status, err, done = "failed", "The Bootstrap round was deleted.", j.processed
        else:
            run = bootstrap.refresh(db, run)
            aj = db.get(AutolabelJob, run.autolabel_job_id) if run.autolabel_job_id else None
            done = aj.processed if aj else 0
            if aj and aj.total:
                j.total = aj.total
            status = {"done": "done", "failed": "failed", "stopped": "cancelled"}.get(run.status, "running")
            err = run.error or ""
            if status == "done":
                try:
                    rep = json.loads(run.report or "{}")
                except ValueError:
                    rep = {}
                result = {"round": run.round, "weight_id": run.weight_id, "message": run.message, **rep}
    else:
        from . import trainer
        tj = db.get(TrainJob, j.ref_id)
        if tj is None:
            status, err, done = "failed", "The training job was deleted.", 0
        else:
            tj = trainer.refresh_status(db, tj)
            status = {"done": "done", "failed": "failed", "stopped": "cancelled"}.get(tj.status, "running")
            err, done = "", (1 if tj.status == "done" else 0)
    j.processed = done
    if status != "running":
        close_job(db, j.id, status, error=err, result=result)
    db.commit()
    return j


def cancel(db, j: Job) -> Job:
    """Ask a running job to stop. In-process loops stop before their next image; a
    Bootstrap round or training worker is stopped now. What was written stays (roll back to undo)."""
    j = sync(db, j)
    if j.status not in ACTIVE:
        raise JobError("JOB_NOT_RUNNING", f"Job {j.id} is already {j.status}.")
    j.cancel_requested = True
    if j.ref_table == "bootstrap_runs":
        from . import bootstrap
        run = db.get(BootstrapRun, j.ref_id)
        if run is not None:
            bootstrap.stop(db, run)
    elif j.ref_table == "train_jobs":
        from . import trainer
        tj = db.get(TrainJob, j.ref_id)
        if tj is not None:
            trainer.stop(db, tj)
    db.commit()
    return sync(db, j)


def rollback(db, j: Job, *, actor: str = "human") -> dict:
    """Undo a finished job's annotations (services.annotations.rollback_job) and put the
    images it touched back to the status they had before — except images where somebody's
    later edits were kept."""
    from . import annotations
    j = sync(db, j)
    if j.status in ACTIVE:
        raise JobError("JOB_RUNNING", f"Job {j.id} is still running — cancel it first.")
    if j.status == "rolled_back":
        raise JobError("ALREADY_ROLLED_BACK", f"Job {j.id} was already rolled back.")
    out = annotations.rollback_job(db, j.id, actor=actor)
    db.flush()
    before = json.loads(j.image_states or "{}")
    kept = set(out["kept_image_ids"])
    reset = 0
    for iid in out["image_ids"]:
        im = db.get(ImageAsset, iid)
        # reviewed since: its status stands — unless only an agent's rule check moved it
        if im is None or iid in kept or (im.status != "auto" and not (
                im.status in ("ready", "fix") and im.reviewed_by == "agent")):
            continue
        db.expire(im, ["annotations"])
        fallback = "labeled" if im.annotations else "new"
        prev = before.get(str(iid), fallback)
        im.status = prev if (im.annotations or prev in ("new", "fix")) else "new"
        reset += 1
    out["statuses_reset"] = reset
    j.status = "rolled_back"
    emit(db, j.project_id, "job.rolled_back",
         f"{j.type} job {j.id} rolled back: {out['removed']} annotation(s) removed, {out['restored']} restored"
         + (f", {out['kept_later_edits']} kept (edited since)" if out["kept_later_edits"] else ""),
         job_id=j.id, actor=actor, data={k: v for k, v in out.items() if not k.endswith("image_ids")})
    db.commit()
    return out


def serialize_job(j: Job) -> dict:
    iso = lambda d: d.isoformat() if d else None    # noqa: E731
    return {"id": j.id, "project_id": j.project_id, "type": j.type, "status": j.status, "total": j.total,
            "processed": j.processed, "params": json.loads(j.params or "{}"),
            "result": json.loads(j.result or "{}"), "error": j.error or "", "actor": j.actor,
            "agent": j.agent or "", "cancel_requested": bool(j.cancel_requested),
            "ref_table": j.ref_table or "", "ref_id": j.ref_id or 0,
            "can_rollback": j.status in ("done", "partial", "failed", "cancelled", "interrupted")
                            and j.type in WRITES_ANNOTATIONS,
            "created_at": iso(j.created_at), "started_at": iso(j.started_at), "finished_at": iso(j.finished_at)}


WRITES_ANNOTATIONS = ("autolabel", "find_all", "bootstrap", "segment", "pipeline")


def serialize_event(e: Event) -> dict:
    return {"id": e.id, "project_id": e.project_id, "job_id": e.job_id, "actor": e.actor, "kind": e.kind,
            "message": e.message, "data": json.loads(e.data or "{}"),
            "created_at": e.created_at.isoformat() if e.created_at else None}


# ── agents ───────────────────────────────────────────────────────────
AGENT_IDLE_SECONDS = 600.0            # an agent that called a tool this recently counts as present
_agent_seen = 0.0


def agent_seen():
    """An MCP tool was called: a headless agent has no browser tab keeping YAAP alive."""
    global _agent_seen
    _agent_seen = time.monotonic()


def agent_recently_active() -> bool:
    return bool(_agent_seen) and time.monotonic() - _agent_seen < AGENT_IDLE_SECONDS


def spawn(fn, *args):
    """Run a job loop in the background when there is no HTTP response to hang it on (MCP tools)."""
    import threading
    threading.Thread(target=fn, args=args, daemon=True, name=f"yaap-{getattr(fn, '__name__', 'job')}").start()
