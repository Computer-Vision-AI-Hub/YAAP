"""Shared plumbing for background jobs: the unified job list (scope, progress, cancel,
rollback) and its activity feed, writing model output safely next to a user who keeps
editing, and the idle-shutdown handshake with watch-idle.sh."""
from __future__ import annotations

import json
import time

from sqlalchemy import update

from ..config import DATA_DIR
from ..db import AutolabelJob, BootstrapRun, Event, ImageAsset, Job, SessionLocal, TrainJob, now
from . import annotations, status
from .team import locks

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
    (until commit) are one atomic step against the editor and Review. Images assigned to a team
    member are refused too, so jobs skip them."""
    return db.execute(update(ImageAsset).where(ImageAsset.id == iid, ImageAsset.status == seen,
                                               locks.not_locked_clause(ImageAsset.id))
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
    from .team import hosting, members
    if members.enabled() and hosting.is_on(db):       # members may be annotating in their own browsers
        return "team hosting is on"
    from . import trainer
    for job in db.query(TrainJob).filter(TrainJob.status.in_(["queued", "running"])).all():
        if trainer.refresh_status(db, job).status in ("queued", "running"):   # a dead worker isn't busy
            return "training job active"
    from . import bootstrap
    for run in db.query(BootstrapRun).filter(BootstrapRun.status.in_(ACTIVE)).all():
        if bootstrap.refresh(db, run).status in ACTIVE:     # its labeling outlives the TrainJob
            return "bootstrap running"
    if db.query(AutolabelJob).filter(AutolabelJob.status.in_(ACTIVE)).first():
        return "auto-label job running"
    if db.query(Job).filter(Job.status.in_(ACTIVE), Job.kind == "job").first():   # e.g. prompt scoring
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
        # training and Bootstrap (and a round's own steps) run in the worker process, which survives this
        for j in db.query(Job).filter(Job.status.in_(ACTIVE), Job.kind.in_(("job", "autolabel")),
                                      Job.parent_id.is_(None)).all():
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


# ── the job list ─────────────────────────────────────────────────────
# Every run is one row in jobs (db.Job); TrainJob, AutolabelJob and BootstrapRun are kinds of it.
ACTIVE = ("queued", "running")
FINISHED_OK = ("done", "partial")
STATES_EVERY = 25         # image_states is rewritten this often (and at the end), not per image


# (trainer and bootstrap are imported inside the functions that need them: both import this module.)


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


LABELING_TYPES = ("autolabel", "find_all", "find_proposals", "boxes_to_outlines", "bootstrap")   # the runs that write annotations
_LABEL = {"autolabel": "An Auto-label run", "find_all": "A Find-all run", "find_proposals": "A Find-all run",
          "boxes_to_outlines": "A boxes → outlines run",
          "bootstrap": "A Bootstrap round"}


def busy_with(db, project_id: int) -> str | None:
    """Why no new run that writes annotations may start on this project now — or None. Two of them at once
    take the same images from each other (the second finds nothing left to label) and share one GPU."""
    for j in (db.query(Job).filter(Job.project_id == project_id, Job.type.in_(LABELING_TYPES),
                                   Job.status.in_(ACTIVE)).order_by(Job.id).all()):
        if j.type == "bootstrap":                   # a round's own status is settled from its training job
            from . import bootstrap
            if bootstrap.refresh(db, j).status not in ACTIVE:
                continue
        return f"{_LABEL[j.type]} (job {j.id}) is still running on this project — wait for it, or cancel it first."
    return None


def find_by_key(db, project_id: int, request_key: str) -> Job | None:
    if not request_key:
        return None
    return (db.query(Job).filter_by(project_id=project_id, request_key=request_key)
            .order_by(Job.id.desc()).first())


def open_job(db, project_id: int, type: str, *, total: int, params: dict | None = None, actor: str = "human",
             agent: str = "", request_key: str = "", cls=Job, **fields) -> Job:
    """Register a run: a row of `cls` (Job, or AutolabelJob / TrainJob / BootstrapRun with their `fields`).
    `total` is its scope, fixed here before anything is processed."""
    j = cls(project_id=project_id, type=type, status=fields.pop("status", "running"), total=total,
            params=json.dumps(params or {}), actor=actor, agent=agent, request_key=request_key or "",
            started_at=now(), **fields)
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
    db.flush()                  # the run's own row: keep what the caller set on it (log, counters)
    j = db.get(Job, job_id)
    if j is None:
        return
    db.refresh(j)               # …and see a cancel or a status the worker wrote meanwhile
    if j.status not in ACTIVE:
        return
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
    """A run in the training worker (training, Bootstrap) can die without saying so: check it is still alive."""
    if j.status not in ACTIVE:
        return j
    if isinstance(j, BootstrapRun):
        from . import bootstrap
        bootstrap.refresh(db, j)
    elif isinstance(j, TrainJob):
        from . import trainer
        trainer.refresh_status(db, j)
    db.commit()
    return j


def cancel(db, j: Job) -> Job:
    """Ask a running job to stop. In-process loops stop before their next image; a
    Bootstrap round or training worker is stopped now. What was written stays (roll back to undo)."""
    j = sync(db, j)
    if j.status not in ACTIVE:
        raise JobError("JOB_NOT_RUNNING", f"Job {j.id} is already {j.status}.")
    j.cancel_requested = True
    if isinstance(j, BootstrapRun):
        from . import bootstrap
        bootstrap.stop(db, j)
    elif isinstance(j, TrainJob):
        from . import trainer
        trainer.stop(db, j)
    db.commit()
    return sync(db, j)


def rollback(db, j: Job, *, actor: str = "human") -> dict:
    """Undo a finished job's annotations (services.annotations.rollback_job) and put the
    images it touched back to the status they had before — except images where somebody's
    later edits were kept."""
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
    for iid in list(dict.fromkeys(list(out["image_ids"]) + [int(k) for k in before])):   # + only re-routed by a check
        im = db.get(ImageAsset, iid)
        # reviewed since: its status stands — unless only an agent's rule check moved it
        if im is None or iid in kept or (im.status != "auto" and not (
                im.status in ("ready", "fix") and im.reviewed_by == "agent")):
            continue
        db.expire(im, ["annotations"])
        restored = status.restore(im, before.get(str(iid), status.LABELED if im.annotations else status.NEW))
        if restored not in ("fix", "ready"):                 # routed by an earlier check: its reason stays with it
            from . import checks, quality  # (here: checks imports this module)
            if (im.review_note or "").startswith(checks.NOTE_PREFIX):
                im.review_note = ""                          # the rule check's verdict was about outlines that are gone
            quality.set_flags(im, [f for f in quality.flags_of(im) if f not in checks.CHECK_FLAGS])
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
            "processed": j.processed, "params": _public_params(j),
            "result": json.loads(j.result or "{}"), "error": j.error or "", "actor": j.actor,
            "agent": j.agent or "", "cancel_requested": bool(j.cancel_requested),
            "kind": j.kind or "job", "parent_id": j.parent_id,
            "can_rollback": j.status in ("done", "partial", "failed", "cancelled", "interrupted")
                            and j.type in WRITES_ANNOTATIONS,
            "created_at": iso(j.created_at), "started_at": iso(j.started_at), "finished_at": iso(j.finished_at)}


def _public_params(j: Job) -> dict:
    """What a run was asked to do — without a training run's SSH connection details."""
    try:
        p = json.loads(j.params or "{}")
    except ValueError:
        return {}
    return {k: v for k, v in p.items() if k != "ssh"} if isinstance(p, dict) else {}


WRITES_ANNOTATIONS = ("autolabel", "find_all", "boxes_to_outlines", "bootstrap", "segment", "pipeline")


def serialize_event(e: Event) -> dict:
    return {"id": e.id, "project_id": e.project_id, "job_id": e.job_id, "actor": e.actor, "kind": e.kind,
            "message": e.message, "data": json.loads(e.data or "{}"),
            "created_at": e.created_at.isoformat() if e.created_at else None}


# ── agents ───────────────────────────────────────────────────────────
AGENT_IDLE_SECONDS = 600.0            # an agent that called a tool this recently counts as present
_agent_seen = 0.0
_agent_name = ""


def agent_seen(name: str = ""):
    """An MCP tool was called: a headless agent has no browser tab keeping YAAP alive."""
    global _agent_seen, _agent_name
    _agent_seen = time.monotonic()
    if name:
        _agent_name = name[:64]


def agent_last_seen() -> tuple[float, str] | None:
    """(seconds since an agent last called a tool, its name) — None if none has since YAAP started."""
    return (time.monotonic() - _agent_seen, _agent_name) if _agent_seen else None


def agent_recently_active() -> bool:
    return bool(_agent_seen) and time.monotonic() - _agent_seen < AGENT_IDLE_SECONDS


def spawn(fn, *args):
    """Run a job loop in the background when there is no HTTP response to hang it on (MCP tools)."""
    import threading
    threading.Thread(target=fn, args=args, daemon=True, name=f"yaap-{getattr(fn, '__name__', 'job')}").start()
