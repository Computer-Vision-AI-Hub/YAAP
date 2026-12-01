import json
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..config import MODELS_DIR, PRETRAINED_MODELS, RFDETR_VARIANTS, RTDETR_VARIANTS
from ..db import AutolabelJob, ImageAsset, ImageScore, ModelWeight, get_db
from ..schemas import InferenceRequest, ScoreRequest, TestModelRequest
from ..serializers import serialize_ann, serialize_autolabel_job, serialize_image
from ..services import agents, autolabel, inference, jobs  # noqa: F401  (inference: tests patch it through here)
from ..web import project_or_404

router = APIRouter(prefix="/api", tags=["models"])


@router.get("/models")
def list_models(pid: int = 0, task: str = "detect", db: Session = Depends(get_db)):
    weights = db.query(ModelWeight).filter(
        (ModelWeight.project_id == None) | (ModelWeight.project_id == pid)  # noqa: E711
    ).order_by(ModelWeight.created_at.desc()).all()
    rfdetr_ok = True
    try:
        import rfdetr  # noqa: F401
    except ImportError:
        rfdetr_ok = False
    return {
        "pretrained": PRETRAINED_MODELS.get(task, []),
        "rfdetr": RFDETR_VARIANTS if (task == "detect") else [],
        "rfdetr_available": rfdetr_ok,
        "rtdetr": RTDETR_VARIANTS if (task == "detect") else [],  # ships in ultralytics, always available
        # pretrained names already on this computer — the others are downloaded on first use (once)
        "downloaded": [m for m in PRETRAINED_MODELS.get(task, []) + (RTDETR_VARIANTS if task == "detect" else [])
                       if inference.alias_present(m)],
        "weights": [{"id": w.id, "name": w.name, "arch": w.arch, "task": w.task,
                     "source": w.source} for w in weights if w.task == task or not w.task],
    }


@router.post("/models/upload")
# a plain def: FastAPI runs it in a worker thread — as async def, its long synchronous work froze the whole
# server (every other request waited until it finished: 12.6 s for a 500-image import)
def upload_weight(file: UploadFile, name: str = "", task: str = "detect",
                        pid: int = 0, db: Session = Depends(get_db)):
    if not (file.filename or "").endswith(".pt"):
        raise HTTPException(400, "Expected a .pt weights file")
    dest = MODELS_DIR / Path(file.filename).name
    i, stem = 1, dest.stem
    while dest.exists():
        dest = MODELS_DIR / f"{stem}_{i}.pt"; i += 1
    dest.write_bytes(file.file.read())
    w = ModelWeight(project_id=pid or None, name=name or dest.stem, arch=dest.stem,
                    task=task, path=str(dest), source="uploaded")
    db.add(w); db.commit()
    return {"id": w.id, "name": w.name}




def _http(e: autolabel.AutolabelError) -> HTTPException:
    return HTTPException(404 if e.code == "VERSION_NOT_FOUND" else 409 if e.code == "JOB_RUNNING" else 400, str(e))


@router.post("/projects/{pid}/autolabel")
def start_autolabel(pid: int, req: InferenceRequest, background: BackgroundTasks,
                    db: Session = Depends(get_db)):
    """Kick off a background auto-label run — services.autolabel.run() is the per-image loop.
    Returns immediately so the UI can poll progress."""
    project = project_or_404(db, pid)
    try:
        job, image_ids = autolabel.start(db, project, req)
    except autolabel.AutolabelError as e:
        raise _http(e)
    background.add_task(autolabel.run, pid, job.id, req, image_ids)
    return serialize_autolabel_job(job)


@router.post("/projects/{pid}/active-learning/score")
def score_uncertainty(pid: int, req: ScoreRequest, background: BackgroundTasks,
                      db: Session = Depends(get_db)):
    """Active learning: run a model over (unannotated) images and store how
    uncertain it is about each — the Annotate view can then show the most
    informative images first. Writes no annotations."""
    p = project_or_404(db, pid)
    try:
        job, image_ids = autolabel.start_scoring(db, p, req)
    except autolabel.AutolabelError as e:
        raise _http(e)
    background.add_task(autolabel.run_scoring, pid, job.id, image_ids, req)
    return serialize_autolabel_job(job)


@router.get("/projects/{pid}/active-learning")
def active_learning_state(pid: int, db: Session = Depends(get_db)):
    project_or_404(db, pid)
    rows = (db.query(ImageScore).join(ImageAsset, ImageAsset.id == ImageScore.image_id)
            .filter(ImageAsset.project_id == pid).order_by(ImageScore.created_at.desc()).all())
    return {"scored": len(rows), "model_name": rows[0].model_name if rows else "",
            "scored_at": rows[0].created_at.isoformat() if rows else None}


@router.get("/projects/{pid}/autolabel/{jid}")
def get_autolabel_job(pid: int, jid: int, db: Session = Depends(get_db)):
    job = db.get(AutolabelJob, jid)
    if not job or job.project_id != pid:
        raise HTTPException(404, "Job not found")
    return serialize_autolabel_job(job)


@router.get("/projects/{pid}/autolabel/{jid}/preview")
def autolabel_preview(pid: int, jid: int, db: Session = Depends(get_db)):
    """The images this specific job labeled, with their (now-editable)
    annotations, so the UI can render a preview grid to approve from."""
    job = db.get(AutolabelJob, jid)
    if not job or job.project_id != pid:
        raise HTTPException(404, "Job not found")
    ids = json.loads(job.labeled_image_ids or "[]")
    images = db.query(ImageAsset).filter(ImageAsset.id.in_(ids)).all()
    images.sort(key=lambda im: ids.index(im.id))
    return {"job": serialize_autolabel_job(job),
            "images": [{**serialize_image(im), "annotations": [serialize_ann(a) for a in im.annotations]}
                       for im in images]}


@router.post("/projects/{pid}/test-model")
def test_model(pid: int, req: TestModelRequest, db: Session = Depends(get_db)):
    """Read-only: run a model over a dataset version's test-split images and
    return its raw predictions for visualization — nothing is saved."""
    project = project_or_404(db, pid)
    try:
        out = autolabel.test_model(db, project, req)
    except autolabel.AutolabelError as e:
        raise _http(e)
    out["images"] = [{**serialize_image(r["image"]), "predictions": r["predictions"]} for r in out["images"]]
    return out


@router.get("/system/agents")
def agents_status():
    """Whether agents (MCP) may connect, the address to give them, and when one last did something."""
    return agents.status()


class AgentsSwitch(BaseModel):
    enabled: bool


@router.put("/system/agents")
def agents_switch(body: AgentsSwitch):
    """Switch agents on or off — takes effect at once, no restart. Off refuses every agent call."""
    agents.set_on(body.enabled)
    return agents.status()


@router.get("/system/device")
def device_info():
    return inference.torch_info()


# Host-side auto-shutdown 


@router.post("/system/leaving")
def leaving(tab: str = "", db: Session = Depends(get_db)):
    """Tab closed. Ignored while another tab is open; while a job runs the shutdown is deferred until
    it ends (jobs.job_finished)."""
    return jobs.request_leave(db, tab or None)


@router.post("/system/here")
def here(tab: str = ""):
    """A tab is open (sent on load and as a ~20 s heartbeat)."""
    jobs.cancel_leave(tab or None)
    return {"ok": True}
