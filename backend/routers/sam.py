from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ..db import get_db
from ..schemas import BoxesToOutlinesRequest, FindAllRequest, FindTarget, SamPrompt  # noqa: F401  (request models: schemas.py)
from ..serializers import serialize_autolabel_job
from ..services import boxes2masks, findall, jobs, sam, storage  # noqa: F401  (jobs: tests patch sam_router.jobs)
from ..web import image_or_404, project_or_404

router = APIRouter(prefix="/api", tags=["sam"])


class SamRequest(BaseModel):
    model_name: str = "sam3.pt"
    prompt: SamPrompt
    device: str = "auto"
    simplify: float = 0.01     # polygon simplification (fraction of perimeter)
    max_results: int = 20
    conf: float = 0.25         # exemplar only: minimum match score


@router.get("/sam/models")
def sam_models():
    return sam.list_models()


class WarmupRequest(BaseModel):
    model_name: str = "sam3.pt"
    device: str = "auto"


@router.post("/sam/warmup")
def sam_warmup(req: WarmupRequest):
    """Load SAM 3 ahead of the first prompt so the first click/E isn't slow."""
    try:
        return sam.warmup(req.model_name, req.device)
    except sam.SamError as e:
        raise HTTPException(422, str(e))


@router.post("/projects/{pid}/images/{iid}/sam")
def sam_predict(pid: int, iid: int, req: SamRequest, db: Session = Depends(get_db)):
    im = image_or_404(db, pid, iid)
    path = storage.image_path(pid, im.filename)
    if not path.exists():
        raise HTTPException(404, "Image file missing on disk")
    try:
        if req.prompt.type == "exemplar":
            results = sam.predict_all(str(path), req.model_name, req.prompt.box or None,
                                      conf=req.conf, device=req.device, simplify=req.simplify)
            return {"results": sorted(results, key=lambda r: -r["score"])[:max(req.max_results, 200)]}
        results = sam.predict(str(path), req.model_name, req.prompt.model_dump(),
                              req.device, req.simplify)
    except sam.SamError as e:
        raise HTTPException(422, str(e))
    return {"results": results[: req.max_results]}


@router.post("/projects/{pid}/sam/boxes-to-outlines")
def sam_boxes_to_outlines(pid: int, req: BoxesToOutlinesRequest, background: BackgroundTasks,
                          db: Session = Depends(get_db)):
    """Segmentation projects: every box becomes the outline SAM draws for it; boxes SAM cannot match stay boxes."""
    p = project_or_404(db, pid)
    try:
        job, image_ids = boxes2masks.start(db, p, req)
    except boxes2masks.BoxesToOutlinesError as e:
        raise HTTPException(409 if e.code == "JOB_RUNNING" else 400, str(e))
    background.add_task(boxes2masks.run, pid, job.id, image_ids, req)
    return serialize_autolabel_job(job)


@router.post("/projects/{pid}/sam/find-all")
def sam_find_all(pid: int, req: FindAllRequest, background: BackgroundTasks,
                 db: Session = Depends(get_db)):
    p = project_or_404(db, pid)
    try:
        job, image_ids = findall.start(db, p, req)
    except findall.FindAllError as e:
        raise HTTPException(409 if e.code == "JOB_RUNNING" else 400, str(e))
    background.add_task(findall.run, pid, job.id, image_ids, req)
    return serialize_autolabel_job(job)
