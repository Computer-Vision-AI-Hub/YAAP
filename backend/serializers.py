"""How database rows look in API answers — shared by main's routers, the members' app and the agent tools.
Plain functions of rows (and a session where counts are needed); no HTTP here."""
import json

from sqlalchemy import case, func
from sqlalchemy.orm import Session

from .db import Annotation, DatasetVersion, ImageAsset, LabelClass, Project
from .services import rules as rules_svc
from .services import settings as settings_svc
from .services.autolabel import serialize_autolabel_job  # noqa: F401  (lives with the job runner; exported here too)
from .services.status import LABELED_STATUSES, PREDICTED_STATUSES


def serialize_ann(a: Annotation) -> dict:
    return {"id": a.id, "uid": a.uid, "class_id": a.class_id, "kind": a.kind, "data": a.data_obj,
            "source": a.source, "confidence": a.confidence, "origin": a.origin or "",
            "source_model": a.source_model or "", "source_agent": a.source_agent or "",
            "annotator": a.annotator or "",
            "job_id": a.job_id, "revision": a.revision or 0}


def serialize_image(im: ImageAsset) -> dict:
    model_conf = [a.confidence for a in im.annotations if a.source == "model"]
    return {"min_conf": min(model_conf) if model_conf else None,
            "uncertainty": im.score.uncertainty if im.score else None,
            "proposal_count": len(im.proposals),
            "id": im.id, "filename": im.filename, "width": im.width, "height": im.height,
            "status": im.status, "split": im.split,
            "annotation_count": len(im.annotations), **review_fields(im)}


def review_fields(im: ImageAsset) -> dict:
    try:
        flags = json.loads(im.review_flags or "[]")
    except ValueError:
        flags = []
    return {"review_priority": im.review_priority or 0.0, "review_flags": flags,
            "review_note": im.review_note or "", "reviewed_by": im.reviewed_by or ""}


def project_counts(db: Session, pids: list[int]) -> dict[int, dict]:
    """Per-project image/labeled/version counts, aggregated in SQL — a fixed
    number of queries no matter how many projects or images there are."""
    out = {pid: {"images": 0, "labeled": 0, "predicted": 0, "versions": 0} for pid in pids}
    labeled = case((ImageAsset.status.in_(LABELED_STATUSES), 1), else_=0)
    predicted = case((ImageAsset.status.in_(PREDICTED_STATUSES), 1), else_=0)
    for pid, n, n_lab, n_pred in (db.query(ImageAsset.project_id, func.count(ImageAsset.id),
                                           func.sum(labeled), func.sum(predicted))
                                  .filter(ImageAsset.project_id.in_(pids))
                                  .group_by(ImageAsset.project_id)):
        out[pid].update(images=n, labeled=int(n_lab or 0), predicted=int(n_pred or 0))
    for pid, n in (db.query(DatasetVersion.project_id, func.count(DatasetVersion.id))
                   .filter(DatasetVersion.project_id.in_(pids))
                   .group_by(DatasetVersion.project_id)):
        out[pid]["versions"] = n
    return out


def serialize_projects(db: Session, projects: list[Project]) -> list[dict]:
    counts = project_counts(db, [p.id for p in projects])
    return [{"id": p.id, "name": p.name, "description": p.description,
             "task_type": p.task_type, "created_at": p.created_at.isoformat(),
             "image_count": counts[p.id]["images"], "annotated_count": counts[p.id]["labeled"],
             "predicted_count": counts[p.id]["predicted"],
             "class_count": len(p.classes), "version_count": counts[p.id]["versions"],
             "guidelines": p.guidelines or "", "settings": settings_svc.get(p),
             "classes": [serialize_class(c) for c in p.classes]} for p in projects]


def _json_list(text: str) -> list:
    try:
        v = json.loads(text or "[]")
    except ValueError:
        return []
    return v if isinstance(v, list) else []


def serialize_class(c: LabelClass) -> dict:
    return {"id": c.id, "name": c.name, "color": c.color, "order_idx": c.order_idx,
            "description": c.description or "", "prompts": _json_list(c.prompts),
            "min_size_px": c.min_size_px or 0, "exemplars": _json_list(c.exemplars),
            "rules": rules_svc.get(c)}
