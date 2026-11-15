import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import case, func
from sqlalchemy.orm import Session, selectinload

from ..db import DatasetVersion, ImageAsset, LabelClass, Project, get_db, next_class_index
from ..schemas import ClassCreate, ClassUpdate, ProjectCreate, ProjectUpdate
from ..services import annotations as ann_svc
from ..services import cleanup, storage
from ..services import rules as rules_svc
from ..services import settings as settings_svc

router = APIRouter(prefix="/api/projects", tags=["projects"])

PALETTE = ["#FFC53D", "#4CC38A", "#52A9FF", "#E5484D", "#BF7AF0",
           "#F76808", "#1FD8A4", "#FF8DCC", "#96C7F2", "#F0C000"]


def project_or_404(db: Session, pid: int) -> Project:
    p = db.get(Project, pid)
    if not p:
        raise HTTPException(404, "Project not found")
    return p


# "labeled" = a person has done or checked it; model output nobody has looked at yet,
# and rejected images waiting for a fix, don't count (see FUNCTIONS.md §6.3)
LABELED_STATUSES = ("labeled", "approved")
PREDICTED_STATUSES = ("auto", "ready")


def _project_counts(db: Session, pids: list[int]) -> dict[int, dict]:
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
    counts = _project_counts(db, [p.id for p in projects])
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


@router.get("")
def list_projects(db: Session = Depends(get_db)):
    projects = (db.query(Project).options(selectinload(Project.classes))
                .order_by(Project.created_at.desc()).all())
    return serialize_projects(db, projects)


@router.post("")
def create_project(body: ProjectCreate, db: Session = Depends(get_db)):
    p = Project(name=body.name.strip() or "Untitled", description=body.description,
                task_type=body.task_type)
    db.add(p); db.commit()
    storage.project_dir(p.id)
    return serialize_projects(db, [p])[0]


@router.get("/{pid}")
def get_project(pid: int, db: Session = Depends(get_db)):
    return serialize_projects(db, [project_or_404(db, pid)])[0]


@router.patch("/{pid}")
def update_project(pid: int, body: ProjectUpdate, db: Session = Depends(get_db)):
    """Name, description, labeling guidelines and policy settings (services.settings.DEFAULTS)."""
    p = project_or_404(db, pid)
    if body.name is not None:
        p.name = body.name.strip() or p.name
    if body.description is not None:
        p.description = body.description
    if body.guidelines is not None:
        p.guidelines = body.guidelines
    if body.settings is not None:
        try:
            settings_svc.update(p, body.settings)
        except settings_svc.SettingsError as e:
            db.rollback()
            raise HTTPException(422, str(e))
    db.commit()
    return serialize_projects(db, [p])[0]


@router.delete("/{pid}")
def delete_project(pid: int, db: Session = Depends(get_db)):
    cleanup.delete_project(db, project_or_404(db, pid))
    return {"ok": True}


# ── classes ──────────────────────────────────────────────────────────
@router.post("/{pid}/classes")
def add_class(pid: int, body: ClassCreate, db: Session = Depends(get_db)):
    p = project_or_404(db, pid)
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "Class name is empty")
    if any(c.name == name for c in p.classes):
        raise HTTPException(409, f"Class '{name}' already exists")
    color = body.color or PALETTE[len(p.classes) % len(PALETTE)]
    c = LabelClass(project_id=pid, name=name, color=color, order_idx=next_class_index(db, pid))
    db.add(c); db.commit()
    return serialize_class(c)


@router.patch("/{pid}/classes/{cid}")
def update_class(pid: int, cid: int, body: ClassUpdate, db: Session = Depends(get_db)):
    c = db.get(LabelClass, cid)
    if not c or c.project_id != pid:
        raise HTTPException(404, "Class not found")
    if body.name is not None:
        name = body.name.strip() or c.name
        if name != c.name and db.query(LabelClass).filter(LabelClass.project_id == pid, LabelClass.id != cid,
                                                          LabelClass.name == name).first():
            raise HTTPException(409, f"Class '{name}' already exists")
        c.name = name
    if body.color is not None:
        c.color = body.color
    if body.description is not None:
        c.description = body.description
    if body.prompts is not None:
        c.prompts = json.dumps([t.strip() for t in body.prompts if t.strip()])
    if body.min_size_px is not None:
        c.min_size_px = body.min_size_px
    if body.exemplars is not None:
        c.exemplars = json.dumps([e.model_dump() for e in body.exemplars])
    if body.rules is not None:
        try:
            c.rules = json.dumps(rules_svc.normalize(c.project, body.rules, rules_svc.get(c)))
        except rules_svc.RulesError as e:
            raise HTTPException(400, str(e))
    db.commit()
    return serialize_class(c)


@router.delete("/{pid}/classes/{cid}")
def delete_class(pid: int, cid: int, db: Session = Depends(get_db)):
    c = db.get(LabelClass, cid)
    if not c or c.project_id != pid:
        raise HTTPException(404, "Class not found")
    ann_svc.remove_class(db, cid)
    db.flush()                       # the annotations go before the class they point at
    db.delete(c); db.commit()
    return {"ok": True}
