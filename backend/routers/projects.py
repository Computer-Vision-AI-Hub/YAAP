import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session, selectinload

from ..config import PALETTE
from ..db import ImageAsset, LabelClass, Project, get_db, next_class_index
from ..schemas import ClassCreate, ClassUpdate, ProjectCreate, ProjectUpdate
from ..serializers import serialize_class, serialize_projects
from ..services import annotations as ann_svc
from ..services import cleanup, idfloor, storage
from ..services import rules as rules_svc
from ..services import settings as settings_svc
from ..services import status as status_svc
from ..web import project_or_404

router = APIRouter(prefix="/api/projects", tags=["projects"])

@router.get("")
def list_projects(db: Session = Depends(get_db)):
    projects = (db.query(Project).options(selectinload(Project.classes))
                .order_by(Project.created_at.desc()).all())
    return serialize_projects(db, projects)


@router.post("")
def create_project(body: ProjectCreate, db: Session = Depends(get_db)):
    p = Project(id=idfloor.next_id(db, Project), name=body.name.strip() or "Untitled", description=body.description,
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
        c.prompts = json.dumps(list(dict.fromkeys(t.strip() for t in body.prompts if t.strip())))   # no duplicates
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
    touched = ann_svc.remove_class(db, cid)
    db.flush()                       # the annotations go before the class they point at
    for iid in touched:              # an image left without any annotation is 'new' again, not a 'labeled' one with no labels
        im = db.get(ImageAsset, iid)
        db.expire(im, ["annotations"])
        try:
            status_svc.after_machine_edit(im)
        except status_svc.StatusError:        # a team member holds it: its status is theirs to decide
            pass
    db.delete(c); db.commit()
    return {"ok": True}
