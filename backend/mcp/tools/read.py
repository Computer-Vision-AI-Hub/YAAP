"""Tools that only read: projects, images, annotations, models, jobs, activity — and the pictures (render_*)."""
from __future__ import annotations

from ...config import PRETRAINED_MODELS, RFDETR_VARIANTS, RTDETR_VARIANTS
from ...db import (
    Event,
    Job,
    ModelWeight,
    Project,
)
from ...services import annotations as ann_svc
from ...services import (
    inference,
    jobs,
    preview,
    quality,
)
from ...services import settings as settings_svc
from ...services import status as status_svc
from .base import (
    PAGE,
    ToolError,
    _ann,
    _class,
    _class_dict,
    _image,
    _images,
    _job,
    _ok,
    _page,
    _project,
    _visual,
    tool,
)


# ── read ─────────────────────────────────────────────────────────────
@tool(read_only=True)
def list_projects(db) -> dict:
    """Every project: id, name, task, image and class counts. Start here."""
    rows = db.query(Project).order_by(Project.id).all()
    return _ok([{"id": p.id, "name": p.name, "task_type": p.task_type, "images": len(p.images),
                 "classes": [c.name for c in p.classes]} for p in rows])


@tool(read_only=True)
def get_project(db, project_id: int) -> dict:
    """A project's classes (with their guidelines), project guidelines, policy settings and
    image counts by status. Read this before any run."""
    p = _project(db, project_id)
    counts: dict[str, int] = {}
    for im in p.images:
        counts[im.status] = counts.get(im.status, 0) + 1
    warnings = [f"Class “{c.name}” has no description — ask the user what counts before a large run."
                for c in p.classes if not (c.description or "").strip()]
    return _ok({"id": p.id, "name": p.name, "description": p.description or "", "task_type": p.task_type,
                "guidelines": p.guidelines or "", "settings": settings_svc.get(p),
                "classes": [_class_dict(c) for c in p.classes], "images": len(p.images),
                "by_status": counts, "statuses": list(status_svc.STATUSES)}, warnings=warnings)


@tool(read_only=True)
def get_dataset_health(db, project_id: int) -> dict:
    """Size, statuses, class balance, objects per image, object sizes, label sources, flags, warnings."""
    p = _project(db, project_id)
    h = quality.dataset_health(db, p)
    return _ok(h, warnings=h.pop("warnings"))


@tool(read_only=True)
def list_images(db, project_id: int, status: str = "", flag: str = "", split: str = "",
                limit: int = PAGE, cursor: int | None = None) -> dict:
    """Images as one-line summaries (id, status, annotation count, flags, priority) — never
    geometry. Filter by status / flag / split; page with cursor."""
    p = _project(db, project_id)
    if status and status not in status_svc.STATUSES:
        raise ToolError("BAD_STATUS", f"Unknown status “{status}”.", f"One of: {', '.join(status_svc.STATUSES)}.")
    limit, offset = _page(limit, cursor)
    rows = [im for im in sorted(p.images, key=lambda im: im.id)
            if (not status or im.status == status) and (not split or im.split == split)
            and (not flag or flag in quality.flags_of(im))]
    page = rows[offset:offset + limit]
    return _ok({"total": len(rows), "images": [quality.summary(im) for im in page]},
               next_cursor=offset + limit if offset + limit < len(rows) else None)


@tool(read_only=True)
def get_image(db, project_id: int, image_id: int) -> dict:
    """One image: size, status, flags, note, and its annotations with geometry and provenance."""
    p = _project(db, project_id)
    im = _image(db, p, image_id)
    names = {c.id: c.name for c in p.classes}
    return _ok({**quality.summary(im), "reviewed_by": im.reviewed_by or "",
                "annotation_list": [_ann(a, names) for a in sorted(im.annotations, key=lambda a: a.id)]})


@tool(read_only=True)
def get_annotations(db, project_id: int, image_ids: list[int]) -> dict:
    """Geometry and provenance of the annotations on up to 50 images."""
    p = _project(db, project_id)
    if len(image_ids) > 50:
        raise ToolError("TOO_MANY", "At most 50 images per call.", "Page through them.")
    names = {c.id: c.name for c in p.classes}
    return _ok({str(im.id): [_ann(a, names) for a in sorted(im.annotations, key=lambda a: a.id)]
                for im in _images(db, p, image_ids)})


@tool(read_only=True)
def get_annotation_history(db, project_id: int, image_id: int, uid: str = "", limit: int = 100) -> dict:
    """Recorded changes to an image's annotations (or to one, by uid), newest first."""
    p = _project(db, project_id)
    im = _image(db, p, image_id)
    return _ok([ann_svc.serialize_revision(r) for r in ann_svc.history(db, im.id, uid or None, _page(limit, 0)[0])])


_COCO = "the 80 COCO classes (person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, …)"


def _capabilities(name: str, task: str, weight: ModelWeight | None = None) -> dict:
    if name in RFDETR_VARIANTS:
        family, lic, classes = "rfdetr", "Apache-2.0 (check the model size)", _COCO
    elif name in RTDETR_VARIANTS or (weight and (weight.arch or "").startswith("rtdetr:")):
        family, lic, classes = "ultralytics-rtdetr", "AGPL-3.0", _COCO
    else:
        family, lic, classes = "ultralytics-yolo", "AGPL-3.0", _COCO
    if weight is not None:
        classes = ("the classes of the dataset version it was trained on in this project" if weight.source == "trained"
                   else "unknown until loaded (uploaded weights)")
    return {"name": name, "family": family, "license": lic, "tasks": [task], "classes": classes,
            "prompts": {"text": False, "point": False, "box": False, "exemplar": False},
            "outputs": {"bbox": task == "detect", "polygon": task == "segment", "classification": task == "classify"},
            "source": weight.source if weight is not None else "pretrained"}


@tool(read_only=True)
def list_models(db, project_id: int) -> dict:
    """Models that can label this project: pretrained aliases and the project's own weights
    (model_name to pass on is “weight:<id>”), each with its capabilities."""
    p = _project(db, project_id)
    task = p.task_type
    out = [_capabilities(n, task) for n in PRETRAINED_MODELS.get(task, [])]
    if task == "detect":
        out += [_capabilities(n, task) for n in RTDETR_VARIANTS]
        try:
            import rfdetr  # noqa: F401
            out += [_capabilities(n, task) for n in RFDETR_VARIANTS]
        except ImportError:
            pass
    weights = db.query(ModelWeight).filter((ModelWeight.project_id == None) | (ModelWeight.project_id == p.id)) \
        .order_by(ModelWeight.id.desc()).all()       # noqa: E711
    for w in weights:
        if w.task == task or not w.task:
            out.append({**_capabilities(f"weight:{w.id}", task, w), "label": w.name})
    return _ok({"task_type": task, "models": out, "device": inference.torch_info()},
               warnings=[] if any(m["source"] == "trained" for m in out) else
               ["No project-trained weights yet — pretrained models only know COCO classes; map them with class_map."])


@tool(read_only=True)
def get_job(db, project_id: int, job_id: int) -> dict:
    """A job's status, scope (total), progress (processed) and result. Poll this; don't block."""
    p = _project(db, project_id)
    return _ok(jobs.serialize_job(jobs.sync(db, _job(db, p, job_id))))


@tool(read_only=True)
def list_jobs(db, project_id: int, status: str = "", limit: int = 20, cursor: int | None = None) -> dict:
    """The project's jobs, newest first."""
    p = _project(db, project_id)
    limit, offset = _page(limit, cursor)
    rows = [jobs.sync(db, j) for j in db.query(Job).filter(Job.project_id == p.id, Job.parent_id.is_(None))
            .order_by(Job.id.desc()).all()]   # a Bootstrap round, not its two internal steps
    rows = [j for j in rows if not status or j.status == status]
    return _ok([jobs.serialize_job(j) for j in rows[offset:offset + limit]],
               next_cursor=offset + limit if offset + limit < len(rows) else None)


@tool(read_only=True)
def get_review_queue(db, project_id: int, flag: str = "", limit: int = 50, cursor: int | None = None) -> dict:
    """Images waiting for a verdict, most doubtful first (run_validation fills flags and priority)."""
    p = _project(db, project_id)
    limit, offset = _page(limit, cursor)
    q = quality.review_queue(db, p, flag=flag, limit=limit, offset=offset)
    return _ok({"total": q["total"], "images": q["images"],
                "visual_review_budget_images": settings_svc.get(p)["visual_review_budget_images"]},
               next_cursor=q["next_offset"])


@tool(read_only=True)
def get_activity(db, project_id: int, job_id: int = 0, limit: int = 50) -> dict:
    """The activity feed (jobs started/finished, validations, review verdicts, rollbacks), newest first."""
    p = _project(db, project_id)
    q = db.query(Event).filter(Event.project_id == p.id)
    if job_id:
        q = q.filter(Event.job_id == job_id)
    return _ok([jobs.serialize_event(e) for e in q.order_by(Event.id.desc()).limit(_page(limit, 0)[0]).all()])


# ── visual (answer with a picture; server.py turns "_image" into image content) ──
@tool(read_only=True)
def render_image(db, project_id: int, image_id: int, region: dict | None = None, max_side: int = 1024,
                 overlays: bool = True) -> dict:
    """One image with its annotations drawn in and numbered; `legend` maps numbers to uids.
    region {x,y,w,h} (image pixels) zooms in. With a hosted agent this picture leaves the machine."""
    p = _project(db, project_id)
    _visual(p, "full")
    im = _image(db, p, image_id)
    jpeg, legend = preview.render_image(p.id, im, {c.id: c for c in p.classes}, region=region,
                                        max_side=max_side, overlays=overlays)
    return {**_ok({"image_id": im.id, "width": im.width, "height": im.height, "legend": legend}), "_image": jpeg}


@tool(read_only=True)
def render_contact_sheet(db, project_id: int, image_ids: list[int], tile: int = 256) -> dict:
    """Up to 36 images with their annotations in one picture; each tile shows its image id."""
    p = _project(db, project_id)
    _visual(p, "full")
    jpeg, index = preview.contact_sheet(p.id, _images(db, p, image_ids[:preview.MAX_SHEET_IMAGES]),
                                        {c.id: c for c in p.classes}, tile=tile)
    return {**_ok({"tiles": index}, warnings=[f"Only the first {preview.MAX_SHEET_IMAGES} images are shown."]
                  if len(image_ids) > preview.MAX_SHEET_IMAGES else None), "_image": jpeg}


@tool(read_only=True)
def render_class_crops(db, project_id: int, class_id: int, image_ids: list[int] | None = None,
                       status: str = "", source: str = "", max_conf: float = 1.0, limit: int = 48,
                       cursor: int | None = None) -> dict:
    """A grid of numbered crops of one class (up to 64) — check dozens of objects in one
    look and answer by tile number; `tiles` maps each number to image_id and uid. Filter by
    image status, source (model|agent|manual) and max_conf (least confident objects first)."""
    p = _project(db, project_id)
    _visual(p, "crops")
    c = _class(p, class_id)
    images = _images(db, p, image_ids) if image_ids else sorted(p.images, key=lambda im: im.id)
    items = [(im, a) for im in images if not status or im.status == status
             for a in im.annotations
             if a.class_id == c.id and a.kind != "classification" and (not source or a.source == source)
             and a.confidence <= max_conf]
    items.sort(key=lambda t: (t[1].confidence, t[0].id, t[1].id))
    limit, offset = max(1, min(int(limit or 48), preview.MAX_CROPS)), max(0, int(cursor or 0))
    jpeg, index = preview.class_crops(p.id, items[offset:offset + limit], {c.id: c})
    return {**_ok({"class": c.name, "total_objects": len(items), "tiles": index},
                  next_cursor=offset + limit if offset + limit < len(items) else None), "_image": jpeg}
