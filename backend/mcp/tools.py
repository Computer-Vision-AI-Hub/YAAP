"""The agent-facing tools. Each is a plain function over backend/services — no logic of
its own beyond checking what an agent may do — so they are testable without the MCP SDK;
server.py registers them.

Every tool takes project_id (there is no "current project"), checks that every id
belongs to it, and answers with the same envelope:

    {"ok": true,  "data": {...}, "next_cursor": null, "warnings": []}
    {"ok": false, "error": {"code": "…", "message": "…", "hint": "…"}}

No tool takes a filesystem path, deletes a project/image/class, or reorders classes.
"""
from __future__ import annotations

import functools
import json

from pydantic import ValidationError

from ..config import PRETRAINED_MODELS, RFDETR_VARIANTS, RTDETR_VARIANTS
from ..db import (Annotation, DatasetVersion, Event, ImageAsset, Job, LabelClass, ModelWeight, Project,
                  SessionLocal)
from ..schemas import (AnnotationIn, BootstrapRequest, FindAllRequest, FindTarget, InferenceRequest,
                       ScoreRequest, VersionCreate)
from ..services import annotations as ann_svc
from ..services import (autolabel, bootstrap, checks, coverage, exporter, feedback, findall, inference, jobs, preview,
                        prompts, quality)
from ..services import rules as rules_svc
from ..services import settings as settings_svc
from ..services import status as status_svc

AGENT = "mcp-agent"                # server.py passes the connected client's name instead
PAGE = 100
MAX_PAGE = 500


class ToolError(Exception):
    def __init__(self, code: str, message: str, hint: str = "", **extra):
        super().__init__(message)
        self.code, self.hint, self.extra = code, hint, extra


def _ok(data, next_cursor=None, warnings=None) -> dict:
    return {"ok": True, "data": data, "next_cursor": next_cursor, "warnings": warnings or []}


def _err(code: str, message: str, hint: str = "", **extra) -> dict:
    return {"ok": False, "error": {"code": code, "message": message, "hint": hint, **extra}}


TOOLS: dict[str, callable] = {}
READ_ONLY: set[str] = set()


def tool(read_only: bool = False):
    """Register a tool: gives it a DB session (first argument) and turns every failure
    into an error envelope the agent can act on."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            jobs.agent_seen()
            db = SessionLocal()
            try:
                return fn(db, *args, **kwargs)
            except ToolError as e:
                db.rollback()
                return _err(e.code, str(e), e.hint, **e.extra)
            except (ann_svc.AnnotationError, status_svc.StatusError, autolabel.AutolabelError,
                    jobs.JobError, preview.PreviewError, prompts.PromptError, findall.FindAllError,
                    rules_svc.RulesError, checks.CheckError) as e:
                db.rollback()
                return _err(e.code, str(e))
            except settings_svc.SettingsError as e:
                db.rollback()
                return _err("BAD_SETTING", str(e))
            except ValidationError as e:
                db.rollback()
                first = e.errors()[0]
                return _err("INVALID_INPUT", f"{'.'.join(str(x) for x in first['loc'])}: {first['msg']}")
            except Exception as e:                      # never a stack trace to the agent
                db.rollback()
                return _err("INTERNAL", f"{type(e).__name__}: {e}", "This is a YAAP bug — tell the user.")
            finally:
                db.close()
        TOOLS[fn.__name__] = wrapper
        if read_only:
            READ_ONLY.add(fn.__name__)
        return wrapper
    return deco


# ── lookups (every id is checked against the project) ────────────────
def _project(db, project_id: int) -> Project:
    p = db.get(Project, project_id)
    if p is None:
        raise ToolError("PROJECT_NOT_FOUND", f"No project {project_id}.", "Call list_projects for valid ids.")
    return p


def _image(db, p: Project, image_id: int) -> ImageAsset:
    im = db.get(ImageAsset, image_id)
    if im is None or im.project_id != p.id:
        raise ToolError("IMAGE_NOT_IN_PROJECT", f"Image {image_id} is not in project {p.id}.",
                        "Call list_images for valid ids.")
    return im


def _images(db, p: Project, image_ids: list[int]) -> list[ImageAsset]:
    ids = list(dict.fromkeys(image_ids))
    rows = db.query(ImageAsset).filter(ImageAsset.id.in_(ids), ImageAsset.project_id == p.id).all()
    missing = sorted(set(ids) - {im.id for im in rows})
    if missing:
        raise ToolError("IMAGE_NOT_IN_PROJECT", f"Not in project {p.id}: image(s) {missing[:10]}.",
                        "Call list_images for valid ids.")
    by_id = {im.id: im for im in rows}
    return [by_id[i] for i in ids]


def _class(p: Project, class_id: int) -> LabelClass:
    c = next((c for c in p.classes if c.id == class_id), None)
    if c is None:
        raise ToolError("CLASS_NOT_IN_PROJECT", f"Class {class_id} is not in project {p.id}.",
                        "Call get_project for valid class ids.")
    return c


def _job(db, p: Project, job_id: int) -> Job:
    j = db.get(Job, job_id)
    if j is None or j.project_id != p.id:
        raise ToolError("JOB_NOT_IN_PROJECT", f"Job {job_id} is not in project {p.id}.", "Call list_jobs.")
    return j


def _page(limit: int, cursor: int | None) -> tuple[int, int]:
    return max(1, min(int(limit or PAGE), MAX_PAGE)), max(0, int(cursor or 0))


def _confirm_scope(p: Project, n: int, confirm_scope: int | None, what: str):
    """Above the project's threshold a write must name its own blast radius."""
    above = settings_svc.get(p)["confirm_scope_above"]
    if n > above and confirm_scope != n:
        raise ToolError("SCOPE_CONFIRMATION_REQUIRED",
                        f"This would {what} {n} image(s). Tell the user, then repeat with confirm_scope={n}.",
                        f"Needed above {above} images.", scope=n)


def _visual(p: Project, need: str):
    access = settings_svc.get(p)["agent_visual_access"]
    if access == "off" or (access == "crops_only" and need == "full"):
        raise ToolError("VISUAL_ACCESS_" + ("OFF" if access == "off" else "CROPS_ONLY"),
                        f"This project's agent_visual_access is “{access}”: "
                        + ("no pictures leave YAAP." if access == "off" else "only class crops may be rendered."),
                        "Work from statistics, flags and geometry; a person does the visual check.")


def _ann(a: Annotation, names: dict) -> dict:
    return {"uid": a.uid, "class_id": a.class_id, "class": names.get(a.class_id, "?"), "kind": a.kind,
            "data": a.data_obj, "source": a.source, "confidence": round(a.confidence, 4),
            "source_model": a.source_model or "", "source_agent": a.source_agent or "", "job_id": a.job_id}


def _class_dict(c: LabelClass) -> dict:
    def lst(t):
        try:
            return json.loads(t or "[]")
        except ValueError:
            return []
    return {"id": c.id, "name": c.name, "index": c.order_idx, "description": c.description or "",
            "prompts": lst(c.prompts), "min_size_px": c.min_size_px or 0, "exemplars": lst(c.exemplars),
            "rules": rules_svc.get(c)}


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
    rows = [jobs.sync(db, j) for j in db.query(Job).filter(Job.project_id == p.id).order_by(Job.id.desc()).all()]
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


# ── write (all leave revisions and events) ───────────────────────────
@tool()
def start_autolabel(db, project_id: int, model_name: str, image_ids: list[int] | None = None,
                    statuses: list[str] | None = None, sample: int = 0, conf: float = 0.4, iou: float = 0.5,
                    class_map: dict | None = None, class_map_only: bool = False, class_conf: dict | None = None,
                    replace_existing: bool = False, confirm_replace_manual: bool = False,
                    max_overlap: float = 0.7, confirm_scope: int | None = None, request_key: str = "",
                    agent: str = AGENT) -> dict:
    """Start an auto-label job and return its id at once (poll get_job). Run a sample first
    (sample=50), look at the result, then the full run. class_map maps model classes to
    project class names (null drops one); class_conf sets per-class confidence floors.
    By default only images with status “unannotated” are labeled and nothing existing is
    replaced. Above the project's threshold, confirm_scope must equal the image count."""
    p = _project(db, project_id)
    cfg = settings_svc.get(p)
    if image_ids:
        _images(db, p, image_ids)
    req = InferenceRequest(
        model_name=model_name, image_ids=image_ids or [], conf=conf, iou=iou, replace_existing=replace_existing,
        create_missing_classes=False, max_overlap=max_overlap, class_map=class_map or {},
        class_map_only=class_map_only, class_conf=class_conf or {}, sample=sample,
        statuses=statuses if statuses is not None else ([] if image_ids else ["new"]),
        replace_manual=bool(replace_existing and confirm_replace_manual))
    bad = [s for s in req.statuses if s not in status_svc.STATUSES]
    if bad:
        raise ToolError("BAD_STATUS", f"Unknown status(es): {bad}.", f"One of: {', '.join(status_svc.STATUSES)}.")
    if "approved" in req.statuses and replace_existing:
        raise ToolError("APPROVED_PROTECTED", "An agent job can't replace annotations on approved images.",
                        "Leave “approved” out of statuses.")
    scope = autolabel.scope(db, p, req)
    if replace_existing:
        scope = [im for im in scope if im.status != "approved"]
        req.image_ids, req.sample = [im.id for im in scope], 0
    n = len(scope)
    if not n:
        raise ToolError("NO_IMAGES", "No images match that scope.", "Check statuses / image_ids with list_images.")
    if n > cfg["max_images_per_agent_job"]:
        raise ToolError("SCOPE_TOO_LARGE", f"{n} images — this project allows {cfg['max_images_per_agent_job']} "
                                           "per agent job.", "Split the run, or ask the user to raise the limit.", scope=n)
    if not jobs.find_by_key(db, p.id, request_key):
        _confirm_scope(p, n, confirm_scope, "label")
    aj, ids = autolabel.start(db, p, req, actor="agent", agent=agent, request_key=request_key)
    if ids:                                             # (an idempotent retry starts nothing)
        jobs.spawn(autolabel.run, p.id, aj.id, req, ids)
    return _ok({"job_id": aj.job_id, "scope": aj.total, "status": "running" if ids else "already started"})


@tool()
def score_prompts(db, project_id: int, candidates: dict[str, list[str]], image_ids: list[int] | None = None,
                  conf: float = 0.3, request_key: str = "", agent: str = AGENT) -> dict:
    """Find out which text prompt SAM 3 understands best for each class. candidates maps a class
    name to up to 8 candidate phrases — short plain noun phrases work best ("coin cell battery",
    "barrel jack connector"; not "40_pins"). Each phrase is run on up to 12 images a person labeled
    and scored against those labels (a job; poll get_job). The result has per-phrase
    precision/recall/F1, suggested_prompts for classes SAM 3 finds well, `uncovered` classes no
    phrase worked for (hand-label more of those, or leave them to Bootstrap) and
    no_reference_examples classes with no labeled example. Writes nothing: apply winners with
    set_class_guidelines(prompts=…). To propose phrases, look at one or two labeled examples per
    class with render_class_crops — a few pictures, not the dataset."""
    p = _project(db, project_id)
    by_name = {c.name: c for c in p.classes}
    resolved: dict[int, list[str]] = {}
    for key, phrases in candidates.items():
        c = by_name.get(key)
        if c is None:
            raise ToolError("CLASS_NOT_IN_PROJECT", f"No class named {key!r} in project {p.id}.",
                            f"Classes: {', '.join(by_name)}.")
        resolved[c.id] = [str(x) for x in phrases]
    if image_ids:
        _images(db, p, image_ids)
    first = jobs.find_by_key(db, p.id, request_key) is None
    j, params = prompts.start(db, p, resolved, image_ids=image_ids, conf=conf, actor="agent", agent=agent,
                              request_key=request_key)
    if first:
        jobs.spawn(prompts.run, j.id, p.id)
    n = len(params["image_ids"])
    return _ok({"job_id": j.id, "reference_images": n,
                "phrases": sum(len(v) for v in params["candidates"].values())},
               warnings=[f"Only {n} reference image(s) — treat the scores as rough."] if n < 3 else None)


@tool()
def start_find_all(db, project_id: int, class_ids: list[int] | None = None, image_ids: list[int] | None = None,
                   conf: float = 0.4, confirm_scope: int | None = None, request_key: str = "",
                   agent: str = AGENT) -> dict:
    """Label images with SAM 3 using each class's saved prompts (set them with set_class_guidelines
    after score_prompts). Only images with no annotations are touched, so nothing a person or
    model already wrote is changed. Results land as auto predictions (a job; poll
    get_job). Check a sample with render_class_crops, remove wrong objects with update_annotations,
    then set_image_review(job_id=…, status="ready", note=…). Above the project's threshold,
    confirm_scope must equal the image count."""
    p = _project(db, project_id)
    cfg = settings_svc.get(p)
    classes = [_class(p, i) for i in class_ids] if class_ids else list(p.classes)
    targets, missing = [], []
    for c in classes:
        try:
            phrases = [t for t in json.loads(c.prompts or "[]") if isinstance(t, str) and t.strip()]
        except ValueError:
            phrases = []
        if phrases:
            targets += [FindTarget(class_id=c.id, text=t.strip()[:80]) for t in phrases[:3]]
        else:
            missing.append(c.name)
    if not targets or (class_ids and missing):
        raise ToolError("CLASS_HAS_NO_PROMPTS", f"No saved prompts for: {', '.join(missing)}.",
                        "Run score_prompts, then set_class_guidelines(prompts=…) for the classes it covers.")
    if image_ids:
        _images(db, p, image_ids)
    req = FindAllRequest(mode="classes", targets=targets, image_ids=image_ids or [], only_unannotated=True, conf=conf)
    n = len(findall.scope(p, req))
    if not n:
        raise ToolError("NO_IMAGES", "Every image already has annotations.", "Nothing is left for SAM to label.")
    if n > cfg["max_images_per_agent_job"]:
        raise ToolError("SCOPE_TOO_LARGE", f"{n} images — this project allows {cfg['max_images_per_agent_job']} "
                                           "per agent job.", "Split the run, or ask the user to raise the limit.", scope=n)
    if not jobs.find_by_key(db, p.id, request_key):
        _confirm_scope(p, n, confirm_scope, "label")
    job, ids = findall.start(db, p, req, actor="agent", agent=agent, request_key=request_key)
    if ids:
        jobs.spawn(findall.run, p.id, job.id, ids, req)
    return _ok({"job_id": job.job_id, "scope": job.total, "status": "running" if ids else "already started"},
               warnings=[f"No saved prompts for {', '.join(missing)} — skipped."] if missing else None)


@tool()
def start_bootstrap(db, project_id: int, model_arch: str = "", epochs: int = 0, conf: float = 0.4,
                    mode: str = "relabel", fill_class_ids: list[int] | None = None, min_f1: float = 0.5,
                    holdout: bool = True, confirm_scope: int | None = None, request_key: str = "",
                    agent: str = AGENT) -> dict:
    """Train a small model on the labeled images, then label every image nobody has labeled (and
    replace earlier unreviewed predictions) with it — a job on the local GPU (poll get_job; takes
    minutes). It learns from images a person labeled or approved; images you marked “ready” count
    only if the project's bootstrap_uses_reviewed setting is on (a person turns it on). Needs ≥5
    labeled images. Each round registers a “Bootstrap rN” weight usable with start_autolabel.

    mode="fill_missing" is for images that already hold labels (SAM 3's, say) but lack some classes:
    it trains on the people's labeled images ONLY, scores the model on ~20 % of them it did not train
    on, and adds boxes for the classes it is good at (held-out F1 ≥ min_f1; fill_class_ids, default:
    every class with no saved text prompts) to every image that is not a person's. Nothing is replaced
    or removed, statuses stay, and the result is rule-checked: clean images → “ready”, images with a
    missing class or too many boxes → “fix” with the reason; stray boxes outside the
    class they always sit in are removed. The job result reports each class's held-out score and
    whether it was added — read it, and tell the user which classes still need their labels."""
    p = _project(db, project_id)
    cfg = settings_svc.get(p)
    again = jobs.find_by_key(db, p.id, request_key)
    if again is not None and again.ref_table == "bootstrap_runs":
        return _ok({"job_id": again.id, "run_id": again.ref_id, "status": "already started"})
    for cid in fill_class_ids or []:
        _class(p, cid)
    req = BootstrapRequest(model_arch=model_arch, epochs=epochs, conf=conf, mode=mode,
                           fill_classes=fill_class_ids or [], min_f1=min_f1, holdout=holdout)
    fill = req.mode == "fill_missing"
    n = (len(bootstrap.fill_targets(p)) if fill else
         sum(1 for im in p.images if bootstrap.is_target(im, req.refresh_unreviewed, req.relabel_rejected,
                                                         req.relabel_other_tools)))
    if n > cfg["max_images_per_agent_job"]:
        raise ToolError("SCOPE_TOO_LARGE", f"{n} images — this project allows {cfg['max_images_per_agent_job']} "
                                           "per agent job.", "Ask the user to raise the limit.", scope=n)
    _confirm_scope(p, n, confirm_scope, "label")
    try:
        run = bootstrap.start(db, p, req, actor="agent", agent=agent, request_key=request_key)
    except bootstrap.BootstrapBusy as e:
        raise ToolError("BOOTSTRAP_BUSY", str(e), "Poll get_job, or cancel_job it first.")
    except (bootstrap.BootstrapError, inference.InferenceError) as e:
        raise ToolError("BOOTSTRAP_NOT_READY", str(e))
    waiting = 0 if fill else sum(1 for im in p.images if im.status == "ready" and im.annotations)
    run_cfg = json.loads(run.config or "{}")
    return _ok({"job_id": run.job_id, "run_id": run.id, "round": run.round, "epochs": run.epochs,
                "train_images": run.train_images, "target_images": run.target_images, "mode": req.mode,
                **({"holdout_images": len(run_cfg.get("holdout_ids", [])),
                    "fill_classes": run_cfg.get("fill_classes", [])} if fill else {})},
               warnings=[f"{waiting} image(s) you marked “ready” are not used for training: the project's "
                         "bootstrap_uses_reviewed setting is off — ask the user if they want it on."]
               if waiting and not cfg["bootstrap_uses_reviewed"] else None)


@tool(read_only=True)
def get_coverage(db, project_id: int) -> dict:
    """Who labeled what, per class — you only / SAM 3 prompt / trained model — which classes still
    need the person's labels, and `stage`/`next_step`/`who`: where the few-labels workflow stands
    (label_examples → score_prompts → find_all → label_missing → fill → check → review) derived from
    the project's current state, so call it first in a new session and when the user asks "where are we"."""
    return _ok(coverage.coverage(db, _project(db, project_id)))


@tool()
def learn_class_rules(db, project_id: int, apply: bool = True) -> dict:
    """Learn each class's rules from the images a person labeled (≥5): how many boxes per image
    (count), whether every image has it (required), and whether it always sits inside another class
    (inside — a USB port inside the board). Saved with the classes (apply=true; a person can edit
    them) and used by check_images and by start_bootstrap(mode=fill_missing). Re-run after the
    person labels more."""
    p = _project(db, project_id)
    learned = rules_svc.learn(p)
    if apply:
        rules_svc.save(p, learned)
        jobs.emit(db, p.id, "rules.learned", "rules learned from the labeled images", actor="agent")
        db.commit()
    return _ok(rules_svc.describe(p) if apply else
               [{"class_id": cid, **r} for cid, r in learned.items()])


@tool()
def check_images(db, project_id: int, image_ids: list[int] | None = None, job_id: int = 0,
                 statuses: list[str] | None = None, route: bool = True, remove_stray: bool = True,
                 confirm_scope: int | None = None, agent: str = AGENT) -> dict:
    """Check machine-labeled images against the learned rules and route them: clean images →
    “ready”, images with a missing required class or too many boxes → “fix” with the
    reason in the note and a flag (missing_class / extra_boxes). Boxes a model or agent drew outside
    the class they always sit in are removed (stray_removed) — never a person's. Pick the images
    with image_ids, with job_id (everything that job touched), or statuses (default
    [“auto”]). Approved and person-labeled images are skipped. This is a structural
    check: say so, don't call the images “visually checked”. route=false only flags and cleans."""
    p = _project(db, project_id)
    if job_id:
        j = _job(db, p, job_id)
        ids = [int(i) for i in json.loads(j.image_states or "{}")]
        if not ids:
            ids = [int(i) for i in json.loads(j.result or "{}").get("labeled_image_ids", [])]
        imgs = _images(db, p, ids) if ids else []
    elif image_ids:
        imgs = _images(db, p, image_ids)
    else:
        want = statuses or ["auto"]
        imgs = [im for im in p.images if im.status in want]
    _confirm_scope(p, len(imgs), confirm_scope, "check")
    res = checks.check_images(db, p, imgs, actor="agent", agent=agent, remove_stray=remove_stray, route=route)
    return _ok(res)


@tool(read_only=True)
def get_feedback(db, project_id: int, job_id: int = 0, since_event_id: int = 0) -> dict:
    """What people corrected in machine output, per class: of the machine-made objects on images a
    person gave a verdict, how many were kept, adjusted, given another class, deleted or rejected
    with the image, and how many objects they had to add that the machine missed (keep_rate,
    weakest_classes). Plus their typed remarks. Tune from this — rewrite a class's prompts,
    describe it better, start the next Bootstrap round — instead of looking at many images.
    job_id limits the statistics to one job's output; since_event_id returns only newer remarks."""
    p = _project(db, project_id)
    if job_id:
        _job(db, p, job_id)
    return _ok({**feedback.stats(db, p, job_id or None), "remarks": feedback.remarks(db, p, since_event_id)})


@tool()
def rank_uncertainty(db, project_id: int, model_name: str, only_unchecked: bool = True,
                     agent: str = AGENT) -> dict:
    """Active learning: score how unsure a model is about each image (a job; writes no
    annotations). The editor's “Most uncertain first” and select_next_batch use the ranking."""
    p = _project(db, project_id)
    req = ScoreRequest(model_name=model_name, only_unannotated=only_unchecked)
    aj, ids = autolabel.start_scoring(db, p, req, actor="agent", agent=agent)
    jobs.spawn(autolabel.run_scoring, p.id, aj.id, ids, req)
    return _ok({"job_id": aj.job_id, "scope": aj.total})


@tool(read_only=True)
def select_next_batch(db, project_id: int, size: int = 50) -> dict:
    """The unchecked images a model was least sure about (needs rank_uncertainty first) —
    the most informative ones to label or review next."""
    p = _project(db, project_id)
    rows = [im for im in p.images if im.score is not None and im.status in autolabel.UNCHECKED_STATUSES]
    rows.sort(key=lambda im: -im.score.uncertainty)
    size = max(1, min(int(size), MAX_PAGE))
    return _ok({"ranked": len(rows), "images": [{**quality.summary(im), "uncertainty": round(im.score.uncertainty, 4)}
                                                for im in rows[:size]]},
               warnings=[] if rows else ["No ranking yet — run rank_uncertainty first."])


@tool()
def update_annotations(db, project_id: int, image_id: int, ops: list[dict], confirm_manual: bool = False,
                       agent: str = AGENT) -> dict:
    """Patch one image's annotations. ops: {"op":"add","class_id":…,"kind":"bbox|polygon","data":{…}} ·
    {"op":"set_class","uid":…,"class_id":…} · {"op":"move","uid":…,"data":{…}} · {"op":"delete","uid":…}.
    bbox data is {x,y,w,h} (top-left + size), polygon {points:[[x,y],…]}, image pixels.
    Everything is validated first, then applied together. Changing or deleting an
    annotation a person made needs confirm_manual=true — only with the user's approval
    for that specific change. Approved images can't be edited."""
    p = _project(db, project_id)
    im = _image(db, p, image_id)
    if im.status == "approved":
        raise ToolError("IMAGE_APPROVED", "This image was approved — an agent can't edit it.",
                        "Flag it with set_image_review(flags=[…], note=…) for a person instead.")
    if not ops or len(ops) > 200:
        raise ToolError("INVALID_INPUT", "Give 1–200 ops.")
    kinds = {"detect": ("bbox",), "segment": ("bbox", "polygon"), "classify": ("classification",)}[p.task_type]
    by_uid = {a.uid: a for a in im.annotations}
    plan = []
    for i, op in enumerate(ops):                       # validate everything first
        name, where = op.get("op"), f"ops[{i}]"
        if name == "add":
            c = _class(p, op.get("class_id"))
            shape = AnnotationIn(class_id=c.id, kind=op.get("kind") or kinds[0], data=op.get("data") or {})
            if shape.kind not in kinds:
                raise ToolError("WRONG_KIND", f"{where}: a {p.task_type} project stores {' / '.join(kinds)}.")
            _in_bounds(im, shape.kind, shape.data, where)
            plan.append(("add", shape))
            continue
        a = by_uid.get(op.get("uid") or "")
        if a is None:
            raise ToolError("ANNOTATION_NOT_ON_IMAGE", f"{where}: no annotation {op.get('uid')!r} on image {im.id}.",
                            "Call get_image for the current uids.")
        if a.source == "manual" and not confirm_manual:
            raise ToolError("MANUAL_PROTECTED", f"{where}: annotation {a.uid} was made by a person.",
                            "Ask the user about this specific change, then repeat with confirm_manual=true.")
        if name == "delete":
            plan.append(("delete", a))
        elif name == "set_class":
            plan.append(("change", a, _class(p, op.get("class_id")).id, None))
        elif name == "move":
            shape = AnnotationIn(class_id=a.class_id, kind=a.kind, data=op.get("data") or {})
            _in_bounds(im, a.kind, shape.data, where)
            plan.append(("change", a, None, shape.data))
        else:
            raise ToolError("INVALID_INPUT", f"{where}: unknown op {name!r}.", "One of: add, set_class, move, delete.")
    if p.task_type == "classify" and sum(1 for s in plan if s[0] == "add") + len(by_uid) \
            - sum(1 for s in plan if s[0] == "delete") > 1:
        raise ToolError("ONE_TAG", "A classification image has one class tag — delete the old one in the same call.")
    done = {"added": [], "changed": 0, "deleted": 0}
    for step in plan:
        if step[0] == "add":
            a = ann_svc.add(db, im.id, step[1].class_id, step[1].kind, step[1].data, actor="agent",
                            source_agent=agent)
            done["added"].append(a.uid)
        elif step[0] == "delete":
            ann_svc.remove(db, step[1], actor="agent")
            done["deleted"] += 1
        else:
            done["changed"] += ann_svc.change(db, step[1], actor="agent", class_id=step[2], data=step[3],
                                              source_agent=agent)
    db.flush()
    db.expire(im, ["annotations"])
    # agent work is machine output until someone reviews it
    if im.status in ("new", "fix", "auto"):
        im.status = "auto" if im.annotations else "new"
    elif not im.annotations:
        im.status = "new"
    jobs.emit(db, p.id, "annotation.edit", f"{agent} edited image {im.id}: +{len(done['added'])} "
              f"~{done['changed']} −{done['deleted']}", actor="agent", data={"image_id": im.id, "agent": agent})
    db.commit()
    return _ok({**done, "image_id": im.id, "status": im.status, "annotations": len(im.annotations)})


def _in_bounds(im: ImageAsset, kind: str, data: dict, where: str):
    b = jobs.box_of(kind, data)
    if b is None or not im.width:
        return
    tol = 2.0
    if b["x"] < -tol or b["y"] < -tol or b["x"] + b["w"] > im.width + tol or b["y"] + b["h"] > im.height + tol:
        raise ToolError("OUT_OF_BOUNDS", f"{where}: the shape leaves the image ({im.width}×{im.height} px).",
                        "Coordinates are image pixels: bbox {x,y,w,h} with x,y the top-left corner.")


@tool()
def set_image_review(db, project_id: int, image_ids: list[int] | None = None, status: str = "",
                     flags: list[str] | None = None, note: str = "", job_id: int = 0,
                     confirm_scope: int | None = None, agent: str = AGENT) -> dict:
    """Give images a verdict: status “ready” (looks right — hand to a person),
    “fix” (something is wrong — say what in note);
    “approved” only where the project allows it. flags (e.g. ["agent_doubt"]) and a short
    note tell the reviewer why. Checked for every image first; nothing is applied if one fails.
    Instead of image_ids, job_id selects the images a job labeled that are still
    “auto” (status must be “ready”, and note must say how you checked — e.g.
    “sample-checked 48 objects, 45 ok, 3 removed”): use it after checking a sample of the
    job's output with render_class_crops, so a person is not asked to look at unchecked work."""
    p = _project(db, project_id)
    cfg = settings_svc.get(p)
    if job_id:
        if image_ids:
            raise ToolError("INVALID_INPUT", "Give image_ids or job_id, not both.")
        if status != "ready" or not note.strip():
            raise ToolError("INVALID_INPUT", "With job_id the status must be “ready” and the note must say how "
                                             "you checked the job's output.")
        j = _job(db, p, job_id)
        touched = [int(i) for i in json.loads(j.image_states or "{}")]
        images = [im for im in _images(db, p, touched) if im.status == "auto"] if touched else []
        if not images:
            raise ToolError("NOTHING_TO_REVIEW", f"Job {j.id} has no images still waiting (auto).")
    else:
        images = _images(db, p, image_ids or [])
    if not images:
        raise ToolError("INVALID_INPUT", "Give at least one image id.")
    if not status and not flags and not note:
        raise ToolError("INVALID_INPUT", "Give a status, flags or a note.")
    bad = [f for f in (flags or []) if f not in quality.FLAGS]
    if bad:
        raise ToolError("BAD_FLAG", f"Unknown flag(s): {bad}.", f"One of: {', '.join(quality.FLAGS)}.")
    if len(note) > 500:
        raise ToolError("INVALID_INPUT", "Keep the note under 500 characters — a short reason, not reasoning.")
    _confirm_scope(p, len(images), confirm_scope, "change the review state of")
    if status:
        for im in images:                               # all or nothing
            try:
                status_svc.check(im.status, status, "agent", has_annotations=bool(im.annotations), settings=cfg)
            except status_svc.StatusError as e:
                raise ToolError(e.code, f"Image {im.id}: {e}")
    for im in images:
        if status:
            status_svc.set_status(im, status, "agent", settings=cfg)
        if flags:
            quality.set_flags(im, quality.flags_of(im) + list(flags))
        if note:
            im.review_note = note
            if status == "fix" and "agent_doubt" not in quality.flags_of(im):
                quality.set_flags(im, quality.flags_of(im) + ["agent_doubt"])
    jobs.emit(db, p.id, "review.set", f"{agent}: {len(images)} image(s)" + (f" → {status}" if status else "")
              + (f" flags {sorted(flags)}" if flags else ""), actor="agent",
              data={"image_ids": [im.id for im in images][:200], "status": status, "agent": agent})
    db.commit()
    return _ok({"images": len(images), "status": status or None})


@tool()
def set_class_guidelines(db, project_id: int, class_id: int, description: str | None = None,
                         prompts: list[str] | None = None, min_size_px: int | None = None,
                         exemplars: list[dict] | None = None, rules: dict | None = None, agent: str = AGENT) -> dict:
    """Write down what a class means: description (what counts, what doesn't), text prompts
    for open-vocabulary models, a size floor, good examples ({image_id, annotation_uid}), and
    `rules` — {required: bool, count: [min, max], inside: class_id|null} — normally learned with
    learn_class_rules; set them by hand only to correct a learned rule.
    Descriptions and exemplars only when the user asks; `prompts` also after score_prompts shows
    which phrases work (those are what start_find_all uses). Never renames, reorders or deletes a class."""
    p = _project(db, project_id)
    c = _class(p, class_id)
    if description is not None:
        c.description = description[:4000]
    if prompts is not None:
        c.prompts = json.dumps([t.strip() for t in prompts if isinstance(t, str) and t.strip()][:32])
    if min_size_px is not None:
        if min_size_px < 0:
            raise ToolError("INVALID_INPUT", "min_size_px must be ≥ 0.")
        c.min_size_px = int(min_size_px)
    if rules is not None:
        c.rules = json.dumps(rules_svc.normalize(p, rules, rules_svc.get(c)))
    if exemplars is not None:
        clean = []
        for e in exemplars[:64]:
            im = _image(db, p, e.get("image_id"))
            if not any(a.uid == e.get("annotation_uid") for a in im.annotations):
                raise ToolError("ANNOTATION_NOT_ON_IMAGE", f"No annotation {e.get('annotation_uid')!r} on image {im.id}.")
            clean.append({"image_id": im.id, "annotation_uid": e["annotation_uid"]})
        c.exemplars = json.dumps(clean)
    jobs.emit(db, p.id, "class.guidelines", f"{agent} updated the guidelines of class “{c.name}”", actor="agent")
    db.commit()
    return _ok(_class_dict(c))


@tool()
def run_validation(db, project_id: int, image_ids: list[int] | None = None, statuses: list[str] | None = None,
                   low_conf: float = 0.5) -> dict:
    """Recompute review flags and priority (geometry, duplicates, low confidence, size and
    count outliers) for the project or some images. Run it after a job, before reviewing."""
    p = _project(db, project_id)
    if image_ids:
        _images(db, p, image_ids)
    return _ok(quality.run_validation(db, p, image_ids, statuses, low_conf))


@tool()
def cancel_job(db, project_id: int, job_id: int) -> dict:
    """Stop a running job. What it already wrote stays — rollback_job undoes that."""
    p = _project(db, project_id)
    return _ok(jobs.serialize_job(jobs.cancel(db, _job(db, p, job_id))))


@tool()
def rollback_job(db, project_id: int, job_id: int, agent: str = AGENT) -> dict:
    """Undo a finished job: annotations it added are removed, ones it replaced come back,
    image statuses return to what they were. Annotations edited since are kept (counted
    in kept_later_edits). Only jobs started by an agent — a person's job is theirs to undo."""
    p = _project(db, project_id)
    j = _job(db, p, job_id)
    if j.actor != "agent":
        raise ToolError("NOT_YOUR_JOB", f"Job {j.id} was started by a person.", "Ask them to roll it back in YAAP.")
    out = jobs.rollback(db, j, actor="agent")
    return _ok({k: v for k, v in out.items() if not k.endswith("image_ids")} | {"images": len(out["image_ids"])})


@tool()
def create_version(db, project_id: int, name: str = "", format: str = "yolo", approved_only: bool = True,
                   splits: dict | None = None, agent: str = AGENT) -> dict:
    """Generate a dataset version (YOLO or COCO) from the project — only when the user asks.
    approved_only (default) ships nothing unreviewed. Poll list_versions until it is ready."""
    p = _project(db, project_id)
    body = VersionCreate(name=name, format=format, approved_only=approved_only,
                         **({"splits": splits} if splits else {}))
    n = sum(1 for im in p.images if im.status == "approved") if approved_only else len(p.images)
    if not n:
        raise ToolError("NOTHING_TO_EXPORT", "No approved images yet — a person approves in the Review view.",
                        "Or pass approved_only=false if the user explicitly wants unreviewed labels.")
    v = DatasetVersion(project_id=p.id, name=body.name or f"v{len(p.versions) + 1}",
                       config=json.dumps(body.model_dump()), status="building")
    db.add(v)
    db.flush()
    jobs.emit(db, p.id, "version.created", f"{agent} started version “{v.name}” ({format}, {n} image(s))",
              actor="agent", data={"version_id": v.id})
    db.commit()
    jobs.spawn(exporter.build_version, p.id, v.id)
    return _ok({"version_id": v.id, "name": v.name, "status": "building", "images_in_scope": n})


@tool(read_only=True)
def list_versions(db, project_id: int) -> dict:
    """The project's dataset versions and whether each is building, ready or failed."""
    p = _project(db, project_id)
    return _ok([{"id": v.id, "name": v.name, "status": v.status, "stats": json.loads(v.stats or "{}"),
                 "created_at": v.created_at.isoformat()} for v in sorted(p.versions, key=lambda v: -v.id)])
