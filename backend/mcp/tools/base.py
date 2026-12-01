"""What every tool shares: the answer envelope, the registry (TOOLS, READ_ONLY) and @tool, and the lookups that
check every id against the project."""
from __future__ import annotations

import functools
import json

from pydantic import ValidationError

from ...db import (
    Annotation,
    ImageAsset,
    Job,
    LabelClass,
    Project,
    SessionLocal,
)
from ...log import log
from ...services import annotations as ann_svc
from ...services import (
    autolabel,
    checks,
    findall,
    jobs,
    preview,
    prompts,
)
from ...services import rules as rules_svc
from ...services import settings as settings_svc
from ...services import status as status_svc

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
            except Exception as e:                      # never a stack trace to the agent — but one in our log
                db.rollback()
                log.exception("agent tool %s failed", fn.__name__)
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
