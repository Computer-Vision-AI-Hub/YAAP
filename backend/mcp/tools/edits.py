"""Tools that change annotations, review states, class guidelines and versions — and cancel or roll back jobs."""
from __future__ import annotations

import json

from ...db import (
    DatasetVersion,
    ImageAsset,
)
from ...schemas import (
    AnnotationIn,
    VersionCreate,
)
from ...services import annotations as ann_svc
from ...services import (
    exporter,
    geometry,
    jobs,
    quality,
)
from ...services import rules as rules_svc
from ...services import settings as settings_svc
from ...services import status as status_svc
from .base import (
    AGENT,
    ToolError,
    _class,
    _class_dict,
    _confirm_scope,
    _image,
    _images,
    _job,
    _ok,
    _project,
    tool,
)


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
            try:
                shape.kind, shape.data = geometry.normalize(shape.kind, shape.data, im.width, im.height, p.task_type)
            except geometry.GeometryError as e:
                raise ToolError("INVALID_SHAPE", f"{where}: {e}.", "Give a simple outline inside the image with an area.")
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
            try:
                _, shape.data = geometry.normalize(a.kind, shape.data, im.width, im.height, "")   # same kind
            except geometry.GeometryError as e:
                raise ToolError("INVALID_SHAPE", f"{where}: {e}.", "Give a simple outline inside the image with an area.")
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
    status_svc.after_machine_edit(im)            # agent work is machine output until someone reviews it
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
                status_svc.check_lock(im)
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
        c.prompts = json.dumps(list(dict.fromkeys(t.strip() for t in prompts if isinstance(t, str) and t.strip()))[:32])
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
