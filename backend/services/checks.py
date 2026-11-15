"""Check machine-labeled images against the rules people's labels taught (services/rules.py) and route
them: images that pass go to "ready", images with a gap or too many boxes go to "fix"
with the reason. A box that lies outside the class it always sits in is a stray and is removed — only
ever a model's or an agent's box, never a person's, and never on an approved image.

This is a structural check, not a visual one: it says "counts and positions match what you labeled",
and the note on every image says so."""
from __future__ import annotations

import json
from collections import Counter

from ..db import ImageAsset, Project
from . import annotations as ann_svc
from . import jobs, quality, rules, status
from . import settings as settings_svc

CHECKABLE = ("auto", "ready", "fix")    # nothing a person made or approved
CHECK_FLAGS = ("missing_class", "extra_boxes", "stray_removed")
NOTE_PREFIX = "Rule check"


class CheckError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _contains(boxes: list[dict], box: dict) -> bool:
    return any(rules._center_in(box, o) for o in boxes)


def check_image(db, project: Project, im: ImageAsset, ruleset: dict[int, dict], names: dict[int, str], *,
                actor: str, remove_stray: bool, route: bool, settings: dict) -> dict:
    """→ {"removed": n, "missing": [...], "extra": [...], "status": new status or ""} for one image."""
    db.expire(im, ["annotations"])
    anns = list(im.annotations)
    boxes: dict[int, list[dict]] = {}
    for a in anns:
        b = jobs.box_of(a.kind, a.data_obj)
        if b:
            boxes.setdefault(a.class_id, []).append(b)

    removed = 0
    if remove_stray:
        for a in anns:
            r = ruleset.get(a.class_id) or {}
            container = r.get("inside")
            b = jobs.box_of(a.kind, a.data_obj)
            if a.source == "manual" or not container or b is None:
                continue
            outer = boxes.get(container, [])
            if outer and not _contains(outer, b):             # no container at all is a gap, not a stray
                ann_svc.remove(db, a, actor="agent" if actor == "agent" else "job")
                removed += 1
        if removed:
            db.flush()
            db.expire(im, ["annotations"])
            anns = list(im.annotations)
    counts = Counter(a.class_id for a in anns if jobs.box_of(a.kind, a.data_obj))

    missing, extra = [], []
    for cid, r in ruleset.items():
        rng = r.get("count")
        if not rng:
            continue
        n = counts.get(cid, 0)
        if r.get("required") and n < max(1, rng[0]):
            missing.append(names[cid] if n == 0 else f"{names[cid]} ({n} of {rng[0]})")
        elif n > rng[1]:
            extra.append(f"{names[cid]} ({n}, at most {rng[1]} in labeled images)")

    new_flags = []
    if missing:
        new_flags.append("missing_class")
    if extra:
        new_flags.append("extra_boxes")
    if removed:
        new_flags.append("stray_removed")
    kept = [f for f in quality.flags_of(im) if f not in CHECK_FLAGS]
    quality.set_flags(im, kept + new_flags)

    n_ref = next((r.get("learned_from") for r in ruleset.values() if r.get("learned_from")), 0)
    parts = []
    if missing:
        parts.append("missing " + ", ".join(missing))
    if extra:
        parts.append("too many " + ", ".join(extra))
    if removed:
        parts.append(f"removed {removed} stray box(es) outside the class they always sit in")
    problem = bool(missing or extra)
    note = (f"{NOTE_PREFIX} (learned from {n_ref} labeled images): " + "; ".join(parts) + "." if problem else
            f"{NOTE_PREFIX} passed (counts and positions match {n_ref} labeled images)"
            + (f"; removed {removed} stray box(es)" if removed else "") + ". Not visually checked.")
    old = (im.review_note or "").strip()
    im.review_note = note if (problem or not old or old.startswith(NOTE_PREFIX)) else f"{old} · {note}"

    new_status = ""
    if route and anns:
        want = "fix" if problem else "ready"
        try:
            new_status = status.set_status(im, want, actor, settings=settings)
        except status.StatusError:
            new_status = ""
    return {"removed": removed, "missing": missing, "extra": extra, "status": new_status, "problem": problem}


def check_images(db, project: Project, images: list[ImageAsset], *, actor: str = "agent", agent: str = "",
                 remove_stray: bool = True, route: bool = True, job_id: int | None = None) -> dict:
    """Check and route `images` (only the ones nobody approved). → counts and the ids that need work."""
    try:
        ruleset = rules.ensure(project)
    except rules.RulesError as e:
        raise CheckError(e.code, str(e)) from e
    if not any(r.get("count") for r in ruleset.values()):
        raise CheckError("NO_RULES", "No class has a rule yet — label more images, or set rules by hand.")
    names = {c.id: c.name for c in project.classes}
    settings = settings_svc.get(project)
    out = {"checked": 0, "ready": 0, "fix": 0, "stray_removed": 0, "skipped_not_checkable": 0,
           "problems": Counter(), "problem_image_ids": [], "review_image_ids": []}
    for im in images:
        if im.status not in CHECKABLE or not im.annotations:
            out["skipped_not_checkable"] += 1
            continue
        r = check_image(db, project, im, ruleset, names, actor=actor, remove_stray=remove_stray, route=route,
                        settings=settings)
        out["checked"] += 1
        out["stray_removed"] += r["removed"]
        for m in r["missing"]:
            out["problems"]["missing " + m.split(" (")[0]] += 1
        for x in r["extra"]:
            out["problems"]["too many " + x.split(" (")[0]] += 1
        if r["problem"]:
            out["problem_image_ids"].append(im.id)
        else:
            out["review_image_ids"].append(im.id)
        if r["status"] in ("ready", "fix"):
            out[r["status"]] += 1
    out["problems"] = dict(out["problems"])
    jobs.emit(db, project.id, "check.done",
              f"{agent or actor}: rule-checked {out['checked']} image(s) — {out['ready']} → ready, "
              f"{out['fix']} → needs re-annotation, {out['stray_removed']} stray box(es) removed",
              job_id=job_id, actor=actor if actor in ("agent", "human") else "job",
              data={"problems": out["problems"], "problem_image_ids": out["problem_image_ids"][:200]})
    db.commit()
    out["problem_image_ids"] = out["problem_image_ids"][:500]
    out["review_image_ids"] = out["review_image_ids"][:500]
    out["rules_learned_from"] = next((r.get("learned_from") for r in ruleset.values() if r.get("learned_from")), 0)
    return out
