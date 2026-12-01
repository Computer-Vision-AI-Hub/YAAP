"""Who labeled what: for every class, how it got its boxes (a person, SAM 3 prompts, a trained model),
what is still missing, and — derived from the project's state, so it is always current — which step of the
"few labels → labeled dataset" workflow comes next and who has to do it."""
from __future__ import annotations

import json
from collections import Counter

from ..db import BootstrapRun, Job, Project
from . import bootstrap, rules

ORIGIN_SOURCE = {"sam": "SAM 3 prompt", "bootstrap": "trained model", "bootstrap_fill": "trained model",
                 "autolabel": "model"}
NEED_FOR_FILL = 10          # labeled images that contain a class before a model can reliably learn it
MIN_LABELED = 5


def _prompts(c) -> list:
    return bootstrap._prompts_of(c)


def coverage(db, project: Project) -> dict:
    classes = list(project.classes)
    ruleset = {c.id: rules.get(c) for c in classes}     # (an unreadable rule reads as none)
    human = {"labeled", "approved"}
    per = {c.id: {"human_images": 0, "human_objects": 0, "machine": Counter(), "images_with": set()} for c in classes}
    by_status = Counter(im.status for im in project.images)
    for im in project.images:
        for a in im.annotations:
            row = per.get(a.class_id)
            if row is None:
                continue
            row["images_with"].add(im.id)
            if a.source == "manual":
                row["human_objects"] += 1
            if a.source != "manual":
                row["machine"][ORIGIN_SOURCE.get(a.origin or "", "model" if a.source == "model" else "agent")] += 1
    for im in project.images:
        if im.status in human:
            for cid in {a.class_id for a in im.annotations}:
                if cid in per:
                    per[cid]["human_images"] += 1
    labelable = [im for im in project.images if im.annotations]
    out = []
    for c in classes:
        row, r = per[c.id], ruleset.get(c.id) or {}
        machine_total = sum(row["machine"].values())
        main = row["machine"].most_common(1)[0][0] if machine_total else None
        missing = (sum(1 for im in labelable if c.id not in {a.class_id for a in im.annotations})
                   if r.get("required") else None)
        if machine_total == 0:
            state = "needs_your_labels"
        elif missing:
            state = "partial"
        else:
            state = "covered"
        out.append({"class_id": c.id, "class": c.name, "state": state, "labeled_by": main or "you only",
                    "has_prompts": bool(_prompts(c)), "your_images": row["human_images"],
                    "your_objects": row["human_objects"],
                    "machine_objects": dict(row["machine"]), "images_missing_it": missing})
    stage, next_step, who = _stage(db, project, out, by_status)
    return {"stage": stage, "next_step": next_step, "who": who, "classes": out,
            "images": {"total": len(project.images), **dict(by_status)},
            "needs_your_labels": [c["class"] for c in out if c["state"] == "needs_your_labels"]}


def _stage(db, project: Project, rows: list[dict], by_status: Counter) -> tuple[str, str, str]:
    n_human = len(rules.reference(project))
    if n_human < MIN_LABELED:
        return ("label_examples", f"Label at least {MIN_LABELED} images with every class you want "
                                  f"({n_human} so far); 8–10 is better.", "person")
    scored = db.query(Job).filter(Job.project_id == project.id, Job.type == "score_prompts",
                                  Job.status.in_(("done", "partial"))).count() > 0   # a failed run scored nothing
    prompts_saved = any(r["has_prompts"] for r in rows)
    machine_any = any(r["machine_objects"] for r in rows)
    uncovered = [r for r in rows if r["state"] == "needs_your_labels"]
    if not prompts_saved and not machine_any:
        if not scored:
            return ("score_prompts", "Score candidate SAM 3 phrases per class against your labels "
                                     "(score_prompts), save the winners.", "agent")
    if prompts_saved and by_status.get("new", 0):
        return ("find_all", f"Run start_find_all: {by_status['new']} image(s) have no labels yet.", "agent")
    thin = [r for r in uncovered if r["your_images"] < NEED_FOR_FILL]
    if thin:
        return ("label_missing", "Label about %d more images that contain: %s — SAM 3 prompts could not find "
                                 "them and a model needs examples." % (NEED_FOR_FILL, ", ".join(r["class"] for r in thin)),
                "person")
    last = (db.query(BootstrapRun).filter(BootstrapRun.project_id == project.id, BootstrapRun.status.in_(("done", "partial")),
                                          BootstrapRun.config.like('%"fill_missing"%'))
            .order_by(BootstrapRun.id.desc()).first())
    seen = 0
    if last is not None:
        try:
            seen = last.train_images + len(json.loads(last.config or "{}").get("holdout_ids", []))
        except ValueError:
            seen = last.train_images
    fill_needed = last is None or n_human > seen        # a new fill run only helps once there are new labels
    ready = [r for r in uncovered if r["your_images"] >= NEED_FOR_FILL]
    partial = [r for r in rows if r["state"] == "partial"]
    if (ready or partial) and fill_needed:
        return ("fill", "Run start_bootstrap(mode=fill_missing): train on your labeled images and add "
                        + ", ".join(r["class"] for r in ready + partial) + " to the rest.", "agent")
    if uncovered:
        return ("label_missing", "The model could not learn %s from your labels yet — label about %d more images "
                                 "that contain them, then run the fill again." % (
                                     ", ".join(r["class"] for r in uncovered), NEED_FOR_FILL), "person")
    if by_status.get("auto", 0):
        return ("check", f"Run check_images on the {by_status['auto']} machine-labeled image(s) "
                         "not yet checked.", "agent")
    unlabeled = by_status.get("new", 0)
    if unlabeled:           # no prompts saved and no fill pending, but images still have nothing on them
        return ("label_rest", f"{unlabeled} image(s) have no labels yet — label them with start_find_all (once "
                              "prompts are saved), start_autolabel with a model, or start_bootstrap.", "agent")
    waiting = by_status.get("ready", 0) + by_status.get("fix", 0)
    if waiting:
        return ("review", f"{by_status.get('ready', 0)} image(s) ready for you, "
                          f"{by_status.get('fix', 0)} to fix — your turn.", "person")
    finished = by_status.get("approved", 0)
    if finished and finished == sum(by_status.values()):
        return ("done", "Every image is approved.", "nobody")
    return ("review", f"{sum(by_status.values()) - finished} image(s) are not approved yet — your turn.", "person")
