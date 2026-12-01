"""Tools that label: auto-label, prompt scoring, find-all, Bootstrap, coverage, class rules, the rule check,
feedback and uncertainty ranking."""
from __future__ import annotations

import json
import random

from ...db import (
    BootstrapRun,
)
from ...schemas import (
    BootstrapRequest,
    FindAllRequest,
    FindTarget,
    InferenceRequest,
    ScoreRequest,
)
from ...services import (
    autolabel,
    bootstrap,
    checks,
    coverage,
    feedback,
    findall,
    inference,
    jobs,
    prompts,
    quality,
)
from ...services import rules as rules_svc
from ...services import settings as settings_svc
from ...services import status as status_svc
from .base import (
    AGENT,
    MAX_PAGE,
    ToolError,
    _class,
    _confirm_scope,
    _images,
    _job,
    _ok,
    _project,
    tool,
)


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
                   sample: int = 0, conf: float = 0.4, confirm_scope: int | None = None, request_key: str = "",
                   agent: str = AGENT) -> dict:
    """Label images with SAM 3 using each class's saved prompts (set them with set_class_guidelines
    after score_prompts). Only images with no annotations are touched, so nothing a person or
    model already wrote is changed. Results land as auto predictions (a job; poll
    get_job). Check a sample with render_class_crops, remove wrong objects with update_annotations,
    then set_image_review(job_id=…, status="ready", note=…). sample=N labels only N images spread
    over the scope (try the prompts before the full run). Above the project's threshold,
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
    if sample < 0:
        raise ToolError("BAD_SAMPLE", "sample must be 0 (all) or a positive number of images.")
    req = FindAllRequest(mode="classes", targets=targets, image_ids=image_ids or [], only_unannotated=True, conf=conf)
    in_scope = findall.scope(p, req)
    if sample and sample < len(in_scope):
        rnd = random.Random(f"{p.id}:{len(in_scope)}:{sample}")     # spread over the scope; the same for a retry
        req.image_ids = sorted(im.id for im in rnd.sample(in_scope, sample))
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
                    holdout: bool = True, replace_other_tools: bool = False, pick_route: bool = True,
                    confirm_scope: int | None = None,
                    request_key: str = "", agent: str = AGENT) -> dict:
    """Train a small model on the labeled images, then label every image nobody has labeled (and
    replace earlier unreviewed predictions) with it — a job on the local GPU (poll get_job; takes
    minutes). It learns from images a person labeled or approved; images you marked “ready” count
    only if the project's bootstrap_uses_reviewed setting is on (a person turns it on). Needs ≥5
    labeled images. Each round registers a “Bootstrap rN” weight usable with start_autolabel.
    mode="relabel" keeps predictions SAM 3 find-all or Run a model made unless replace_other_tools=True:
    set it when the trained model should take over from find-all (e.g. after people corrected some of
    find-all's images — a model trained on those usually beats the uncorrected find-all output).

    mode="fill_missing" is for images that already hold labels (SAM 3's, say) but lack some classes:
    it trains on the people's labeled images ONLY, scores the model on ~20 % of them it did not train
    on, and adds boxes for the classes it is good at (held-out F1 ≥ min_f1; fill_class_ids, default:
    every class with no saved text prompts, or every class when all have prompts) to every image that is not a person's. Nothing is replaced
    or removed, statuses stay, and the result is rule-checked: clean images → “ready”, images with a
    missing class or too many boxes → “fix” with the reason; stray boxes outside the
    class they always sit in are removed. The job result reports each class's held-out score and
    whether it was added — read it, and tell the user which classes still need their labels.
    pick_route (on by default; fill_missing): every class is compared — SAM 3's saved prompts and the new model on the
    same held-out images — and each class keeps the better source; where the model wins, SAM's unreviewed objects of
    that class are replaced by the model's. The result's `route` per class says which. pick_route=False: only the
    classes without prompts (or fill_class_ids) are added, next to what is there."""
    p = _project(db, project_id)
    cfg = settings_svc.get(p)
    again = jobs.find_by_key(db, p.id, request_key)
    if isinstance(again, BootstrapRun):
        return _ok({"job_id": again.id, "run_id": again.id, "status": "already started"})
    for cid in fill_class_ids or []:
        _class(p, cid)
    req = BootstrapRequest(model_arch=model_arch, epochs=epochs, conf=conf, mode=mode,
                           fill_classes=fill_class_ids or [], min_f1=min_f1, holdout=holdout,
                           relabel_other_tools=replace_other_tools, pick_route=pick_route)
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
    kept = 0 if fill or replace_other_tools else sum(1 for im in p.images if bootstrap._other_tools_only(im))
    run_cfg = json.loads(run.config or "{}")
    warns = ([f"{waiting} image(s) you marked “ready” are not used for training: the project's "
              "bootstrap_uses_reviewed setting is off — ask the user if they want it on."]
             if waiting and not cfg["bootstrap_uses_reviewed"] else [])
    if kept:
        warns.append(f"{kept} image(s) hold only SAM 3 / Run-a-model predictions and keep them — this round does not "
                     "relabel them. Pass replace_other_tools=True to let the trained model take over.")
    return _ok({"job_id": run.job_id, "run_id": run.id, "round": run.round, "epochs": run.epochs,
                "train_images": run.train_images, "target_images": run.target_images, "mode": req.mode,
                **({"holdout_images": len(run_cfg.get("holdout_ids", [])),
                    "fill_classes": run_cfg.get("fill_classes", [])} if fill else {})},
               warnings=warns or None)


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
