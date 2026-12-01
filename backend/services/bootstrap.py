"""Bootstrap — label a handful of images, a quickly trained model labels the rest.

One round: train a small YOLO model on every human-checked image (annotated /
approved — an approved image with no boxes trains as background), then run it over the images
nobody has labeled and, optionally, over earlier predictions nobody has reviewed
yet and over rejected ones. Its output lands as model predictions (status
auto, i.e. in Review); accepting them there makes them training data for
the next round, rejecting them hands them to the round after that.

Both phases run in the train_worker subprocess. The round is one row in the job list (a BootstrapRun, with
`phase` training → labeling while it runs); its two steps are rows of their own with parent_id = the round:
training is an ordinary TrainJob (log, Stop and the registered weights show on the Train page too), and the
labeling pass an AutolabelJob, so the Auto-label page can show its log.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import yaml
from sqlalchemy import update

from ..config import PRETRAINED_MODELS
from ..db import Annotation, AutolabelJob, BootstrapRun, ImageAsset, Project, TrainJob
from ..log import log
from . import annotations, checks, exporter, inference, jobs, prompts, status, storage, trainer

MIN_HOLDOUT_OBJECTS = 5        # a class scored on fewer held-out objects than this is added, but marked unverified
ACTIVE = jobs.ACTIVE          # a round runs (phase: training | labeling) until it is done, failed or cancelled
TRAIN_STATUSES = status.PERSON    # a human has checked these
MIN_LABELED = 5
RECOMMENDED = 10        # ~0.74 box F1 on a 5-class test set (spike, 2026-10)
FEW_EXAMPLES = 5        # a class with fewer labeled objects than this gets mixed up with others
# classification needs far more: on VisDrone vehicle crops 8 per class gave ~35 % accuracy (4 classes),
# 24 per class ~55 %, 40 per class ~65 %
FEW_EXAMPLES_CLS = 20
DEFAULT_IMGSZ = {"detect": 640, "segment": 640, "classify": 224}   # 224 = ultralytics' classification size
DEFAULT_MODEL = {"detect": "yolo11n.pt", "segment": "yolo11n-seg.pt", "classify": "yolo11n-cls.pt"}
LAUNCH_GRACE = 600      # s a round may sit between "created" and "worker started"
FILL_STATUSES = status.FILLABLE   # fill_missing never touches
HUMAN_STATUSES = status.PERSON      # …a person's images: it trains on them, nothing else
HOLDOUT_MIN = 10        # fewer labeled images and a held-out score would cost more labels than it tells
HOLDOUT_SHARE = 0.2


class BootstrapError(RuntimeError):
    pass


class BootstrapBusy(BootstrapError):
    pass


def _now():
    return dt.datetime.utcnow()


STEP_BUDGET = 1000        # optimizer steps a round aims for


def auto_epochs(n_images: int, imgsz: int = 640) -> int:
    """About STEP_BUDGET optimizer steps, whatever the number of images: a step is one batch, so more images mean more
    steps per epoch and fewer epochs are needed (12 images → 300 epochs, 40 → 200, 80 → 200, 200 → 77, never below 50 or above 300).
    The old rule (4500 / images) gave 80 images only 56 epochs — fewer steps than 20 images got — and the second round
    of a Dart test came out worse than the first. (On VisDrone, 15 images at imgsz 1280: 100 epochs gave box F1 .38,
    300 gave .51, so few images keep the 300.)"""
    n = max(n_images, 1)
    steps_per_epoch = max(1, -(-n // auto_batch(n, imgsz)))        # ceil
    return max(50, min(300, round(STEP_BUDGET / steps_per_epoch)))


def auto_batch(n_images: int, imgsz: int) -> int:
    """8 (16 from 64 images on) at 640 px, halved for every doubling of imgsz: GPU memory grows with
    the pixel count, and batch 16 at 1280 ran out of memory on a 6 GB card."""
    b = 8 if n_images < 64 else 16
    while imgsz > 640 * 1.25 and b > 2:
        imgsz /= 2
        b //= 2
    return b


def class_folder(name: str) -> str:
    """Classification trains from one folder per class — the name must be a path segment."""
    return name.replace("/", "_").replace("\\", "_")


def training_images(project: Project) -> list[ImageAsset]:
    """Human-checked images (plus agent-reviewed ones if the project allows it). The ones
    without annotations train as background (detect/segment only — classification needs a
    class on every image)."""
    from . import settings
    reviewed = settings.get(project)["bootstrap_uses_reviewed"]
    out = [im for im in project.images
           if im.status in TRAIN_STATUSES or (reviewed and im.status == "ready" and im.annotations)]
    if project.task_type == "classify":
        out = [im for im in out if any(a.kind == "classification" for a in im.annotations)]
    return out


def human_images(project: Project) -> list[ImageAsset]:
    """What fill_missing trains on: only images a person labeled or approved. Machine-labeled images are
    left out on purpose — they lack the very classes being filled in, and a model would learn that those
    classes are background."""
    return [im for im in project.images if im.status in HUMAN_STATUSES and im.annotations]


def fill_targets(project: Project) -> list[ImageAsset]:
    return [im for im in project.images if im.status in FILL_STATUSES]


def _prompts_of(c) -> list:
    try:
        v = json.loads(c.prompts or "[]")
    except ValueError:
        return []
    return v if isinstance(v, list) else []


def default_fill_classes(project: Project) -> list[int]:
    """The classes with no saved SAM 3 prompts — the ones text prompts could not find. When every class has
    prompts, every class: the model then adds the objects SAM 3 missed, for the classes it scores well on
    (held-out F1 ≥ min_f1), next to SAM's — duplicates of what is there are skipped."""
    return [c.id for c in project.classes if not _prompts_of(c)] or [c.id for c in project.classes]


def pick_holdout(images: list[ImageAsset]) -> list[ImageAsset]:
    """An even spread of ~20 % of the labeled images, at least 2, kept out of training to score on."""
    rows = sorted(images, key=lambda im: im.id)
    k = max(2, round(len(rows) * HOLDOUT_SHARE))
    step = len(rows) / k
    return [rows[int(i * step + step / 2)] for i in range(k)]


OWN_ORIGINS = ("bootstrap", "")      # "" = made before origins were recorded: replaced, as it always was


def is_target(im: ImageAsset, refresh_unreviewed: bool, relabel_rejected: bool = False,
              other_tools: bool = False) -> bool:
    """May a round (re)label this image? Yes if nobody labeled it; with refresh_unreviewed
    if all it holds is an unreviewed model guess; with relabel_rejected if it is a model
    guess someone rejected. Boxes a person drew are never replaced, and guesses made by another
    tool (SAM find-all, Run a model) only with other_tools — an early Bootstrap model is often
    worse than SAM, and replacing SAM's boxes threw good work away."""
    if im.status == "new":
        return not im.annotations
    if (im.status == "auto" and refresh_unreviewed) or \
            (im.status == "fix" and relabel_rejected):
        return all(a.source == "model" and (other_tools or (a.origin or "") in OWN_ORIGINS)
                   for a in im.annotations)
    return False


def _other_tools_only(im: ImageAsset) -> bool:
    """Unreviewed/rejected predictions that only relabel_other_tools would let a round replace."""
    return (im.status in ("auto", "fix")
            and is_target(im, True, True, True) and not is_target(im, True, True, False))


def summary(db, project: Project) -> dict:
    """What the Auto-label page needs before (and between) rounds. Counted with grouped SQL queries — going
    through every image's annotations in Python took 4–8 s on a 5 000-image project."""
    from sqlalchemy import case, func
    own = list(OWN_ORIGINS)
    counts = {iid: (n, manual, other, cls) for iid, n, manual, other, cls in db.query(
        Annotation.image_id, func.count(Annotation.id),
        func.sum(case((Annotation.source != "model", 1), else_=0)),
        func.sum(case((Annotation.source == "model", case((func.coalesce(Annotation.origin, "").in_(own), 0), else_=1)),
                      else_=0)),
        func.sum(case((Annotation.kind == "classification", 1), else_=0)))
        .join(ImageAsset, ImageAsset.id == Annotation.image_id).filter(ImageAsset.project_id == project.id)
        .group_by(Annotation.image_id)}
    status = dict(db.query(ImageAsset.id, ImageAsset.status).filter(ImageAsset.project_id == project.id))
    c = lambda iid: counts.get(iid, (0, 0, 0, 0))  # noqa: E731
    from . import settings
    train_statuses = TRAIN_STATUSES + (("ready",) if settings.get(project)["bootstrap_uses_reviewed"] else ())
    train_ids = [i for i, st in status.items() if st in train_statuses
                 and (st != "ready" or c(i)[0] > 0)
                 and (project.task_type != "classify" or c(i)[3] > 0)]
    labeled = sum(1 for i in train_ids if c(i)[0] > 0)
    per_class = {cl.id: 0 for cl in project.classes}
    for cid, n in (db.query(Annotation.class_id, func.count(Annotation.id))
                   .join(ImageAsset, ImageAsset.id == Annotation.image_id)
                   .filter(ImageAsset.project_id == project.id, ImageAsset.status.in_(list(train_statuses)))
                   .group_by(Annotation.class_id)):
        if cid in per_class:
            per_class[cid] = n
    model_only = lambda i, other_ok: c(i)[1] == 0 and (other_ok or c(i)[2] == 0)  # noqa: E731  (= is_target's rule)
    by_status = lambda st, cond: sum(1 for i, s_ in status.items() if s_ == st and cond(i))  # noqa: E731
    train = train_ids
    names = {c.id: c.name for c in project.classes}
    runs = (db.query(BootstrapRun).filter_by(project_id=project.id)
            .order_by(BootstrapRun.id.desc()).all())
    if runs:
        refresh(db, runs[0])
    last_done = next((r for r in runs if r.status in jobs.FINISHED_OK), None)
    return {
        "task": project.task_type,
        "models": PRETRAINED_MODELS.get(project.task_type, []),
        "downloaded": [m for m in PRETRAINED_MODELS.get(project.task_type, []) if inference.alias_present(m)],
        "default_model": DEFAULT_MODEL.get(project.task_type, ""),
        "labeled": labeled, "background": len(train) - labeled,
        # e.g. 10 Shapes images with only 4 circles: the model finds every shape, but calls many circles hexagons
        "few_examples": [{"name": names[cid], "count": n} for cid, n in per_class.items()
                         if n < (FEW_EXAMPLES_CLS if project.task_type == "classify" else FEW_EXAMPLES)],
        "default_imgsz": DEFAULT_IMGSZ.get(project.task_type, 640),
        "new": by_status("new", lambda i: c(i)[0] == 0),
        "unreviewed": by_status("auto", lambda i: model_only(i, False)),
        "rejected": by_status("fix", lambda i: model_only(i, False)),
        # predictions from SAM / Run a model: kept unless "also replace other tools' predictions" is ticked
        "other_unreviewed": by_status("auto", lambda i: model_only(i, True) and c(i)[2] > 0),
        "other_rejected": by_status("fix", lambda i: model_only(i, True) and c(i)[2] > 0),
        "min_labeled": MIN_LABELED, "recommended": RECOMMENDED,
        "auto_epochs": auto_epochs(len(train), DEFAULT_IMGSZ.get(project.task_type, 640)),
        "next_round": _next_round(db, project.id),
        "new_since_last": labeled - last_done.train_images if last_done else None,
        "last_run": runs[0] if runs else None,
    }


def _next_round(db, pid: int) -> int:
    return db.query(BootstrapRun).filter(BootstrapRun.project_id == pid,
                                         BootstrapRun.status.in_(jobs.FINISHED_OK)).count() + 1


def to_review(db, run: BootstrapRun) -> int:
    """How many of this round's images still wait in Review."""
    aj = db.get(AutolabelJob, run.autolabel_job_id) if run.autolabel_job_id else None
    ids = json.loads(aj.labeled_image_ids or "[]") if aj else []
    if not ids:
        return 0
    return (db.query(ImageAsset).filter(ImageAsset.id.in_(ids), ImageAsset.status == "auto")
            .count())


def start(db, project: Project, req, *, actor: str = "human", agent: str = "",
          request_key: str = "") -> BootstrapRun:
    """Validate, build the training set and launch the worker. Returns the new run."""
    task = project.task_type
    classes = list(project.classes)
    train, labeled, targets, fill_ids, holdout_ids, arch = _plan_round(db, project, req)
    fill = req.mode == "fill_missing"
    imgsz = req.imgsz or DEFAULT_IMGSZ.get(task, 640)
    epochs = req.epochs or auto_epochs(len(train), imgsz)
    rnd = _next_round(db, project.id)
    inference.announce_download(db, project.id, arch)     # offline + not on disk: say so before the worker fails
    cfg = req.model_dump()
    # the model's class names → class ids, as of now: a class renamed mid-round still maps
    cfg["class_map"] = {**{class_folder(c.name): c.id for c in classes}, **{c.name: c.id for c in classes}}
    cfg["fill_classes"], cfg["holdout_ids"] = fill_ids, holdout_ids
    run = jobs.open_job(db, project.id, "bootstrap", total=len(targets),
                        params={"round": rnd, "model_arch": arch, "epochs": epochs,
                                "train_images": len(labeled), "mode": req.mode,
                                **({"fill_classes": fill_ids, "holdout_images": len(holdout_ids)} if fill else {})},
                        actor=actor, agent=agent, request_key=request_key, cls=BootstrapRun,
                        round=rnd, phase="training", config=json.dumps(cfg), model_arch=arch, epochs=epochs,
                        train_images=len(labeled), target_images=len(targets), message="Preparing the training set…")
    job = TrainJob(project_id=project.id, version_id=0, model_arch=arch, status="queued",   # no version: own set
                   parent_id=run.id, total=1, actor=actor, agent=agent)
    db.add(job)
    db.flush()
    job.run_key = trainer.run_key(job)
    run.train_job_id = job.id
    job.params = json.dumps({"bootstrap_run": run.id, "bootstrap_round": rnd})
    db.commit()                          # job stays "queued" with no pid until launched — see refresh()
    try:
        data = build_dataset(project, train, _dataset_dir(job))
    except Exception as e:
        _end(db, run, "failed", error=f"Could not build the training set: {e}")
        db.delete(job)
        db.commit()
        raise BootstrapError(run.error) from e
    job.params = json.dumps({
        "data": str(data), "epochs": epochs, "imgsz": imgsz,
        "batch": auto_batch(len(train), imgsz), "patience": 0, "device": req.device,
        "task": task, "is_rtdetr": False,
        "extra": {"val": False},    # tiny sets: no held-out split, so per-epoch validation is wasted time
        "bootstrap_run": run.id, "bootstrap_round": rnd,
        "weight_name": f"Bootstrap r{rnd}{' fill' if fill else ''} · {Path(arch).stem} · {len(labeled)} imgs",
    })
    run.message = f"Starting training on {len(labeled)} labeled image(s)…"
    db.commit()
    _release_gpu()
    try:
        trainer.launch(db, job)
    except Exception as e:
        _end(db, run, "failed", error=f"Could not start the worker: {e}")
        db.commit()
        raise BootstrapError(run.error) from e
    return run



def _plan_round(db, project: Project, req):
    """Check a round can start and decide what it trains on and what it labels — writes nothing.
    → (training images, the labeled ones among them, target images, classes to fill, held-out image ids, model)."""
    task = project.task_type
    classes = list(project.classes)
    if not classes:
        raise BootstrapError("Add your classes and label a few images first.")
    for r in db.query(BootstrapRun).filter(BootstrapRun.project_id == project.id,
                                           BootstrapRun.status.in_(ACTIVE)).all():
        if refresh(db, r).status in ACTIVE:
            raise BootstrapBusy(f"Bootstrap round {r.round} is still running.")
    busy = jobs.busy_with(db, project.id)
    if busy:
        raise BootstrapBusy(busy)
    arch = req.model_arch or DEFAULT_MODEL.get(task, "")
    if arch not in PRETRAINED_MODELS.get(task, []):
        raise BootstrapError(f"'{arch}' is not a {task} model — pick one from the list.")
    inference.resolve_weights(arch)     # also points ultralytics' downloads at MODELS_DIR, like Train does

    fill = req.mode == "fill_missing"
    fill_ids: list[int] = []
    holdout_ids: list[int] = []
    if fill:
        if task == "classify":
            raise BootstrapError("Filling in missing classes works for boxes and outlines, not classification.")
        train = human_images(project)
        known = {c.id for c in classes}
        default = [c.id for c in classes] if getattr(req, "pick_route", False) else default_fill_classes(project)
        fill_ids = [c for c in (req.fill_classes or default) if c in known]
        if not fill_ids:
            raise BootstrapError("No class to fill in: none of the chosen classes is in this project — choose "
                                 "existing classes (fill_classes; fill_class_ids for agents) or leave it empty.")
        if req.holdout and len(train) >= HOLDOUT_MIN:
            held = {im.id for im in pick_holdout(train)}
            holdout_ids = sorted(held)
            train = [im for im in train if im.id not in held]
    else:
        train = training_images(project)
    labeled = [im for im in train if im.annotations]
    if len(labeled) < MIN_LABELED:
        raise BootstrapError(f"Label at least {MIN_LABELED} images first ({len(labeled)} so far) — "
                             f"about {RECOMMENDED} already gives a useful model.")
    if task == "classify" and len({a.class_id for im in labeled for a in im.annotations
                                   if a.kind == "classification"}) < 2:
        raise BootstrapError("Classification needs labeled images of at least two classes.")
    if fill:
        targets = fill_targets(project)
        if not targets:
            raise BootstrapError("Every image is approved or labeled by a person — nothing to fill in.")
    else:
        targets = [im for im in project.images
                   if is_target(im, req.refresh_unreviewed, req.relabel_rejected, req.relabel_other_tools)]
        if not targets:
            raise BootstrapError("Every image is already labeled or reviewed — nothing left to label. "
                                 "To add classes to images that already have labels, use mode=fill_missing.")

    return train, labeled, targets, fill_ids, holdout_ids, arch

def _release_gpu():
    try:
        from . import sam
        sam.release_gpu()
    except Exception:       # SAM never loaded / not installed — nothing to free
        log.debug("SAM GPU release skipped", exc_info=True)


def _dataset_dir(job: TrainJob | None) -> Path | None:
    """Where the round's training set is copied: inside its training step's run folder."""
    return trainer.run_dir(job) / "dataset" if job is not None else None


def _drop_dataset(db, run: BootstrapRun):
    d = _dataset_dir(db.get(TrainJob, run.train_job_id) if run.train_job_id else None)
    if d is not None:
        shutil.rmtree(d, ignore_errors=True)   # copies — not needed any more


def _end(db, run: BootstrapRun, status: str, *, error: str = "", message: str | None = None,
         result: dict | None = None):
    """End the round and whichever of its steps is still open, through the job list (finish time, event).
    A step that already ended keeps its own status."""
    for step in (run.train_job_id, run.autolabel_job_id):
        if step:
            jobs.close_job(db, step, status, error=error)
    if message is not None:
        run.message = message
    run.phase = ""
    jobs.close_job(db, run.id, status, error=error, result=result)


def _done_result(run: BootstrapRun) -> dict:
    try:
        rep = json.loads(run.report or "{}")
    except ValueError:
        rep = {}
    return {"round": run.round, "weight_id": run.weight_id, "message": run.message, **rep}


def build_dataset(project: Project, images: list[ImageAsset], out: Path) -> Path:
    """Write `images` in ultralytics layout under `out`; returns what `data=` should get.
    Originals are COPIED, never linked: ultralytics re-saves JPEGs it thinks are corrupt
    (bytes after the end marker, common on phone photos) in place. Annotations are in the
    image's EXIF-oriented pixel frame, which is also how ultralytics reads it. Validation
    reuses the training images — with ~10 images a held-out split costs labels, says little."""
    task = project.task_type
    classes = list(project.classes)
    class_idx = {c.id: i for i, c in enumerate(classes)}
    names = {c.id: c.name for c in classes}
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    if task != "classify":
        (out / "images").mkdir()
        (out / "labels").mkdir()
    for im in images:
        src = storage.image_path(project.id, im.filename)
        if not src.exists():
            continue
        name = f"{im.id}_{im.filename}"
        if task == "classify":
            tag = next(a for a in im.annotations if a.kind == "classification")
            for split in ("train", "val"):
                dst = out / split / class_folder(names[tag.class_id]) / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        else:
            shutil.copyfile(src, out / "images" / name)
            exporter._write_label_txt(out / "labels" / f"{Path(name).stem}.txt", exporter._ann_dicts(im),
                                      class_idx, im.width, im.height, task)
    if task == "classify":
        return out
    data = {"path": str(out.resolve()), "train": "images", "val": "images",
            "names": {i: c.name for i, c in enumerate(classes)}}
    (out / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return out / "data.yaml"


# ── worker side (train_worker.py, after/while training) ──────────────
def track_epochs(model, db, run_id: int):
    """Mirror training progress into the run row, which the Auto-label page polls."""
    run = db.get(BootstrapRun, run_id)

    def on_epoch_end(tr):
        run.epoch = tr.epoch + 1
        run.message = f"Training — epoch {tr.epoch + 1}/{tr.epochs}"
        db.commit()

    model.add_callback("on_train_epoch_end", on_epoch_end)


def _save(db, iid: int, seen: str, preds: list[dict], class_map: dict, *, job_id: int | None = None,
          source_model: str = "") -> str:
    """Write one image's predictions, but only if nobody touched it since the round picked it."""
    claimed = jobs.claim_image(db, iid, seen)
    if not claimed or not preds:        # touched meanwhile / nothing found: an earlier guess stays
        db.rollback()
        return "touched" if not claimed else "empty"
    # this round's guess replaces an unreviewed earlier one
    for a in db.query(Annotation).filter(Annotation.image_id == iid, Annotation.source == "model").all():
        annotations.remove(db, a, actor="job", job_id=job_id)
    db.flush()
    for p in preds:
        annotations.add(db, iid, class_map[p["class_name"]], p["kind"], p["data"], actor="job",
                        confidence=p["confidence"], origin="bootstrap", source_model=source_model, job_id=job_id)
    db.execute(update(ImageAsset).where(ImageAsset.id == iid).values(status=status.AUTO)
               .execution_options(synchronize_session=False))
    db.commit()
    return "labeled"


def label_phase(db, run_id: int, weight_id: int | None):
    """Label the round's targets with the freshly trained weights."""
    run = db.get(BootstrapRun, run_id)
    db.refresh(run)
    if run.status not in ACTIVE:
        return                                  # stopped meanwhile
    _drop_dataset(db, run)
    if not weight_id:
        raise BootstrapError("Training finished without a best.pt.")
    project = db.get(Project, run.project_id)
    cfg = json.loads(run.config or "{}")
    if cfg.get("mode") == "fill_missing":
        return fill_phase(db, run, project, cfg, weight_id)
    refresh_unreviewed = cfg.get("refresh_unreviewed", True)
    relabel_rejected = cfg.get("relabel_rejected", False)
    other_tools = cfg.get("relabel_other_tools", False)
    conf = cfg.get("conf", 0.4)
    valid = {c.id for c in project.classes}
    class_map = {k: v for k, v in (cfg.get("class_map") or {c.name: c.id for c in project.classes}).items()
                 if v in valid}
    targets = [(im.id, im.filename, im.status) for im in project.images
               if is_target(im, refresh_unreviewed, relabel_rejected, other_tools)]

    job = _labeling_step(db, run, f"Bootstrap r{run.round}", len(targets), weight_id)
    run.message = f"Labeling {len(targets)} image(s)…"
    db.commit()

    labeled, skipped, log, errors = [], [], [], []
    tracker = jobs.Tracker(db, run.id)
    for n, (iid, filename, seen) in enumerate(targets, 1):
        line = f"[{n}/{job.total}] {filename}"
        path = storage.image_path(project.id, filename)
        try:
            if not path.exists():
                raise inference.InferenceError("file missing")
            preds = inference.predict(f"weight:{weight_id}", str(path), project.task_type, conf,
                                      cfg.get("iou", 0.5), cfg.get("device", "auto"), db)
            # classification always returns its top class — the threshold applies here
            preds = [p for p in preds if p["confidence"] >= conf and p["class_name"] in class_map]
            kept, dropped = jobs.drop_duplicates(        # one box per object
                [jobs.shape(p["class_name"], p["kind"], p["data"], conf=p["confidence"], p=p) for p in preds],
                [], cfg.get("max_overlap", 0.7))
            preds = [k["p"] for k in kept]
            outcome = _save(db, iid, seen, preds, class_map, job_id=run.id,
                            source_model=f"weight:{weight_id}")
        except Exception as e:                  # one unreadable image must not end the round
            db.rollback()
            skipped.append(filename)
            errors.append(str(e))
            log.append(f"{line} — failed: {e}")
        else:
            if outcome == "labeled":
                labeled.append(iid)
                job.images_labeled += 1
                job.annotations_added += len(preds)
                log.append(f"{line} — {len(preds)} object(s) found"
                           + (f", {dropped} duplicate(s) skipped" if dropped else "")
                           + (" (was rejected)" if seen == "fix" else ""))
            elif outcome == "touched":
                log.append(f"{line} — labeled or reviewed by hand meanwhile, left alone")
            else:
                log.append(f"{line} — nothing detected" +
                           (" (kept the earlier prediction)" if seen != "new" else ""))
        job.processed = n
        job.skipped = json.dumps(skipped)
        job.labeled_image_ids = json.dumps(labeled)
        job.log = "\n".join(log[-300:])
        if labeled and labeled[-1] == iid:
            tracker.touched(iid, seen)
        tracker.step(n, force=n == len(targets))
        db.commit()

    if targets and len(skipped) == len(targets):
        raise BootstrapError(f"Every image failed — first error: {errors[0]}")
    _end(db, run, "done", message=f"Labeled {job.images_labeled} of {job.total} image(s) · "
                                  f"+{job.annotations_added} annotations", result=None)
    _set_result(db, run)
    db.commit()


def _holdout_report(db, project: Project, cfg: dict, weight_id: int, fill_ids: list[int], class_map: dict) -> dict:
    """Score the new model on the labeled images it did not train on: per class to fill, how many of the
    person's boxes it found (recall) and how many of its boxes were right (precision)."""
    names = {c.id: c.name for c in project.classes}
    conf, tally = cfg.get("conf", 0.4), {cid: [0, 0, 0] for cid in fill_ids}
    held = [db.get(ImageAsset, i) for i in cfg.get("holdout_ids", [])]
    held = [im for im in held if im is not None]
    for im in held:
        path = storage.image_path(project.id, im.filename)
        if not path.exists():
            continue
        preds = inference.predict(f"weight:{weight_id}", str(path), project.task_type, conf,
                                  cfg.get("iou", 0.5), cfg.get("device", "auto"), db)
        for cid in fill_ids:
            found = [{"bbox": jobs.box_of(p["kind"], p["data"]), "score": p["confidence"]} for p in preds
                     if class_map.get(p["class_name"]) == cid and p["confidence"] >= conf
                     and jobs.box_of(p["kind"], p["data"])]
            truth = [jobs.box_of(a.kind, a.data_obj) for a in im.annotations if a.class_id == cid
                     and jobs.box_of(a.kind, a.data_obj)]
            tp, fp, fn = prompts.match(found, truth)
            for i, v in enumerate((tp, fp, fn)):
                tally[cid][i] += v
    min_f1 = cfg.get("min_f1", 0.5)
    pick = cfg.get("pick_route", False)
    sam_rows = _sam_holdout(project, cfg, held, fill_ids) if pick and held else {}
    classes, approved, replace = {}, [], []
    for cid in fill_ids:
        tp, fp, fn = tally[cid]
        row = {"class_id": cid, **prompts.rate(tp, fp, fn), "holdout_objects": tp + fn}
        if pick:
            has_prompts = bool(_prompts_of(next(c for c in project.classes if c.id == cid)))
            sam = sam_rows.get(cid)
            if sam is not None:
                row["sam_f1"] = sam["f1"]
            if has_prompts and (sam is None or tp + fn == 0 or sam["f1"] >= row["f1"] or row["f1"] < min_f1):
                why = ("no held-out example to compare on" if sam is None or tp + fn == 0
                       else f"SAM 3 held-out F1 {sam['f1']} ≥ model {row['f1']}" if sam["f1"] >= row["f1"]
                       else f"model held-out F1 {row['f1']} < {min_f1}")
                row["route"], row["decision"] = "sam", f"kept SAM 3's objects ({why})"
                classes[names[cid]] = row
                continue
            row["route"] = "model"
            if has_prompts:
                replace.append(cid)
        if not held:
            row["decision"] = "added (not scored: fewer than %d labeled images)" % HOLDOUT_MIN
            approved.append(cid)
        elif tp + fn == 0:
            row["decision"] = "added (not scored: no held-out example of this class)"
            approved.append(cid)
        elif row["f1"] >= min_f1:
            if tp + fn < MIN_HOLDOUT_OBJECTS:
                row["decision"] = (f"added (scored on only {tp + fn} held-out object(s) — too few to trust; "
                                   "check this class in Review)")
                row["unverified"] = True
            else:
                row["decision"] = "added"
            approved.append(cid)
        else:
            row["decision"] = (f"not added: held-out F1 {row['f1']} < {min_f1} — label more images with this "
                               "class and run again")
        if pick and cid not in approved:
            row["route"] = "none"
        elif pick and cid in replace:
            row["decision"] += f" — replaces SAM 3's unreviewed objects (SAM held-out F1 {row.get('sam_f1')})"
        classes[names[cid]] = row
    replace = [c for c in replace if c in approved]
    shaky = [n for n, r in classes.items() if r.get("unverified") or "not scored" in r["decision"]]
    return {"evaluated": bool(held), "holdout_images": len(held), "min_f1": min_f1, "classes": classes,
            "added_classes": [names[c] for c in approved], "approved_ids": approved, "unverified_classes": shaky,
            **({"replace_ids": replace, "replaced_classes": [names[c] for c in replace]} if pick else {})}


def _sam_holdout(project: Project, cfg: dict, held: list[ImageAsset], fill_ids: list[int]) -> dict[int, dict]:
    """SAM 3 with each class's saved prompts on the held-out images — the same images the model is scored on, so the
    two are compared fairly. A class's phrases are pooled and near-copies dropped, as find-all does. → {class_id: rate}."""
    from . import sam
    phrases = {c.id: [t.strip()[:80] for t in _prompts_of(c)[:3] if isinstance(t, str) and t.strip()]
               for c in project.classes if c.id in fill_ids}
    phrases = {cid: v for cid, v in phrases.items() if v}
    if not phrases:
        return {}
    allp = sorted({p for v in phrases.values() for p in v})
    conf = cfg.get("sam_conf", 0.4)
    tally = {cid: [0, 0, 0] for cid in phrases}
    for im in held:
        path = storage.image_path(project.id, im.filename)
        if not path.exists():
            continue
        try:
            found = sam.predict_phrases(str(path), "sam3.pt", allp, conf=conf, device=cfg.get("device", "auto"))
        except sam.SamError as e:
            log.warning("SAM on held-out image %s failed: %s", im.filename, e)
            return {}                        # no fair comparison possible: every class keeps SAM's objects
        for cid, v in phrases.items():
            pool = sorted((r for ph in v for r in found.get(ph, []) if r.get("bbox")), key=lambda r: -r["score"])
            kept = []
            for r in pool:
                if all(jobs.iou(r["bbox"], k["bbox"]) < cfg.get("max_overlap", 0.7) for k in kept):
                    kept.append(r)
            truth = [jobs.box_of(a.kind, a.data_obj) for a in im.annotations if a.class_id == cid
                     and jobs.box_of(a.kind, a.data_obj)]
            for i, n in enumerate(prompts.match(kept, truth)):
                tally[cid][i] += n
    try:
        sam.release_gpu()
    except Exception:
        log.debug("SAM GPU release skipped", exc_info=True)
    return {cid: prompts.rate(*t) for cid, t in tally.items()}


def _fill_save(db, iid: int, seen: str, preds: list[dict], names: dict, class_map: dict, *, job_id,
               source_model: str, max_overlap: float, replace_ids: set | None = None) -> tuple[int, int]:
    """Add what is new to one image — nothing existing is replaced or removed, and its status stays
    (an unlabeled image becomes auto). → (boxes added, duplicates skipped); (-1, 0) if the image
    changed meanwhile."""
    if not jobs.claim_image(db, iid, seen):
        db.rollback()
        return -1, 0
    rows = db.query(Annotation).filter(Annotation.image_id == iid).all()
    removed = 0
    if replace_ids:                  # pick_route: the model took these classes over from another tool
        for a in [a for a in rows if a.class_id in replace_ids and a.source == "model"
                  and (a.origin or "") not in OWN_ORIGINS + ("bootstrap_fill",)]:
            annotations.remove(db, a, actor="job", job_id=job_id)
            rows.remove(a)
            removed += 1
    existing = [jobs.shape(names.get(a.class_id), a.kind, a.data_obj) for a in rows]
    new = [jobs.shape(names[class_map[p["class_name"]]], p["kind"], p["data"], conf=p["confidence"], p=p)
           for p in preds]
    kept, dropped = jobs.drop_duplicates(new, existing, max_overlap)
    if not kept:
        if removed:
            db.commit()
        else:
            db.rollback()
        return 0, dropped
    for k in kept:
        p = k["p"]
        annotations.add(db, iid, class_map[p["class_name"]], p["kind"], p["data"], actor="job",
                        confidence=p["confidence"], origin="bootstrap_fill", source_model=source_model, job_id=job_id)
    if seen == "new":
        db.execute(update(ImageAsset).where(ImageAsset.id == iid).values(status=status.AUTO)
                   .execution_options(synchronize_session=False))
    db.commit()
    return len(kept), dropped


def fill_phase(db, run: BootstrapRun, project: Project, cfg: dict, weight_id: int):
    """fill_missing: score the model on held-out labeled images, then add the boxes of the classes it
    is good at to every image that is not a person's — keeping what is there — and rule-check the lot."""
    class_map = {k: v for k, v in (cfg.get("class_map") or {}).items() if v in {c.id for c in project.classes}}
    fill_ids = [c for c in cfg.get("fill_classes", []) if c in {c_.id for c_ in project.classes}]
    names = {c.id: c.name for c in project.classes}
    run.message = "Scoring the model on held-out labeled images…"
    db.commit()
    report = _holdout_report(db, project, cfg, weight_id, fill_ids, class_map)
    approved = set(report.pop("approved_ids"))
    run.report = json.dumps(report)
    targets = [(im.id, im.filename, im.status) for im in fill_targets(project)]
    job = _labeling_step(db, run, f"Bootstrap r{run.round} fill", len(targets), weight_id)
    run.message = f"Adding {', '.join(report['added_classes']) or 'nothing'} to {len(targets)} image(s)…"
    db.commit()

    conf = cfg.get("conf", 0.4)
    labeled, skipped, log, errors = [], [], [], []
    tracker = jobs.Tracker(db, run.id)
    for n, (iid, filename, seen) in enumerate(targets, 1):
        line = f"[{n}/{job.total}] {filename}"
        path = storage.image_path(project.id, filename)
        added = 0
        try:
            if not path.exists():
                raise inference.InferenceError("file missing")
            preds = inference.predict(f"weight:{weight_id}", str(path), project.task_type, conf,
                                      cfg.get("iou", 0.5), cfg.get("device", "auto"), db)
            preds = [p for p in preds if p["confidence"] >= conf and class_map.get(p["class_name"]) in approved]
            added, dropped = _fill_save(db, iid, seen, preds, names, class_map, job_id=run.id,
                                        source_model=f"weight:{weight_id}", max_overlap=cfg.get("max_overlap", 0.7),
                                        replace_ids=set(report.get("replace_ids", [])))
        except Exception as e:
            db.rollback()
            skipped.append(filename)
            errors.append(str(e))
            log.append(f"{line} — failed: {e}")
        else:
            if added > 0:
                labeled.append(iid)
                job.images_labeled += 1
                job.annotations_added += added
                tracker.touched(iid, seen)
                log.append(f"{line} — {added} object(s) added" + (f", {dropped} duplicate(s) skipped" if dropped else ""))
            elif added < 0:
                log.append(f"{line} — changed by hand meanwhile, left alone")
            else:
                log.append(f"{line} — nothing to add")
        job.processed = n
        job.skipped = json.dumps(skipped)
        job.labeled_image_ids = json.dumps(labeled)
        job.log = "\n".join(log[-300:])
        tracker.step(n, force=n == len(targets))
        db.commit()
    if targets and len(skipped) == len(targets):
        raise BootstrapError(f"Every image failed — first error: {errors[0]}")

    checked = None
    if cfg.get("auto_check", True) and targets:
        run.message = "Rule-checking the filled images…"
        db.commit()
        imgs = [im for im in (db.get(ImageAsset, t[0]) for t in targets) if im is not None]
        try:
            checked = checks.check_images(db, project, imgs, actor="agent", agent=run.agent or "bootstrap",
                                          on_route=tracker.touched, job_id=run.id)
            tracker.step(len(targets), force=True)        # …and keep those statuses for a rollback
        except checks.CheckError as e:
            checked = {"skipped": str(e)}
    report.update({"images_labeled": job.images_labeled, "annotations_added": job.annotations_added,
                   "skipped": len(skipped), "check": checked})
    run.report = json.dumps(report)
    shaky = [n for n in report.get("unverified_classes", []) if n in report["added_classes"]]
    routes = {}
    for n, row in report.get("classes", {}).items():
        routes.setdefault(row.get("route"), []).append(n)
    _end(db, run, "done", message=(f"Added {job.annotations_added} object(s) to {job.images_labeled} image(s)"
                                   + (f" · model: {', '.join(routes['model'])}" if routes.get("model") else "")
                                   + (f" · SAM 3 kept: {', '.join(routes['sam'])}" if routes.get("sam") else "")
                                   + (f" · nobody good enough: {', '.join(routes['none'])}" if routes.get("none") else "")
                                   + (f" · {checked['ready']} → ready, {checked['fix']} → fix"
                                      if checked and "ready" in checked else "")
                                   + (f" · not verified (too few held-out examples): {', '.join(shaky)}" if shaky else "")))
    _set_result(db, run)
    db.commit()


def _labeling_step(db, run: BootstrapRun, name: str, total: int, weight_id: int) -> AutolabelJob:
    """The round moves on to labeling: its labeling step (an AutolabelJob row, for the Auto-label page's log)."""
    job = AutolabelJob(project_id=run.project_id, model_name=name, total=total, parent_id=run.id,
                       type="bootstrap_labeling", actor=run.actor, agent=run.agent)
    db.add(job)
    db.flush()
    run.phase, run.weight_id, run.autolabel_job_id = "labeling", weight_id, job.id
    run.target_images = run.total = total         # the scope as it is now (images may have changed since start)
    db.commit()
    return job


def _set_result(db, run: BootstrapRun):
    """What the job list (and an agent) reads about a finished round."""
    if run.status in jobs.FINISHED_OK:
        run.result = json.dumps(_done_result(run))


def fail(db, run_id: int, error: str):
    """Worker-side failure — leaves a run the user already stopped alone."""
    db.rollback()
    run = db.get(BootstrapRun, run_id)
    if run is None:
        return
    db.refresh(run)
    _drop_dataset(db, run)
    if run.status in ACTIVE:
        _end(db, run, "failed", error=error)
        db.commit()


# ── server side ──────────────────────────────────────────────────────
def _train_job(db, run: BootstrapRun) -> TrainJob | None:
    """The run's TrainJob — None if it was deleted (or its id reused by another job)."""
    job = db.get(TrainJob, run.train_job_id) if run.train_job_id else None
    return job if job and trainer.job_params(job).get("bootstrap_run") == run.id else None


def _worker_running(run: BootstrapRun, job: TrainJob | None) -> bool:
    if job is None:
        return False
    if not job.pid:                     # still building the training set, worker not started yet
        return job.status == "queued" and (_now() - run.created_at).total_seconds() < LAUNCH_GRACE
    return trainer.worker_alive(job)


def refresh(db, run: BootstrapRun) -> BootstrapRun:
    """A worker that died without saying so (killed, out of memory, container restart)
    fails its run."""
    if run.status in ACTIVE:
        job = _train_job(db, run)
        if not _worker_running(run, job):
            db.refresh(run)
            if run.status in ACTIVE:
                _end(db, run, "failed", error="The worker stopped unexpectedly — see the training log on the Train page.")
                db.commit()
    return run


def stop(db, run: BootstrapRun) -> BootstrapRun:
    job = _train_job(db, run)
    if job and run.status in ACTIVE:
        trainer.kill_worker(job)        # the same worker trains and then labels
    if run.status in ACTIVE:
        _end(db, run, "cancelled", message="Stopped.")
    db.commit()
    return run
