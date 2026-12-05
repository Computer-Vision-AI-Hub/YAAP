"""Deleting images and projects. A project, completely: the ORM cascade only covers images, classes and
versions — training jobs, weights, job logs and Bootstrap rounds point at the project
by project_id alone, and their files live outside the project folder."""
from __future__ import annotations

import shutil
from pathlib import Path

from ..config import MODELS_DIR, RUNS_DIR
from ..db import AutolabelJob, BootstrapRun, DatasetVersion, Event, ImageAsset, Job, ModelWeight, Project, TrainJob
from . import jobs, storage, trainer
from .team import locks


class DeleteError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def delete_images(db, project: Project, ids: list[int], *, actor: str = "human") -> dict:
    """Delete images for good: the files, the thumbnails, and (ORM cascade) annotations, their history,
    proposals, scores and team assignments. Dataset versions already built keep their own copies.
    Refused while a run that writes annotations, or a version build, is going on in the project; an image a
    team member has is skipped. → {"deleted": [ids], "skipped": [{"id", "reason"}]}"""
    busy = jobs.busy_with(db, project.id)
    if busy:
        raise DeleteError("JOB_RUNNING", busy)
    if db.query(DatasetVersion).filter_by(project_id=project.id, status="building").first():
        raise DeleteError("JOB_RUNNING", "A dataset version is being built from these images — wait for it to finish.")
    deleted, skipped = [], []
    found = {im.id: im for im in db.query(ImageAsset).filter(ImageAsset.project_id == project.id,
                                                             ImageAsset.id.in_(ids or [0]))}
    for iid in dict.fromkeys(ids):                  # keeps the order, drops repeats
        im = found.get(iid)
        if im is None:
            skipped.append({"id": iid, "reason": "not in this project"})
            continue
        held = locks.open_assignment(db, iid)
        if held is not None:
            skipped.append({"id": iid, "reason": f"assigned to {held.member.name} — reclaim it first"})
            continue
        storage.image_path(project.id, im.filename).unlink(missing_ok=True)
        storage.thumb_path(project.id, im.filename).unlink(missing_ok=True)
        db.delete(im)
        deleted.append(iid)
    if deleted:
        names = ", ".join(found[i].filename for i in deleted[:3]) + (" …" if len(deleted) > 3 else "")
        jobs.emit(db, project.id, "images.deleted", f"Deleted {len(deleted)} image(s): {names}", actor=actor,
                  data={"image_ids": deleted})
    db.commit()
    return {"deleted": deleted, "skipped": skipped}


def delete_project(db, project: Project):
    pid = project.id
    # stops a running one first (a Bootstrap round too), then removes runs/job_<id>/,
    # its log and the weight it registered
    for job in db.query(TrainJob).filter_by(project_id=pid).all():
        trainer.delete(db, job)
    for w in db.query(ModelWeight).filter_by(project_id=pid).all():   # uploaded for this project
        _remove_weight_file(db, w)
        db.delete(w)
    db.query(AutolabelJob).filter_by(project_id=pid).delete(synchronize_session=False)
    db.query(BootstrapRun).filter_by(project_id=pid).delete(synchronize_session=False)
    db.query(Job).filter_by(project_id=pid).delete(synchronize_session=False)
    db.query(Event).filter_by(project_id=pid).delete(synchronize_session=False)
    shutil.rmtree(storage.project_dir(pid), ignore_errors=True)
    db.delete(project)
    db.commit()


def _remove_weight_file(db, w: ModelWeight):
    """Only files YAAP stored itself, and only when no other weight row still uses them."""
    path = Path(w.path)
    try:
        resolved = path.resolve()
    except OSError:
        return
    ours = any(resolved.is_relative_to(d.resolve()) for d in (MODELS_DIR, RUNS_DIR))
    if ours and not db.query(ModelWeight).filter(ModelWeight.path == w.path, ModelWeight.id != w.id).first():
        path.unlink(missing_ok=True)
