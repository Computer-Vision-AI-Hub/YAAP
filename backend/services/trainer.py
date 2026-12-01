"""Launch / monitor / stop ultralytics training jobs."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from ..config import BASE_DIR, MODELS_DIR, RUNS_DIR
from ..db import DatasetVersion, ModelWeight, Project, TrainJob
from . import exporter, ssh_runner


def run_key(job: TrainJob) -> str:
    """The run's folder name under data/runs (and on an SSH machine): run_<id>. Runs from before the job tables
    were merged keep their job_<old id> folders (db.py, migration 4) — run_key is stored for them."""
    return job.run_key or f"run_{job.id}"


def run_dir(job: TrainJob) -> Path:
    return RUNS_DIR / run_key(job)


def start(db, project: Project, version: DatasetVersion, req) -> TrainJob:
    from .inference import KNOWN_ALIASES, check_task, is_rtdetr_arch, resolve_weights
    check_task(req.model_arch, project.task_type, db)   # an InferenceError (a ValueError): wrong-task weights
    from .inference import announce_download
    announce_download(db, project.id, req.model_arch)
    is_rtdetr = is_rtdetr_arch(req.model_arch, db)   # check before resolve_weights loses the alias
    arch = resolve_weights(req.model_arch, db)  # 'weight:<id>' → path on disk
    if req.model_arch in KNOWN_ALIASES:         # keep the readable alias; the worker maps it to MODELS_DIR
        arch = req.model_arch
    vdir = exporter.version_dir(project.id, version.id)
    if project.task_type == "classify":
        data = str(vdir)                       # classify: dataset root folder
    else:
        data = str(vdir / "data.yaml")
        if not Path(data).exists():
            raise RuntimeError("Version has no data.yaml — regenerate the version.")

    params = {"data": data, "epochs": req.epochs, "imgsz": req.imgsz, "batch": req.batch,
              "patience": req.patience, "device": req.device, "task": project.task_type,
              "is_rtdetr": is_rtdetr, "extra": req.extra}
    if req.mode == "ssh":
        settings = ssh_runner.load_settings()
        try:
            ssh_runner.validate(settings)
        except ssh_runner.SshError as e:
            raise RuntimeError(str(e))
        params.update(mode="ssh", ssh=settings, local_data_dir=str(vdir))
    from . import jobs
    job = jobs.open_job(db, project.id, "train", total=1, params=params, cls=TrainJob, status="queued",
                        version_id=version.id, model_arch=arch)
    job.run_key = run_key(job)
    if req.mode == "ssh":      # the folder name is only known after the insert
        params["local_run_dir"] = str(run_dir(job))
        job.params = json.dumps(params)
    db.commit()
    return launch(db, job)


def launch(db, job: TrainJob) -> TrainJob:
    """Start train_worker for an already inserted job; output goes to RUNS_DIR/<run_key>.log."""
    job.run_key = run_key(job)
    log_path = RUNS_DIR / f"{job.run_key}.log"
    job.log_path = str(log_path)

    # the child inherits its own copy of the descriptor, so ours can close now
    with open(log_path, "w") as log_file:
        env, note = worker_env()
        if note:
            log_file.write(note + "\n"); log_file.flush()
        proc = subprocess.Popen(
            [sys.executable, "-m", "backend.services.train_worker", "--job", str(job.id)],
            cwd=str(BASE_DIR), stdout=log_file, stderr=subprocess.STDOUT,
            start_new_session=True, env=env,
        )
    job.pid = proc.pid
    job.status = "running"
    if job.started_at is None:
        from ..db import now
        job.started_at = now()
    db.commit()
    return job


def _writable(d: Path) -> bool:
    if d.exists():
        return os.access(d, os.W_OK) and all(os.access(f, os.W_OK) for f in d.iterdir() if f.is_file())
    return os.access(d.parent, os.W_OK)


def worker_env() -> tuple[dict, str]:
    """Environment for a training worker. ultralytics writes settings and downloads fonts (Arial.ttf,
    checked by every dataset check) into $YOLO_CONFIG_DIR/Ultralytics; if that folder was created by
    root (e.g. `docker compose exec` without `-u yaap`), training would crash with a PermissionError.
    Then use a private, writable config folder for the worker instead (fonts already there are copied)."""
    env = dict(os.environ)
    cfg = Path(env.get("YOLO_CONFIG_DIR") or MODELS_DIR)
    env.setdefault("YOLO_CONFIG_DIR", str(cfg))
    udir = cfg / "Ultralytics"
    if _writable(udir):
        return env, ""
    alt = RUNS_DIR / "ultralytics_config"
    (alt / "Ultralytics").mkdir(parents=True, exist_ok=True)
    for f in udir.glob("*.ttf") if udir.exists() else []:
        try:
            if not (alt / "Ultralytics" / f.name).exists():
                shutil.copy2(f, alt / "Ultralytics" / f.name)
        except OSError:
            pass
    env["YOLO_CONFIG_DIR"] = str(alt)
    return env, (f"[yaap] {udir} is not writable (created by root? use `docker compose exec -u yaap …`); "
                 f"this run keeps ultralytics' settings and fonts in {alt / 'Ultralytics'} instead.")


def tail(job: TrainJob, lines: int = 80) -> str:
    p = Path(job.log_path or "")
    if not p.exists():
        return ""
    content = p.read_text(errors="replace").splitlines()
    return "\n".join(content[-lines:])


_HAS_PROC = Path("/proc/self/cmdline").exists()


def is_worker(pid: int, job_id: int) -> bool | None:
    """Is `pid` this job's train_worker? After a container restart pids start over, so
    a stored pid can belong to anything — even the server. None where /proc can't tell."""
    if not _HAS_PROC:
        return None
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return (b"backend.services.train_worker" in args and b"--job" in args
            and args[args.index(b"--job") + 1:][:1] == [str(job_id).encode()])


def worker_alive(job: TrainJob) -> bool:
    pid = job.pid
    if not pid or pid <= 0:
        return False
    try:
        if os.waitpid(pid, os.WNOHANG)[0]:     # our child, finished: reap it
            return False
    except ChildProcessError:
        pass                                   # not our child (server restarted)
    known = is_worker(pid, job.id)
    if known is not None:
        return known
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def kill_worker(job: TrainJob):
    """SIGTERM the worker's process group (dataloader workers included) — only if it
    still is that worker."""
    if job.pid and job.pid > 0 and is_worker(job.pid, job.id) is not False:
        try:
            os.killpg(os.getpgid(job.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass


def _active_bootstrap(db, job: TrainJob):
    rid = job_params(job).get("bootstrap_run")
    if not rid:
        return None
    from ..db import BootstrapRun
    from . import bootstrap  # imports this module
    run = db.get(BootstrapRun, rid)
    return run if run and run.status in bootstrap.ACTIVE else None


def stop(db, job: TrainJob):
    run = _active_bootstrap(db, job)
    if run:                                    # the same worker also labels afterwards
        from . import bootstrap
        bootstrap.stop(db, run)
        return
    if job.status == "running":
        kill_worker(job)
    _ssh_call(job, "kill")
    from . import jobs
    jobs.close_job(db, job.id, "cancelled")
    db.commit()


def job_params(job: TrainJob) -> dict:
    try:
        return json.loads(job.params or "{}")
    except ValueError:
        return {}


def ssh_info(job: TrainJob) -> dict | None:
    p = job_params(job)
    return p if p.get("mode") == "ssh" else None


def _ssh_call(job: TrainJob, what: str):
    """Best-effort remote kill / folder removal; never blocks stop/delete on ssh errors."""
    p = ssh_info(job)
    if not p:
        return
    try:
        if what == "kill" and p.get("remote_pid"):
            ssh_runner.kill_remote(p["ssh"], p["remote_pid"])
        elif what == "remove" and p.get("remote_dir"):
            ssh_runner.remove_remote(p["ssh"], p["remote_dir"])
    except ssh_runner.SshError:
        pass


def refresh_status(db, job: TrainJob):
    """If the worker died without updating the DB, mark it failed."""
    if job.status == "running" and job.pid and not worker_alive(job):
        db.refresh(job)
        if job.status == "running":
            from . import jobs
            jobs.close_job(db, job.id, "failed", error="The training worker stopped without finishing.")
            db.commit()
            jobs.job_finished(db)     # a shutdown that waited for this job can go ahead
    return job


def delete(db, job: TrainJob, remote: bool = False):
    """Remove a job's DB row, its log file, AND its run folder under
    RUNS_DIR (weights, results.png, confusion_matrix.png, etc.)."""
    if job.status == "running" or _active_bootstrap(db, job):
        stop(db, job)
    if remote:
        _ssh_call(job, "remove")
    if job.log_path:
        Path(job.log_path).unlink(missing_ok=True)
    if job.weights_path:
        db.query(ModelWeight).filter(ModelWeight.path == job.weights_path).delete(synchronize_session=False)
    shutil.rmtree(run_dir(job), ignore_errors=True)
    db.delete(job)
    db.commit()
