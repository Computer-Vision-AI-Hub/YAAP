"""Upgrading a database made by an older YAAP. db.init_db() runs on every start: it creates missing tables, adds
missing columns (add_missing_columns, with their plain defaults), then runs the MIGRATIONS this database has not
had yet — PRAGMA user_version counts them. A migration is for what adding a column can't do: renaming values,
moving rows. Append new ones at the end; never reorder or remove one."""
from sqlalchemy import inspect, text

from .models import Base


def _m1_reset_empty_predictions(conn):
    """Reset images that were auto-annotated but have no annotations."""
    conn.execute(text("UPDATE images SET status = 'unannotated' WHERE status = 'auto-annotated' "
                      "AND NOT EXISTS (SELECT 1 FROM annotations a WHERE a.image_id = images.id)"))


def _m2_annotation_uids(conn):
    """Annotations from before stable identities get one (new rows get theirs on insert)."""
    conn.execute(text("UPDATE annotations SET uid = lower(hex(randomblob(16))) WHERE uid IS NULL OR uid = ''"))
    conn.execute(text("UPDATE annotations SET revision = 0 WHERE revision IS NULL"))


def _m3_six_statuses(conn):
    """The seven old image statuses become six clearer ones: unannotated → new, auto-annotated → auto,
    annotated → labeled, review → ready, needs_reannotation → fix, empty → approved (no boxes = checked empty).
    A job's record of each image's earlier status (used by rollback) is renamed too."""
    import json
    names = (("unannotated", "new"), ("auto-annotated", "auto"), ("annotated", "labeled"), ("review", "ready"),
             ("needs_reannotation", "fix"), ("empty", "approved"))
    for old, new in names:
        conn.execute(text("UPDATE images SET status = :new WHERE status = :old"), {"old": old, "new": new})
    mapping = dict(names)
    rows = conn.execute(text("SELECT id, image_states FROM jobs WHERE image_states IS NOT NULL "
                             "AND image_states != '' AND image_states != '{}'")).fetchall()
    for jid, states in rows:
        try:
            data = json.loads(states)
        except ValueError:
            continue
        if isinstance(data, dict):
            fixed = {k: mapping.get(v, v) for k, v in data.items()}
            conn.execute(text("UPDATE jobs SET image_states = :s WHERE id = :id"), {"s": json.dumps(fixed), "id": jid})


def _m4_one_job_table(conn):
    """Training, auto-label and Bootstrap runs had tables of their own (train_jobs, autolabel_jobs, bootstrap_runs)
    next to the job list, and the two were kept in step by hand. Every run becomes its one row in jobs: a run that
    already had a jobs row keeps that row (and its id, which annotations and their history point to); one that had
    none gets a new row. Statuses are put into the job list's words (stopped → cancelled; a Bootstrap round's
    training / labeling → running, with the step in `phase`). The old tables are left in place, unused, as a backup.
    A training run keeps its folder under data/runs (run_key = job_<its old id>)."""
    import json
    insp = inspect(conn)
    have = set(insp.get_table_names())

    def rows(table):
        if table not in have:
            return []
        return [dict(r._mapping) for r in conn.execute(text(f"SELECT * FROM {table} ORDER BY id"))]

    def linked(table, old_id):
        return conn.execute(text("SELECT id, status FROM jobs WHERE ref_table = :t AND ref_id = :i ORDER BY id LIMIT 1"),
                            {"t": table, "i": old_id}).first() if "ref_table" in {c["name"] for c in insp.get_columns("jobs")} else None

    # a raw INSERT gets none of the model's Python-side defaults: spell them out
    blank = {"kind": "job", "type": "job", "status": "done", "total": 0, "processed": 0, "params": "{}", "result": "{}",
             "error": "", "message": "", "actor": "human", "agent": "", "request_key": "", "cancel_requested": 0,
             "image_states": "{}", "model_name": "", "images_labeled": 0, "annotations_added": 0, "skipped": "[]",
             "labeled_image_ids": "[]", "log": "", "version_id": 0, "model_arch": "", "pid": 0, "log_path": "",
             "weights_path": "", "run_key": "", "round": 0, "phase": "", "config": "{}", "epochs": 0, "epoch": 0,
             "train_images": 0, "target_images": 0, "train_job_id": 0, "autolabel_job_id": 0, "weight_id": 0,
             "report": "{}"}

    def put(job_row, values):
        """Update the run's jobs row, or insert one. → its id."""
        if job_row is None:
            values = {**blank, **values}
        cols = ", ".join(values)
        if job_row is not None:
            conn.execute(text(f"UPDATE jobs SET {', '.join(f'{k} = :{k}' for k in values)} WHERE id = :_id"),
                         {**values, "_id": job_row[0]})
            return job_row[0]
        conn.execute(text(f"INSERT INTO jobs ({cols}) VALUES ({', '.join(':' + k for k in values)})"), values)
        return conn.execute(text("SELECT max(id) FROM jobs")).scalar()

    def job_status(own: str, linked_row, mapping: dict) -> str:
        if linked_row is not None and linked_row[1] in ("partial", "rolled_back", "interrupted"):
            return linked_row[1]              # the job list knew more (a partial run, a rollback): keep it
        return mapping.get(own, own)

    train_map, al_map, bs_map = {}, {}, {}
    for r in rows("train_jobs"):
        st = job_status(r["status"], linked("train_jobs", r["id"]), {"stopped": "cancelled", "running": "interrupted",
                                                                     "queued": "interrupted"})
        train_map[r["id"]] = put(linked("train_jobs", r["id"]), {
            "project_id": r["project_id"], "kind": "train", "type": "train", "status": st, "total": 1,
            "processed": 1 if st == "done" else 0, "params": r["params"] or "{}", "created_at": r["created_at"],
            "version_id": r["version_id"] or 0, "model_arch": r["model_arch"] or "", "pid": r["pid"] or 0,
            "log_path": r["log_path"] or "", "weights_path": r["weights_path"] or "", "run_key": f"job_{r['id']}"})
    owned = {r["autolabel_job_id"] for r in rows("bootstrap_runs") if r.get("autolabel_job_id")}
    for r in rows("autolabel_jobs"):
        row = conn.execute(text("SELECT id, status FROM jobs WHERE id = :i"), {"i": r["job_id"]}).first() \
            if r.get("job_id") else linked("autolabel_jobs", r["id"])
        if row is not None and r["id"] in owned:
            row = None                        # a Bootstrap labeling step shared its round's jobs row: give it its own
        values = {"project_id": r["project_id"], "kind": "autolabel", "status": job_status(r["status"], row, {}),
                  "total": r["total"] or 0, "processed": r["processed"] or 0, "error": r["error"] or "",
                  "created_at": r["created_at"], "model_name": r["model_name"] or "",
                  "images_labeled": r["images_labeled"] or 0, "annotations_added": r["annotations_added"] or 0,
                  "skipped": r["skipped"] or "[]", "labeled_image_ids": r["labeled_image_ids"] or "[]", "log": r["log"] or ""}
        if row is None:                       # what kind of run, from the name it was given
            name = r["model_name"] or ""
            values["type"] = ("bootstrap_labeling" if r["id"] in owned else "score" if name.startswith("uncertainty")
                              else "find_proposals" if name.endswith("generic objects")
                              else "find_all" if name.startswith("sam") else "autolabel")
            values["started_at"] = r["created_at"]
        al_map[r["id"]] = put(row, values)
    for r in rows("bootstrap_runs"):
        row = conn.execute(text("SELECT id, status FROM jobs WHERE id = :i"), {"i": r["job_id"]}).first() \
            if r.get("job_id") else linked("bootstrap_runs", r["id"])
        phase = r["status"] if r["status"] in ("training", "labeling") else ""
        st = job_status(r["status"], row, {"training": "running", "labeling": "running", "stopped": "cancelled"})
        values = {"project_id": r["project_id"], "kind": "bootstrap", "status": st, "created_at": r["created_at"],
                  "finished_at": r.get("finished_at"), "error": r["error"] or "", "message": r["message"] or "",
                  "round": r["round"] or 0, "phase": phase, "config": r["config"] or "{}",
                  "model_arch": r["model_arch"] or "", "epochs": r["epochs"] or 0, "epoch": r["epoch"] or 0,
                  "train_images": r["train_images"] or 0, "target_images": r["target_images"] or 0,
                  "train_job_id": train_map.get(r["train_job_id"], 0), "autolabel_job_id": al_map.get(r["autolabel_job_id"], 0),
                  "weight_id": r["weight_id"] or 0, "report": r.get("report") or "{}"}
        if row is None:
            step = next((a for a in rows("autolabel_jobs") if a["id"] == r["autolabel_job_id"]), None)
            values.update(type="bootstrap", started_at=r["created_at"], total=r["target_images"] or 0,
                          processed=(step["processed"] or 0) if step else 0)
        bs_map[r["id"]] = put(row, values)
        for child in (values["train_job_id"], values["autolabel_job_id"]):
            if child:
                conn.execute(text("UPDATE jobs SET parent_id = :p WHERE id = :c"), {"p": bs_map[r["id"]], "c": child})
    # a training step's params name its round by the old id
    for old, new in train_map.items():
        p = conn.execute(text("SELECT params FROM jobs WHERE id = :i"), {"i": new}).scalar()
        try:
            d = json.loads(p or "{}")
        except ValueError:
            continue
        if d.get("bootstrap_run") in bs_map:
            d["bootstrap_run"] = bs_map[d["bootstrap_run"]]
            conn.execute(text("UPDATE jobs SET params = :p WHERE id = :i"), {"p": json.dumps(d), "i": new})
    conn.execute(text("UPDATE jobs SET kind = 'job' WHERE kind IS NULL OR kind = ''"))
    conn.execute(text("UPDATE jobs SET status = 'cancelled' WHERE status = 'stopped'"))


MIGRATIONS = [_m1_reset_empty_predictions, _m2_annotation_uids, _m3_six_statuses, _m4_one_job_table]


def _sql_default(col) -> str | None:
    """A column's plain default as an SQL literal.
      Computed defaults (e.g. now()) can't be expressed: those rows get NULL."""
    d = col.default
    if d is None or not d.is_scalar:
        return None
    v = d.arg
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    return None


def add_missing_columns(conn):
    insp = inspect(conn)
    for table in Base.metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        have = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in have:
                continue
            if col.primary_key or col.unique:
                raise RuntimeError(f"{table.name}.{col.name}: SQLite can't add a primary-key or unique "
                                   "column to an existing table — write a migration in migrations.MIGRATIONS.")
            ddl = f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col.type.compile(dialect=conn.dialect)}'
            default = _sql_default(col)
            if default is not None:
                ddl += f" DEFAULT {default}"
            conn.execute(text(ddl))
