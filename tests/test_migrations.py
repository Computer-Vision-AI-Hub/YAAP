"""Schema upgrades (backend/db.py init_db): an existing database gains new tables and
columns on startup, and MIGRATIONS run exactly once each. Every test uses its own
SQLite file, never the test suite's database."""
from sqlalchemy import create_engine, inspect, text

from backend import db as dbmod


def _engine(tmp_path, name="yaap.db"):
    return create_engine(f"sqlite:///{tmp_path / name}")


def _version(eng):
    with eng.connect() as c:
        return c.execute(text("PRAGMA user_version")).scalar()


def test_an_old_database_gains_new_tables_and_columns(tmp_path):
    eng = _engine(tmp_path)
    with eng.begin() as c:              # a database from before most columns existed
        c.execute(text("CREATE TABLE projects (id INTEGER PRIMARY KEY, name VARCHAR NOT NULL)"))
        c.execute(text("INSERT INTO projects (name) VALUES ('old')"))
    dbmod.init_db(eng)
    insp = inspect(eng)
    assert {"description", "task_type", "created_at"} <= {c["name"] for c in insp.get_columns("projects")}
    assert insp.has_table("jobs") and insp.has_table("images")
    with eng.connect() as c:
        row = c.execute(text("SELECT name, description, task_type, created_at FROM projects")).one()
    assert tuple(row) == ("old", "", "detect", None)     # plain defaults fill old rows; now() can't
    assert _version(eng) == len(dbmod.MIGRATIONS)


def test_a_new_database_needs_no_migrations(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(dbmod, "MIGRATIONS", [lambda conn: ran.append(1)])
    eng = _engine(tmp_path)
    dbmod.init_db(eng)
    assert ran == [] and _version(eng) == 1


def test_pending_migrations_run_once_in_order(tmp_path, monkeypatch):
    ran = []
    eng = _engine(tmp_path)
    monkeypatch.setattr(dbmod, "MIGRATIONS", [lambda c: ran.append("a")])
    dbmod.init_db(eng)                                    # fresh: "a" is already reflected
    monkeypatch.setattr(dbmod, "MIGRATIONS", [lambda c: ran.append("a"), lambda c: ran.append("b"),
                                              lambda c: ran.append("c")])
    dbmod.init_db(eng)
    dbmod.init_db(eng)                                    # second start: nothing left to run
    assert ran == ["b", "c"] and _version(eng) == 3


def test_a_failing_migration_changes_nothing(tmp_path, monkeypatch):
    import pytest
    eng = _engine(tmp_path)
    monkeypatch.setattr(dbmod, "MIGRATIONS", [])
    dbmod.init_db(eng)

    def broken(conn):
        conn.execute(text("UPDATE projects SET name = 'x'"))
        raise RuntimeError("boom")
    monkeypatch.setattr(dbmod, "MIGRATIONS", [broken])
    with pytest.raises(RuntimeError):
        dbmod.init_db(eng)
    assert _version(eng) == 0                             # will be retried on the next start


def test_first_migration_resets_images_left_without_predictions(tmp_path):
    eng = _engine(tmp_path)
    dbmod.init_db(eng)
    with eng.begin() as c:
        c.execute(text("INSERT INTO projects (id, name) VALUES (1, 'p')"))
        c.execute(text("INSERT INTO images (id, project_id, filename, status) VALUES "
                       "(1, 1, 'a.png', 'auto-annotated'), (2, 1, 'b.png', 'auto-annotated')"))
        c.execute(text("INSERT INTO label_classes (id, project_id, name) VALUES (1, 1, 'cat')"))
        c.execute(text("INSERT INTO annotations (image_id, class_id, kind, data) VALUES (2, 1, 'bbox', '{}')"))
        c.execute(text("PRAGMA user_version = 0"))      # as if it came from before the migration
    dbmod.init_db(eng)
    with eng.connect() as c:
        rows = dict(c.execute(text("SELECT id, status FROM images")).all())
    assert rows == {1: "new", 2: "auto"}                  # reset by migration 1, then renamed by migration 3


def test_the_six_status_migration_renames_every_old_status_and_the_jobs_memory_of_them(tmp_path):
    eng = _engine(tmp_path)
    dbmod.init_db(eng)
    old = ["unannotated", "annotated", "auto-annotated", "review", "needs_reannotation", "empty", "approved"]
    with eng.begin() as c:
        c.execute(text("INSERT INTO projects (id, name) VALUES (1, 'p')"))
        c.execute(text("INSERT INTO label_classes (id, project_id, name) VALUES (1, 1, 'cat')"))
        for i, st in enumerate(old, 1):
            c.execute(text("INSERT INTO images (id, project_id, filename, status) VALUES (:i, 1, :f, :s)"),
                      {"i": i, "f": f"{i}.png", "s": st})
            if st not in ("unannotated", "empty"):         # keep migration 1 (empty predictions) out of the way
                c.execute(text("INSERT INTO annotations (image_id, class_id, kind, data) VALUES (:i, 1, 'bbox', '{}')"),
                          {"i": i})
        c.execute(text("INSERT INTO jobs (id, project_id, type, status, image_states) VALUES "
                       "(1, 1, 'autolabel', 'done', :s)"), {"s": '{"1": "unannotated", "3": "auto-annotated", "5": "needs_reannotation"}'})
        c.execute(text("PRAGMA user_version = 2"))          # a database from before this migration
    dbmod.init_db(eng)
    with eng.connect() as c:
        rows = dict(c.execute(text("SELECT id, status FROM images")).all())
        states = c.execute(text("SELECT image_states FROM jobs WHERE id = 1")).scalar()
    assert rows == {1: "new", 2: "labeled", 3: "auto", 4: "ready", 5: "fix", 6: "approved", 7: "approved"}
    import json
    assert json.loads(states) == {"1": "new", "3": "auto", "5": "fix"}
    assert _version(eng) == len(dbmod.MIGRATIONS)


def test_runs_from_the_four_old_tables_become_one_row_each_in_jobs(tmp_path):
    """Migration 4: train_jobs, autolabel_jobs and bootstrap_runs → jobs. A run that had a jobs row keeps it
    (annotations point at that id); statuses are put in the job list's words; a Bootstrap round's two steps get
    parent_id; a training run keeps its old folder name."""
    eng = _engine(tmp_path)
    dbmod.init_db(eng)
    with eng.begin() as c:               # turn it back into a version-3 database with the old tables
        c.execute(text("PRAGMA user_version = 3"))
        c.execute(text("INSERT INTO projects (id, name, task_type) VALUES (1, 'p', 'detect')"))
        c.execute(text("ALTER TABLE jobs ADD COLUMN ref_table VARCHAR DEFAULT ''"))
        c.execute(text("ALTER TABLE jobs ADD COLUMN ref_id INTEGER DEFAULT 0"))
        c.execute(text("CREATE TABLE train_jobs (id INTEGER PRIMARY KEY, project_id INTEGER, version_id INTEGER, "
                       "model_arch VARCHAR, params TEXT, status VARCHAR, pid INTEGER, log_path VARCHAR, "
                       "weights_path VARCHAR, created_at DATETIME)"))
        c.execute(text("CREATE TABLE autolabel_jobs (id INTEGER PRIMARY KEY, project_id INTEGER, model_name VARCHAR, "
                       "status VARCHAR, total INTEGER, processed INTEGER, images_labeled INTEGER, "
                       "annotations_added INTEGER, skipped TEXT, labeled_image_ids TEXT, log TEXT, error TEXT, "
                       "job_id INTEGER, created_at DATETIME)"))
        c.execute(text("CREATE TABLE bootstrap_runs (id INTEGER PRIMARY KEY, project_id INTEGER, round INTEGER, "
                       "status VARCHAR, config TEXT, model_arch VARCHAR, epochs INTEGER, epoch INTEGER, "
                       "train_images INTEGER, target_images INTEGER, train_job_id INTEGER, autolabel_job_id INTEGER, "
                       "weight_id INTEGER, job_id INTEGER, message TEXT, error TEXT, report TEXT, created_at DATETIME, "
                       "finished_at DATETIME)"))
        c.execute(text("DELETE FROM jobs"))
        # the job list: an auto-label run (id 7, which its annotations point to) and a Bootstrap round (id 8)
        c.execute(text("INSERT INTO jobs (id, project_id, kind, type, status, total, processed, ref_table, ref_id) VALUES "
                       "(7, 1, '', 'autolabel', 'partial', 10, 6, 'autolabel_jobs', 3), "
                       "(8, 1, '', 'bootstrap', 'done', 4, 4, 'bootstrap_runs', 2)"))
        c.execute(text("INSERT INTO train_jobs VALUES (5, 1, 2, 'yolo11n.pt', '{}', 'stopped', 0, 'l', '', NULL), "
                       "(6, 1, 0, 'yolo11n.pt', '{\"bootstrap_run\": 2}', 'done', 0, '', 'w.pt', NULL)"))
        c.execute(text("INSERT INTO autolabel_jobs VALUES (3, 1, 'yolo', 'done', 10, 6, 4, 9, '[]', '[1]', 'log', '', 7, NULL), "
                       "(4, 1, 'Bootstrap r1', 'done', 4, 4, 2, 3, '[]', '[2]', 'blog', '', 0, NULL)"))
        c.execute(text("INSERT INTO bootstrap_runs VALUES (2, 1, 1, 'done', '{}', 'yolo11n.pt', 30, 30, 5, 4, 6, 4, 0, 8, "
                       "'ok', '', '{}', NULL, NULL)"))
    dbmod.init_db(eng)
    with eng.connect() as c:
        rows = {r.id: r for r in c.execute(text("SELECT * FROM jobs ORDER BY id"))}
    assert _version(eng) == len(dbmod.MIGRATIONS)
    al = rows[7]                                   # kept its id, its partial status and gained its log
    assert (al.kind, al.type, al.status, al.log, al.images_labeled) == ("autolabel", "autolabel", "partial", "log", 4)
    bs = rows[8]
    assert (bs.kind, bs.status, bs.round, bs.message) == ("bootstrap", "done", 1, "ok")
    trains = [r for r in rows.values() if r.kind == "train"]
    stopped = next(r for r in trains if r.run_key == "job_5")
    assert stopped.status == "cancelled" and stopped.version_id == 2 and stopped.parent_id is None
    step = next(r for r in trains if r.run_key == "job_6")
    assert step.parent_id == 8 and bs.train_job_id == step.id and '"bootstrap_run": 8' in step.params
    label_step = rows[bs.autolabel_job_id]
    assert label_step.kind == "autolabel" and label_step.parent_id == 8 and label_step.log == "blog"
    assert len(rows) == 5                          # 2 that existed + 2 training runs + the round's labeling step
