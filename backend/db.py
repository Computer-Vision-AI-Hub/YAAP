"""Database layer — SQLite + SQLAlchemy 2.0."""
import datetime as dt
import json
import uuid

from sqlalchemy import (Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, String,
                        Text, create_engine, event, inspect, text)
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker

from .config import DB_PATH

# timeout: how long a write waits for another writer's lock.
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False, "timeout": 30})


@event.listens_for(engine, "connect")
def _sqlite_pragmas(dbapi_conn, _record):
    """WAL: readers (job polling, image lists) never block a writer's commit and vice versa."""
    cur = dbapi_conn.cursor()
    try:
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA synchronous=NORMAL")
        cur.execute("PRAGMA busy_timeout=30000")
    finally:
        cur.close()

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def now():
    return dt.datetime.utcnow()


def new_uid() -> str:
    return uuid.uuid4().hex


class Project(Base):
    __tablename__ = "projects"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    description = Column(Text, default="")
    task_type = Column(String, default="detect")  # detect | segment | classify
    created_at = Column(DateTime, default=now)
    # labeling rules for people and agents, shown in the editor
    guidelines = Column(Text, default="")
    # JSON overrides of services.settings.DEFAULTS
    settings = Column(Text, default="{}")

    images = relationship("ImageAsset", back_populates="project", cascade="all, delete-orphan")
    classes = relationship("LabelClass", back_populates="project", cascade="all, delete-orphan",
                           order_by="LabelClass.order_idx")
    versions = relationship("DatasetVersion", back_populates="project", cascade="all, delete-orphan")


class LabelClass(Base):
    __tablename__ = "label_classes"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    name = Column(String, nullable=False)
    color = Column(String, default="#FFC53D")
    order_idx = Column(Integer, default=0)
    # class guidelines: what counts and what doesn't; text prompts/synonyms for open-vocabulary
    # models (JSON list);
    description = Column(Text, default="")
    prompts = Column(Text, default="[]")
    min_size_px = Column(Integer, default=0)
    exemplars = Column(Text, default="[]")
    # what "right" looks like for this class, learned from human labels (services/rules.py): how many per
    # image, whether it is always inside another class. JSON object; {} = nothing learned yet
    rules = Column(Text, default="{}")

    project = relationship("Project", back_populates="classes")



def next_class_index(db, project_id: int) -> int:
    """order_idx for a new class: after the highest one"""
    from sqlalchemy import func
    top = db.query(func.max(LabelClass.order_idx)).filter(LabelClass.project_id == project_id).scalar()
    return 0 if top is None else top + 1


class ImageAsset(Base):
    __tablename__ = "images"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    filename = Column(String, nullable=False)
    width = Column(Integer, default=0)
    height = Column(Integer, default=0)
    # new | auto | labeled | ready | fix | approved   (services/status.py; an approved image with no boxes = checked empty)
    status = Column(String, default="new")
    split = Column(String, default="")              # optional manual split pin
    created_at = Column(DateTime, default=now)
    # review queue: 0..1, higher = look at this first; machine-readable reasons (JSON list,
    # services.quality.FLAGS); a short note from an agent to the reviewer; who gave the last verdict
    review_priority = Column(Float, default=0.0)
    review_flags = Column(Text, default="[]")
    review_note = Column(Text, default="")
    reviewed_by = Column(String, default="")        # human | agent | policy

    project = relationship("Project", back_populates="images")
    annotations = relationship("Annotation", back_populates="image", cascade="all, delete-orphan")
    revisions = relationship("AnnotationRevision", cascade="all, delete-orphan")
    score = relationship("ImageScore", uselist=False, cascade="all, delete-orphan")
    proposals = relationship("Proposal", cascade="all, delete-orphan")


class Annotation(Base):
    __tablename__ = "annotations"
    id = Column(Integer, primary_key=True)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=False, index=True)
    class_id = Column(Integer, ForeignKey("label_classes.id"), nullable=False)
    kind = Column(String, nullable=False)       # bbox | polygon | classification
    data = Column(Text, default="{}")           # bbox: {x,y,w,h} px  polygon: {points:[[x,y],..]}
    source = Column(String, default="manual")   # who made (or last changed) it -  manual | model | agent
    confidence = Column(Float, default=1.0)
    # which tool made a model annotation: sam | autolabel | bootstrap ("" = a person).
    origin = Column(String, default="")
    # stable identity: the row id is an implementation detail, the uid is what history, the
    # editor and agents refer to (unique — see the index below and migration 2)
    uid = Column(String, default=new_uid)
    source_model = Column(String, default="")   # e.g. "yolo26s.pt", "weight:12", "sam3.pt"
    source_agent = Column(String, default="")   # e.g. "claude-code"
    job_id = Column(Integer, nullable=True)     # jobs.id that created it
    # how many annotation_revisions rows exist for it; 0 = its original state isn't recorded
    # yet (imported, or older than history) — services.annotations writes it on the first change
    revision = Column(Integer, default=0)
    updated_at = Column(DateTime, default=now, onupdate=now)

    __table_args__ = (Index("ux_annotations_uid", "uid", unique=True),)

    image = relationship("ImageAsset", back_populates="annotations")
    label_class = relationship("LabelClass")

    @property
    def data_obj(self):
        return json.loads(self.data or "{}")


class AnnotationRevision(Base):
    """History: the state of one annotation after each change.
    Written by services.annotations only."""
    __tablename__ = "annotation_revisions"
    id = Column(Integer, primary_key=True)
    annotation_uid = Column(String, nullable=False, index=True)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=False, index=True)
    revision = Column(Integer, default=1)
    op = Column(String, nullable=False)          # create | update | delete | restore
    class_id = Column(Integer, nullable=False)
    kind = Column(String, nullable=False)
    data = Column(Text, default="{}")
    confidence = Column(Float, default=1.0)
    source = Column(String, default="manual")
    origin = Column(String, default="")
    source_model = Column(String, default="")
    source_agent = Column(String, default="")
    actor = Column(String, default="human")      # human | agent | job
    job_id = Column(Integer, nullable=True, index=True)
    created_at = Column(DateTime, default=now)


class DatasetVersion(Base):
    __tablename__ = "versions"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    name = Column(String, nullable=False)
    config = Column(Text, default="{}")
    stats = Column(Text, default="{}")
    status = Column(String, default="ready")   # building | ready | failed
    created_at = Column(DateTime, default=now)

    project = relationship("Project", back_populates="versions")


class Proposal(Base):
    """A class-less object outline from SAM's generic search — waits for a human to
    give it a class in the editor."""
    __tablename__ = "proposals"
    id = Column(Integer, primary_key=True)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=False, index=True)
    data = Column(Text, default="{}")        # {"polygon": [[x,y]..], "bbox": {x,y,w,h}} in pixels
    score = Column(Float, default=0.0)
    created_at = Column(DateTime, default=now)


class ImageScore(Base):
    """Active-learning uncertainty [0...1] from the last scoring run."""
    __tablename__ = "image_scores"
    id = Column(Integer, primary_key=True)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=False, unique=True)
    uncertainty = Column(Float, default=0.0)
    model_name = Column(String, default="")
    created_at = Column(DateTime, default=now)


class ModelWeight(Base):
    __tablename__ = "model_weights"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=True)  # null = global
    name = Column(String, nullable=False)
    arch = Column(String, default="")
    task = Column(String, default="detect")
    path = Column(String, nullable=False)
    source = Column(String, default="uploaded")  # uploaded | trained
    created_at = Column(DateTime, default=now)


class TrainJob(Base):
    __tablename__ = "train_jobs"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    version_id = Column(Integer, ForeignKey("versions.id"), nullable=False)
    model_arch = Column(String, nullable=False)
    params = Column(Text, default="{}")
    status = Column(String, default="queued")  # queued | running | done | failed | stopped
    pid = Column(Integer, default=0)
    log_path = Column(String, default="")
    weights_path = Column(String, default="")
    created_at = Column(DateTime, default=now)


class AutolabelJob(Base):
    __tablename__ = "autolabel_jobs"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    model_name = Column(String, nullable=False)
    status = Column(String, default="running")  # running | done | failed
    total = Column(Integer, default=0)
    processed = Column(Integer, default=0)
    images_labeled = Column(Integer, default=0)
    annotations_added = Column(Integer, default=0)
    skipped = Column(Text, default="[]")            # JSON list of filenames
    labeled_image_ids = Column(Text, default="[]")  # JSON list — images this job touched
    log = Column(Text, default="")                  # newline-joined progress lines
    error = Column(Text, default="")
    job_id = Column(Integer, default=0)             # its row in jobs (scope, cancel, rollback)
    created_at = Column(DateTime, default=now)


class BootstrapRun(Base):
    """One Bootstrap round -(services/bootstrap.py)."""
    __tablename__ = "bootstrap_runs"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    round = Column(Integer, default=1)
    status = Column(String, default="training")    # training | labeling | done | failed | stopped
    config = Column(Text, default="{}")             # the BootstrapRequest body
    model_arch = Column(String, default="")
    epochs = Column(Integer, default=0)
    epoch = Column(Integer, default=0)              # last finished epoch
    train_images = Column(Integer, default=0)       # labeled images trained on (background not counted)
    target_images = Column(Integer, default=0)      # images handed to the labeling pass
    train_job_id = Column(Integer, default=0)
    autolabel_job_id = Column(Integer, default=0)
    weight_id = Column(Integer, default=0)
    job_id = Column(Integer, default=0)             # its row in jobs
    message = Column(Text, default="")
    error = Column(Text, default="")
    report = Column(Text, default="{}")             # fill_missing: per-class held-out scores and what was added
    created_at = Column(DateTime, default=now)
    finished_at = Column(DateTime, nullable=True)


class Job(Base):
    """The one job list people and agents see. Auto-label, find-all and Bootstrap keep their own
    tables for their logs; each run also gets a row here (ref_table/ref_id point back), which
    carries what is common: scope, progress, cancel, and what rollback needs."""
    __tablename__ = "jobs"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    type = Column(String, nullable=False)        # autolabel | find_all | bootstrap | score | validate | …
    # queued | running | done | partial | failed | cancelled | interrupted | rolled_back
    status = Column(String, default="queued")
    total = Column(Integer, default=0)           # scope, fixed before the first image is processed
    processed = Column(Integer, default=0)
    params = Column(Text, default="{}")
    result = Column(Text, default="{}")
    error = Column(Text, default="")
    actor = Column(String, default="human")      # human | agent
    agent = Column(String, default="")           # which agent, e.g. "claude-code"
    request_key = Column(String, default="", index=True)   # idempotency: a retried call returns this job
    cancel_requested = Column(Boolean, default=False)
    image_states = Column(Text, default="{}")    # {image_id: status before the job wrote it} — for rollback
    ref_table = Column(String, default="")       # autolabel_jobs | bootstrap_runs | train_jobs
    ref_id = Column(Integer, default=0)
    created_at = Column(DateTime, default=now)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)


class Event(Base):
    """Activity feed: short structured lines about what jobs, agents and people did."""
    __tablename__ = "events"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    job_id = Column(Integer, nullable=True, index=True)
    actor = Column(String, default="human")      # human | agent | job | policy
    kind = Column(String, default="")            # e.g. job.started, job.done, review.set, annotation.rollback
    message = Column(Text, default="")
    data = Column(Text, default="{}")
    created_at = Column(DateTime, default=now)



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


MIGRATIONS = [_m1_reset_empty_predictions, _m2_annotation_uids, _m3_six_statuses]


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


def _add_missing_columns(conn):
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
                                   "column to an existing table — write a migration in db.MIGRATIONS.")
            ddl = f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col.type.compile(dialect=conn.dialect)}'
            default = _sql_default(col)
            if default is not None:
                ddl += f" DEFAULT {default}"
            conn.execute(text(ddl))


def init_db(bind=None):
    """Create missing tables, add missing columns and indexes, then run pending MIGRATIONS.
    Safe to call on every start (the server and each training worker do)."""
    with (bind or engine).begin() as conn:
        fresh = not inspect(conn).get_table_names()
        Base.metadata.create_all(conn)
        _add_missing_columns(conn)
        # create_all() only builds indexes for brand-new tables
        for table in Base.metadata.sorted_tables:
            for idx in table.indexes:
                idx.create(conn, checkfirst=True)
        done = conn.execute(text("PRAGMA user_version")).scalar()
        if not fresh:                    # a brand-new database is already in the final shape
            for step in MIGRATIONS[done:]:
                step(conn)
        if done < len(MIGRATIONS):       # (a database from a newer YAAP keeps its higher number)
            conn.execute(text(f"PRAGMA user_version = {len(MIGRATIONS)}"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
