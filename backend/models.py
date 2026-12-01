"""The tables — one class per table (SQLAlchemy 2.0 declarative). No engine or session here: db.py has those,
migrations.py the upgrades of older databases."""
import datetime as dt
import json
import uuid

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, relationship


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
    assignments = relationship("Assignment", cascade="all, delete-orphan")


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
    annotator = Column(String, default="")      # team mode: the member who drew or last changed it ("" = main)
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
    annotator = Column(String, default="")
    actor = Column(String, default="human")      # human | agent | job | member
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


class Job(Base):
    """Every run — training, auto-label, find-all, ranking, Bootstrap, checks — is one row here: one status, one
    progress, one cancel and rollback. TrainJob, AutolabelJob and BootstrapRun below are the same table seen as
    the kind of run they are (SQLAlchemy single-table inheritance on `kind`): their extra columns are simply empty
    for the other kinds. A Bootstrap round's training and labeling steps are rows of their own with parent_id = the
    round, kept off the job list.

    status, for every kind: queued | running | done | partial | failed | cancelled | interrupted | rolled_back.
    (Databases from before this table was shared are converted on start: db.py, migration 4.)"""
    __tablename__ = "jobs"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    kind = Column(String, default="job", index=True)   # job | train | autolabel | bootstrap — which class
    type = Column(String, nullable=False, default="job")  # train | autolabel | find_all | score | bootstrap | validate | …
    status = Column(String, default="queued")
    total = Column(Integer, default=0)           # scope, fixed before the first image is processed
    processed = Column(Integer, default=0)
    params = Column(Text, default="{}")
    result = Column(Text, default="{}")
    error = Column(Text, default="")
    message = Column(Text, default="")           # the latest line for people (“Training epoch 12/40…”)
    actor = Column(String, default="human")      # human | agent
    agent = Column(String, default="")           # which agent, e.g. "claude-code"
    request_key = Column(String, default="", index=True)   # idempotency: a retried call returns this job
    cancel_requested = Column(Boolean, default=False)
    image_states = Column(Text, default="{}")    # {image_id: status before the job wrote it} — for rollback
    parent_id = Column(Integer, nullable=True, index=True)   # a Bootstrap round's own training / labeling step
    created_at = Column(DateTime, default=now)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    # auto-label, find-all, ranking (and a Bootstrap round's labeling step)
    model_name = Column(String, default="")
    images_labeled = Column(Integer, default=0)
    annotations_added = Column(Integer, default=0)
    skipped = Column(Text, default="[]")            # JSON list of filenames
    labeled_image_ids = Column(Text, default="[]")  # JSON list — images this job touched
    log = Column(Text, default="")                  # newline-joined progress lines
    # training (and a Bootstrap round's training step)
    version_id = Column(Integer, default=0)         # 0: a Bootstrap round trains on its own set
    model_arch = Column(String, default="")
    pid = Column(Integer, default=0)
    log_path = Column(String, default="")
    weights_path = Column(String, default="")
    run_key = Column(String, default="")            # its folder under data/runs (see services/trainer.run_dir)
    # Bootstrap round
    round = Column(Integer, default=0)
    phase = Column(String, default="")              # training | labeling, while running
    config = Column(Text, default="{}")             # the BootstrapRequest body
    epochs = Column(Integer, default=0)
    epoch = Column(Integer, default=0)              # last finished epoch
    train_images = Column(Integer, default=0)       # labeled images trained on (background not counted)
    target_images = Column(Integer, default=0)      # images handed to the labeling pass
    train_job_id = Column(Integer, default=0)       # its training step (a TrainJob row)
    autolabel_job_id = Column(Integer, default=0)   # its labeling step (an AutolabelJob row)
    weight_id = Column(Integer, default=0)
    report = Column(Text, default="{}")             # fill_missing: per-class held-out scores and what was added

    __mapper_args__ = {"polymorphic_on": kind, "polymorphic_identity": "job"}

    def __init__(self, **kw):
        kw.setdefault("type", self.__mapper_args__["polymorphic_identity"])
        super().__init__(**kw)

    @property
    def job_id(self) -> int:
        """The run's id in the job list — itself. (Before the tables were merged, a run had a second row.)"""
        return self.id


class TrainJob(Job):
    """A training run (train_worker.py): version_id, model_arch, pid, log_path, weights_path, run_key."""
    __mapper_args__ = {"polymorphic_identity": "train"}


class AutolabelJob(Job):
    """Auto-label, find-all and ranking runs: model_name, the counters, skipped, labeled_image_ids, log."""
    __mapper_args__ = {"polymorphic_identity": "autolabel"}

    def __init__(self, **kw):
        kw.setdefault("status", "running")
        super().__init__(**kw)


class BootstrapRun(Job):
    """One Bootstrap round (services/bootstrap.py): round, phase, config, epochs/epoch, the step ids, report."""
    __mapper_args__ = {"polymorphic_identity": "bootstrap"}

    def __init__(self, **kw):
        kw.setdefault("status", "running")
        kw.setdefault("phase", "training")
        super().__init__(**kw)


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


# ── team mode (members annotate on main through the browser) ─────────
class TeamSettings(Base):
    """One row (id=1): whether main is hosting, its certificate, and the addresses members reach it at."""
    __tablename__ = "team_settings"
    id = Column(Integer, primary_key=True)
    hosting_enabled = Column(Boolean, default=False)
    cert_pem = Column(Text, default="")
    key_pem = Column(Text, default="")
    cert_fingerprint = Column(String, default="")
    addrs = Column(Text, default="[]")
    session_secret = Column(String, default="")


class TeamMember(Base):
    """A person who annotates on main. The key itself is never stored — only its hash and last 4 characters."""
    __tablename__ = "team_members"
    id = Column(Integer, primary_key=True)
    uid = Column(String, default=new_uid, index=True)
    name = Column(String, nullable=False)
    color = Column(String, default="#FFC531")
    key_hash = Column(String, default="")
    key_hint = Column(String, default="")
    expires_at = Column(DateTime, nullable=True)
    status = Column(String, default="active")     # active | revoked
    created_at = Column(DateTime, default=now)
    last_seen_at = Column(DateTime, nullable=True)


class Assignment(Base):
    """One image handed to one member. An image has at most one open assignment (assigned / submitted /
    rejected); approved and reclaimed ones stay as the record."""
    __tablename__ = "assignments"
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False, index=True)
    image_id = Column(Integer, ForeignKey("images.id"), nullable=False, index=True)
    member_id = Column(Integer, ForeignKey("team_members.id"), nullable=False, index=True)
    state = Column(String, default="assigned")    # assigned | submitted | approved | rejected | reclaimed
    round = Column(Integer, default=1)            # goes up each time a rejected image is sent again
    note = Column(Text, default="")               # main's reason for the last rejection
    batch_no = Column(Integer, default=1)         # which Distribute run created it
    created_at = Column(DateTime, default=now)
    submitted_at = Column(DateTime, nullable=True)
    reviewed_at = Column(DateTime, nullable=True)

    member = relationship("TeamMember")


class TeamEvent(Base):
    """Team activity that belongs to no project: members added or revoked, logins, hosting switched."""
    __tablename__ = "team_events"
    id = Column(Integer, primary_key=True)
    member_id = Column(Integer, nullable=True, index=True)
    kind = Column(String, default="")
    message = Column(Text, default="")
    created_at = Column(DateTime, default=now)
