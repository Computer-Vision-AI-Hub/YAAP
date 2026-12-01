"""Database access — SQLite + SQLAlchemy 2.0: the engine, sessions, and init_db() (create / upgrade on start).
The tables are in models.py and re-exported here, so `from .db import ImageAsset, SessionLocal` keeps working;
upgrades of older databases are in migrations.py."""
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import sessionmaker

from .config import DB_PATH
from .migrations import MIGRATIONS, add_missing_columns
from .models import *  # noqa: F401,F403  (the tables, Base, now, new_uid, next_class_index)
from .models import Base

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


def init_db(bind=None):
    """Create missing tables, add missing columns and indexes, then run pending MIGRATIONS.
    Safe to call on every start (the server and each training worker do)."""
    with (bind or engine).begin() as conn:
        fresh = not inspect(conn).get_table_names()
        Base.metadata.create_all(conn)
        add_missing_columns(conn)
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
