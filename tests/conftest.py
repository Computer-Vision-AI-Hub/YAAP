"""Points the whole app at a throwaway data dir before anything else imports
it, so tests never touch the real data/ directory."""
import os
import shutil
import tempfile

_TMP_DATA_DIR = tempfile.mkdtemp(prefix="yaap-test-data-")
os.environ["YAAP_DATA_DIR"] = _TMP_DATA_DIR

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.app import app  # noqa: E402
from backend.config import PROJECTS_DIR  # noqa: E402
from backend.db import Base, engine  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_db():
    """Every test gets an empty database AND an empty projects/ dir — IDs
    restart from 1 each time (DROP+CREATE resets SQLite's rowid sequence),
    so leftover files from a previous test's project 1 would otherwise
    collide with a new test's project 1."""
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    shutil.rmtree(PROJECTS_DIR, ignore_errors=True)
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    from backend import runtime
    runtime.reset()                     # no in-memory state (tabs, shutdown, agent, logins) leaks between tests
    yield


@pytest.fixture
def client():
    return TestClient(app)


def make_png_bytes(w=64, h=48, color=(200, 60, 60)):
    """A tiny real PNG — save_upload() opens uploads with PIL, so arbitrary
    bytes won't do."""
    import io

    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return buf.getvalue()


def create_project(client, *, name="P", task="detect", classes=("cat",), n_images=1, size=(100, 100),
                   color_step=20, filename="{i}.png"):
    """A project with classes and uploaded images, made through the API. → (project id, class ids, image ids).
    color_step: each image's red channel grows by this much (0 = all images alike, which duplicate-detection
    tests rely on). filename: a format string with {i}. The classes get the order they are listed in."""
    pid = client.post("/api/projects", json={"name": name, "task_type": task}).json()["id"]
    cids = [client.post(f"/api/projects/{pid}/classes", json={"name": c}).json()["id"] for c in classes]
    iids = []
    if n_images:
        w, h = size
        files = [("files", (filename.format(i=i), make_png_bytes(w, h, ((200 + i * color_step) % 255, 9, 9) if color_step
                                                                  else (200, 60, 60)), "image/png"))
                 for i in range(n_images)]
        iids = [c["id"] for c in client.post(f"/api/projects/{pid}/images", files=files).json()["created"]]
    return pid, cids, iids


@pytest.fixture
def make_project(client):
    """create_project with the client already bound: make_project(n_images=3, task="segment") → (pid, cids, iids)."""
    return lambda **kw: create_project(client, **kw)


def put_annotations(client, pid, iid, anns, **extra):
    """The editor's save: PUT the image's whole annotation set (extra: e.g. expect_ids=[…])."""
    return client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": anns, **extra})


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TMP_DATA_DIR, ignore_errors=True)
