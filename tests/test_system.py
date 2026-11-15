"""Auto-shutdown signal endpoints (see watch-idle.sh) and the guard that
must refuse to arm while a training job is active."""
from backend.db import SessionLocal, TrainJob
from backend.routers.models import LEAVE_MARKER


def test_leaving_writes_marker_when_idle(client):
    LEAVE_MARKER.unlink(missing_ok=True)
    r = client.post("/api/system/leaving")
    assert r.json() == {"ok": True}
    assert LEAVE_MARKER.exists()


def test_here_clears_marker(client):
    LEAVE_MARKER.write_text("123")
    r = client.post("/api/system/here")
    assert r.json() == {"ok": True}
    assert not LEAVE_MARKER.exists()


def test_leaving_refuses_while_job_running(client):
    LEAVE_MARKER.unlink(missing_ok=True)
    pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
    vid_row = None
    db = SessionLocal()
    try:
        job = TrainJob(project_id=pid, version_id=1, model_arch="yolo11n.pt", status="running")
        db.add(job)
        db.commit()
    finally:
        db.close()

    r = client.post("/api/system/leaving")
    assert r.json()["ok"] is False
    assert not LEAVE_MARKER.exists()


def test_leaving_allowed_once_job_finishes(client):
    LEAVE_MARKER.unlink(missing_ok=True)
    pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
    db = SessionLocal()
    try:
        job = TrainJob(project_id=pid, version_id=1, model_arch="yolo11n.pt", status="done")
        db.add(job)
        db.commit()
    finally:
        db.close()

    r = client.post("/api/system/leaving")
    assert r.json() == {"ok": True}
    assert LEAVE_MARKER.exists()


def test_ui_files_are_revalidated_after_updates(client):
    """No stale JS after an upgrade — browsers must revalidate UI files."""
    for url in ("/", "/static/js/editor.js"):
        r = client.get(url)
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-cache"
    etag = client.get("/static/js/editor.js").headers["etag"]
    assert client.get("/static/js/editor.js", headers={"If-None-Match": etag}).status_code == 304


def test_the_image_list_and_the_ui_files_are_gzipped_the_rest_is_not(client):
    from conftest import make_png_bytes
    pid = client.post("/api/projects", json={"name": "P", "task_type": "detect"}).json()["id"]
    files = [("files", (f"image_number_{i}.png", make_png_bytes(20, 20, (i * 9, 3, 3)), "image/png")) for i in range(12)]
    client.post(f"/api/projects/{pid}/images", files=files)
    gz = {"Accept-Encoding": "gzip"}
    r = client.get(f"/api/projects/{pid}/images", headers=gz)
    assert r.headers.get("content-encoding") == "gzip" and len(r.json()) == 12      # decoded by the client as usual
    assert client.get("/static/js/app.js", headers=gz).headers.get("content-encoding") == "gzip"
    assert client.get(f"/api/projects/{pid}", headers=gz).headers.get("content-encoding") is None
    assert client.get("/api/system/device", headers=gz).headers.get("content-encoding") is None   # the API stays plain
