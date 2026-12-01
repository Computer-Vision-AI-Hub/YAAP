"""NaN / Infinity: refused when sent, harmless when already stored — and a pretrained model that has to be downloaded is said so."""
import json

from conftest import create_project
from fastapi.testclient import TestClient

from backend.db import Project, SessionLocal

H = {"Content-Type": "application/json"}


def test_a_body_with_nan_or_infinity_is_refused_not_stored(client):
    pid, (cid,), (iid,) = create_project(client, classes=("a",), size=(100, 100))
    A = f"/api/projects/{pid}/images/{iid}/annotations"
    bodies = [
        ("PATCH", f"/api/projects/{pid}", '{"settings":{"confirm_scope_above":NaN}}'),
        ("PUT", A, '{"annotations":[{"class_id":%d,"kind":"bbox","data":{"x":NaN,"y":1,"w":5,"h":5}}]}' % cid),
        ("PUT", A, '{"annotations":[{"class_id":%d,"kind":"polygon","data":{"points":[[1,1],[Infinity,3],[5,5]]}}]}' % cid),
        ("PUT", A, '{"annotations":[{"class_id":%d,"kind":"bbox","data":{"x":1,"y":1,"w":5,"h":5},"confidence":NaN}]}' % cid),
        ("PUT", A, '{"annotations":[],"expect_ids":[NaN]}'),
        ("PATCH", f"/api/projects/{pid}/classes/{cid}", '{"min_size_px":-Infinity}'),
        ("POST", f"/api/projects/{pid}/autolabel", '{"model_name":"yolo11n.pt","conf":NaN}'),
    ]
    for method, url, body in bodies:
        r = client.request(method, url, content=body, headers=H)
        assert r.status_code == 422 and "finite" in r.json()["detail"], (method, url, r.status_code, r.text)
    assert client.get("/api/projects").status_code == 200                      # nothing was stored
    assert client.get(A).json() == []
    # a plain validation error that echoes a number is still written
    r = client.patch(f"/api/projects/{pid}/classes/{cid}", json={"min_size_px": -5})
    assert r.status_code == 422 and isinstance(r.json()["detail"], list)


def test_a_non_finite_number_already_stored_does_not_break_the_reads(client):
    pid, _, _ = create_project(client, n_images=0)
    db = SessionLocal()
    try:
        p = db.get(Project, pid)
        p.settings = '{"confirm_scope_above": NaN, "auto_accept": {"min_precision": Infinity}}'     # as an old bug left it
        db.commit()
    finally:
        db.close()
    r = client.get(f"/api/projects/{pid}")
    assert r.status_code == 200 and r.json()["settings"]["confirm_scope_above"] == 100            # back to the default
    assert r.json()["settings"]["auto_accept"]["min_precision"] == 0.98
    assert client.get("/api/projects").status_code == 200
    # and a response that does carry one is written as null, never a 500
    from backend.jsonsafe import SafeJSONResponse
    assert json.loads(SafeJSONResponse({"a": [float("nan"), 1.5, float("inf")]}).body) == {"a": [None, 1.5, None]}


def test_the_members_app_refuses_non_finite_numbers_too():
    from backend.team_app import team_app
    c = TestClient(team_app)
    r = c.put("/team/images/1/annotations", content='{"annotations":[{"x":NaN}]}', headers={**H, "X-YAAP-Team": "1"})
    assert r.status_code in (422, 503) and r.status_code != 500


def test_a_model_that_must_be_downloaded_is_announced_and_listed(client, monkeypatch, tmp_path):
    from backend.services import inference
    pid, _, _ = create_project(client, classes=("a",), n_images=1)
    monkeypatch.setattr(inference, "MODELS_DIR", tmp_path)                      # nothing downloaded here
    listed = client.get(f"/api/models?pid={pid}&task=detect").json()
    assert listed["pretrained"] and "yolo11n.pt" not in listed["downloaded"]
    (tmp_path / "yolo11n.pt").write_bytes(b"x")
    assert "yolo11n.pt" in client.get(f"/api/models?pid={pid}&task=detect").json()["downloaded"]
    (tmp_path / "yolo11n.pt").unlink()
    client.post(f"/api/projects/{pid}/autolabel", json={"model_name": "yolo11n.pt"})
    ev = [e for e in client.get(f"/api/projects/{pid}/activity").json()["events"] if e["kind"] == "model.download"]
    assert ev and "not on this computer yet" in ev[0]["message"] and "Offline?" in ev[0]["message"]


def test_a_failed_download_says_what_to_do_offline(tmp_path, monkeypatch):
    from backend.services import inference
    monkeypatch.setattr(inference, "MODELS_DIR", tmp_path)
    msg = inference._load_failure(str(tmp_path / "yolo11n-seg.pt"), RuntimeError("Download failure"))
    assert "could not be downloaded" in msg and "Weights" in msg and "data/models" in msg
    assert inference._load_failure("/somewhere/else.pt", RuntimeError("bad")).startswith("Could not load model")
