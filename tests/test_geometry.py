"""Every stored shape lies inside its image, has an area, does not cross itself and is the project's kind."""
import io
import zipfile

import pytest
from conftest import create_project, make_png_bytes

from backend.services import geometry

W = H = 100


def _put(client, pid, iid, cid, kind, data, **extra):
    return client.put(f"/api/projects/{pid}/images/{iid}/annotations",
                      json={"annotations": [{"class_id": cid, "kind": kind, "data": data, **extra}]})


def _one(client, task):
    pid, (cid,), (iid,) = create_project(client, task=task, size=(W, H))
    return pid, cid, iid


def test_a_box_is_clipped_to_the_image_and_one_outside_is_refused(client):
    pid, cid, iid = _one(client, "detect")
    r = _put(client, pid, iid, cid, "bbox", {"x": 80, "y": -10, "w": 50, "h": 40})
    assert r.status_code == 200 and r.json()["annotations"][0]["data"] == {"x": 80.0, "y": 0.0, "w": 20.0, "h": 30.0}
    for bad in ({"x": 150, "y": 10, "w": 20, "h": 20}, {"x": -30, "y": 10, "w": 20, "h": 20}, {"x": 10, "y": 10, "w": 1e9, "h": 0}):
        assert _put(client, pid, iid, cid, "bbox", bad).status_code == 422
    assert _put(client, pid, iid, cid, "bbox", {"x": -1e9, "y": -1e9, "w": 3e9, "h": 3e9}).json()["annotations"][0]["data"] \
        == {"x": 0.0, "y": 0.0, "w": 100.0, "h": 100.0}


def test_the_kind_follows_the_project(client):
    pid, cid, iid = _one(client, "detect")
    r = _put(client, pid, iid, cid, "polygon", {"points": [[10, 10], [60, 20], [30, 70]]})
    assert r.status_code == 200 and r.json()["annotations"][0]["kind"] == "bbox"
    assert r.json()["annotations"][0]["data"] == {"x": 10.0, "y": 10.0, "w": 50.0, "h": 60.0}
    pid, cid, iid = _one(client, "segment")
    r = _put(client, pid, iid, cid, "bbox", {"x": 10, "y": 20, "w": 30, "h": 40})
    a = r.json()["annotations"][0]
    assert a["kind"] == "polygon" and a["data"]["points"] == [[10, 20], [40, 20], [40, 60], [10, 60]]


def test_bad_outlines_are_refused(client):
    pid, cid, iid = _one(client, "segment")
    for pts, why in (([[10, 10], [50, 50], [90, 90]], "no area"),                       # on a line
                     ([[10, 10], [60, 60], [60, 10], [10, 60]], "crosses itself"),       # bow-tie
                     ([[200, 200], [300, 200], [300, 300]], "outside"),
                     ([[10, 10], [10, 10], [50, 50]], "at least 3")):
        r = _put(client, pid, iid, cid, "polygon", {"points": pts})
        assert r.status_code == 422 and why in r.json()["detail"], (pts, r.text)
    ok = _put(client, pid, iid, cid, "polygon", {"points": [[10, 10], [60, 10], [60, 60], [10, 60], [10, 10]]})
    assert ok.status_code == 200 and len(ok.json()["annotations"][0]["data"]["points"]) == 4     # closing vertex dropped
    clipped = _put(client, pid, iid, cid, "polygon", {"points": [[80, 80], [140, 80], [140, 140], [80, 140]]})
    assert clipped.json()["annotations"][0]["data"]["points"] == [[80, 80], [100, 80], [100, 100], [80, 100]]


def test_geometry_unit():
    assert geometry.crosses([[0, 0], [10, 10], [10, 0], [0, 10]]) and not geometry.crosses([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert not geometry.crosses([[0, 0], [10, 0], [10, 10], [5, 3], [0, 10]])           # concave, simple
    assert geometry.normalize("classification", {}, 10, 10, "detect") == ("classification", {})
    with pytest.raises(geometry.GeometryError):
        geometry.normalize("bbox", {"x": 5, "y": 5, "w": 0, "h": 4}, 10, 10, "detect")


def test_splits_and_confidence_are_validated(client):
    pid, cid, iid = _one(client, "detect")
    for s in ("foo", "Train", "valid"):
        assert client.patch(f"/api/projects/{pid}/images/{iid}", json={"split": s}).status_code == 422
    for s in ("train", "val", "test", ""):
        assert client.patch(f"/api/projects/{pid}/images/{iid}", json={"split": s}).status_code == 200
    assert _put(client, pid, iid, cid, "bbox", {"x": 1, "y": 1, "w": 5, "h": 5}, confidence=5).status_code == 422


def test_import_skips_and_reports_unusable_outlines(client):
    lines = ("0 0.1 0.1 0.5 0.1 0.5 0.5\n"                      # odd count: 6 numbers is a triangle -> fine
             "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1\n"                  # odd count (7) -> reported
             "0 0.1 0.1 0.3 0.3 0.5 0.5\n"                      # on a line
             "0 0.1 0.1 0.6 0.6 0.6 0.1 0.1 0.6\n"              # bow-tie
             "0 0.1 0.1 0.5 0.1 0.5 0.5 0.1 0.5 0.1 0.1\n")     # closing vertex repeated -> kept, 4 points
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("data.yaml", "names: ['a']\n")
        zf.writestr("train/images/x.png", make_png_bytes(100, 100)); zf.writestr("train/labels/x.txt", lines)
    pid = client.post("/api/projects", json={"name": "S", "task_type": "segment"}).json()["id"]
    r = client.post(f"/api/projects/{pid}/import", files={"file": ("d.zip", buf.getvalue(), "application/zip")}).json()
    assert r["label_lines_skipped"] == 3, r
    iid = client.get(f"/api/projects/{pid}/images").json()[0]["id"]
    kept = client.get(f"/api/projects/{pid}/images/{iid}/annotations").json()
    assert sorted(len(a["data"]["points"]) for a in kept) == [3, 4]


def test_an_old_bad_shape_does_not_block_saving_the_others(client):
    from backend.db import Annotation, SessionLocal
    pid, cid, iid = _one(client, "segment")
    bow = [[10, 10], [60, 60], [60, 10], [10, 60]]
    db = SessionLocal()
    try:
        import json as _j
        db.add(Annotation(image_id=iid, class_id=cid, kind="polygon", data=_j.dumps({"points": bow}), uid="old1"))
        db.commit()
    finally:
        db.close()
    cur = client.get(f"/api/projects/{pid}/images/{iid}/annotations").json()
    keep = [{"class_id": cid, "kind": "polygon", "data": cur[0]["data"], "uid": cur[0]["uid"]},
            {"class_id": cid, "kind": "bbox", "data": {"x": 1, "y": 1, "w": 5, "h": 5}}]
    r = client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": keep})
    assert r.status_code == 200 and len(r.json()["annotations"]) == 2
