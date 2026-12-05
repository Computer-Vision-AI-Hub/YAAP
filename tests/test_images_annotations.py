"""Image upload/list/patch/delete + annotation replace."""
from conftest import create_project, make_png_bytes


def _project(client, task_type="detect"):
    return create_project(client, task=task_type, classes=(), n_images=0)[0]


def test_upload_creates_image_with_dimensions(client):
    pid = _project(client)
    files = [("files", ("a.png", make_png_bytes(64, 48), "image/png"))]
    r = client.post(f"/api/projects/{pid}/images", files=files)
    assert r.status_code == 200
    body = r.json()
    assert len(body["created"]) == 1
    assert body["created"][0]["width"] == 64
    assert body["created"][0]["height"] == 48
    assert body["created"][0]["status"] == "new"
    assert body["skipped"] == []


def test_upload_skips_disallowed_extension(client):
    pid = _project(client)
    files = [("files", ("a.txt", b"not an image", "text/plain"))]
    r = client.post(f"/api/projects/{pid}/images", files=files).json()
    assert r["created"] == []
    assert r["skipped"] == ["a.txt"]


def test_upload_dedupes_filename_collisions(client):
    pid = _project(client)
    files = [("files", ("a.png", make_png_bytes(), "image/png"))]
    n1 = client.post(f"/api/projects/{pid}/images", files=files).json()["created"][0]["filename"]
    n2 = client.post(f"/api/projects/{pid}/images", files=files).json()["created"][0]["filename"]
    assert n1 != n2


def test_list_images_filters_by_status(client):
    pid = _project(client)
    files = [("files", ("a.png", make_png_bytes(), "image/png"))]
    iid = client.post(f"/api/projects/{pid}/images", files=files).json()["created"][0]["id"]

    assert len(client.get(f"/api/projects/{pid}/images").json()) == 1
    assert client.get(f"/api/projects/{pid}/images", params={"status": "approved"}).json() == []

    client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"})
    assert len(client.get(f"/api/projects/{pid}/images", params={"status": "approved"}).json()) == 1


def test_delete_image(client):
    pid = _project(client)
    files = [("files", ("a.png", make_png_bytes(), "image/png"))]
    iid = client.post(f"/api/projects/{pid}/images", files=files).json()["created"][0]["id"]
    assert client.delete(f"/api/projects/{pid}/images/{iid}").json() == {"ok": True}
    assert client.get(f"/api/projects/{pid}/images/{iid}/file").status_code == 404


def test_replace_annotations_sets_status_annotated(client):
    pid = _project(client)
    cid = client.post(f"/api/projects/{pid}/classes", json={"name": "cat"}).json()["id"]
    files = [("files", ("a.png", make_png_bytes(100, 100), "image/png"))]
    iid = client.post(f"/api/projects/{pid}/images", files=files).json()["created"][0]["id"]

    payload = {"annotations": [{"class_id": cid, "kind": "bbox",
                                 "data": {"x": 1, "y": 2, "w": 10, "h": 10}}]}
    r = client.put(f"/api/projects/{pid}/images/{iid}/annotations", json=payload)
    assert r.status_code == 200
    assert r.json()["status"] == "labeled"
    assert len(r.json()["annotations"]) == 1

    r = client.get(f"/api/projects/{pid}/images/{iid}/annotations")
    assert len(r.json()) == 1
    assert r.json()[0]["data"] == {"x": 1, "y": 2, "w": 10, "h": 10}


def test_replace_annotations_with_empty_list_reverts_to_unannotated(client):
    pid = _project(client)
    cid = client.post(f"/api/projects/{pid}/classes", json={"name": "cat"}).json()["id"]
    files = [("files", ("a.png", make_png_bytes(), "image/png"))]
    iid = client.post(f"/api/projects/{pid}/images", files=files).json()["created"][0]["id"]

    payload = {"annotations": [{"class_id": cid, "kind": "bbox", "data": {"x": 0, "y": 0, "w": 5, "h": 5}}]}
    client.put(f"/api/projects/{pid}/images/{iid}/annotations", json=payload)

    r = client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": []})
    assert r.json()["status"] == "new"


def test_replace_annotations_rejects_unknown_class(client):
    pid = _project(client)
    files = [("files", ("a.png", make_png_bytes(), "image/png"))]
    iid = client.post(f"/api/projects/{pid}/images", files=files).json()["created"][0]["id"]

    # a box of a class deleted meanwhile is dropped, the rest is saved (one stale box used to block every save)
    cid = client.post(f"/api/projects/{pid}/classes", json={"name": "car"}).json()["id"]
    box = {"x": 1, "y": 1, "w": 5, "h": 5}
    payload = {"annotations": [{"class_id": 999, "kind": "bbox", "data": box},
                               {"class_id": cid, "kind": "bbox", "data": box}]}
    r = client.put(f"/api/projects/{pid}/images/{iid}/annotations", json=payload)
    assert r.status_code == 200 and r.json()["dropped_unknown_class"] == 1
    assert [a["class_id"] for a in r.json()["annotations"]] == [cid]


def test_fixing_a_rejected_image_clears_the_reviewers_note(client, make_project):
    pid, cids, iids = make_project()
    iid, cid = iids[0], cids[0]
    box = {"class_id": cid, "kind": "bbox", "data": {"x": 1, "y": 1, "w": 10, "h": 10}}
    client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": [box]})
    client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "fix", "review_note": "box too wide"})
    r = client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": [box]})
    assert r.json()["status"] == "labeled" and r.json()["review_note"] == ""
    im = next(i for i in client.get(f"/api/projects/{pid}/images").json() if i["id"] == iid)
    assert im["review_note"] == ""


def test_delete_many_images_removes_files_annotations_and_history(client):
    from backend.db import Annotation, AnnotationRevision, ImageAsset, SessionLocal
    from backend.services import storage
    pid, (cid,), iids = create_project(client, n_images=3)
    client.put(f"/api/projects/{pid}/images/{iids[0]}/annotations",
               json={"annotations": [{"class_id": cid, "kind": "bbox", "data": {"x": 1, "y": 1, "w": 5, "h": 5}}]})
    with SessionLocal() as db:
        names = {i: db.get(ImageAsset, i).filename for i in iids}
    r = client.post(f"/api/projects/{pid}/images/delete", json={"ids": iids[:2]})
    assert r.status_code == 200
    assert r.json() == {"deleted": iids[:2], "skipped": []}
    assert [im["id"] for im in client.get(f"/api/projects/{pid}/images").json()] == [iids[2]]
    for i in iids[:2]:
        assert not storage.image_path(pid, names[i]).exists() and not storage.thumb_path(pid, names[i]).exists()
    assert storage.image_path(pid, names[iids[2]]).exists()
    with SessionLocal() as db:
        assert db.query(Annotation).filter(Annotation.image_id == iids[0]).count() == 0
        assert db.query(AnnotationRevision).filter(AnnotationRevision.image_id == iids[0]).count() == 0
    acts = client.get(f"/api/projects/{pid}/activity").json()
    assert any("Deleted 2 image" in (e.get("message") or "") for e in (acts if isinstance(acts, list) else acts.get("events", [])))


def test_delete_many_ignores_other_projects_images_and_unknown_ids(client):
    pa, _, (a,) = create_project(client, n_images=1)
    pb, _, (b,) = create_project(client, name="Q", n_images=1)
    r = client.post(f"/api/projects/{pa}/images/delete", json={"ids": [a, b, 99999]}).json()
    assert r["deleted"] == [a]
    assert {s["id"] for s in r["skipped"]} == {b, 99999}
    assert len(client.get(f"/api/projects/{pb}/images").json()) == 1      # untouched


def test_delete_many_skips_an_image_a_team_member_has(client):
    from backend.db import Assignment, SessionLocal, TeamMember
    pid, _, (a, b) = create_project(client, n_images=2)
    with SessionLocal() as db:
        m = TeamMember(name="Ana"); db.add(m); db.flush()
        db.add(Assignment(project_id=pid, image_id=a, member_id=m.id, state="assigned")); db.commit()
    r = client.post(f"/api/projects/{pid}/images/delete", json={"ids": [a, b]}).json()
    assert r["deleted"] == [b]
    assert r["skipped"] == [{"id": a, "reason": "assigned to Ana — reclaim it first"}]


def test_delete_is_refused_while_a_labeling_job_runs_on_the_project(client):
    from backend.db import SessionLocal
    from backend.services import jobs
    pid, _, (a,) = create_project(client, n_images=1)
    with SessionLocal() as db:
        jobs.open_job(db, pid, "autolabel", total=1); db.commit()
    assert client.post(f"/api/projects/{pid}/images/delete", json={"ids": [a]}).status_code == 409
    assert client.delete(f"/api/projects/{pid}/images/{a}").status_code == 409
    assert len(client.get(f"/api/projects/{pid}/images").json()) == 1


def test_delete_many_needs_at_least_one_id(client):
    pid, _, _ = create_project(client, n_images=1)
    assert client.post(f"/api/projects/{pid}/images/delete", json={"ids": []}).status_code == 422
