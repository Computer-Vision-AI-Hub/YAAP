"""What makes YAAP safe to automate (YAAP-Agent-SETUP §5): stable annotation uids,
a revision for every change, provenance decided by the server, status rules by actor,
project policy settings, class guidelines, and the unified job list with cancel and
rollback. No model is loaded: inference.predict() is monkeypatched."""
import datetime as dt

import pytest
from sqlalchemy import create_engine, inspect, text

from backend import db as dbmod
from backend.db import Annotation, AnnotationRevision, ImageAsset, Job, SessionLocal
from backend.services import annotations as ann_svc
from backend.services import jobs, status
from conftest import make_png_bytes

BOX = {"x": 5, "y": 5, "w": 10, "h": 10}


def _project(client, n_images=1, task="detect"):
    pid = client.post("/api/projects", json={"name": "P", "task_type": task}).json()["id"]
    cid = client.post(f"/api/projects/{pid}/classes", json={"name": "cat"}).json()["id"]
    files = [("files", (f"{i}.png", make_png_bytes(100, 100, (i * 20 % 255, 9, 9)), "image/png"))
             for i in range(n_images)]
    iids = [c["id"] for c in client.post(f"/api/projects/{pid}/images", files=files).json()["created"]] \
        if files else []
    return pid, cid, iids


def _put(client, pid, iid, anns, **kw):
    return client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": anns, **kw})


def _fake_predict(model_name, path, task_type, conf, iou, device, db):
    return [{"class_name": "cat", "kind": "bbox", "data": {"x": 50, "y": 50, "w": 20, "h": 20}, "confidence": 0.9}]


# ── uids and diff-save ───────────────────────────────────────────────
def test_a_save_keeps_ids_and_uids_of_annotations_that_did_not_change(client):
    pid, cid, (iid,) = _project(client)
    first = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX}]).json()["annotations"]
    assert len(first[0]["uid"]) == 32
    second = _put(client, pid, iid, [
        {"class_id": cid, "kind": "bbox", "data": BOX, "uid": first[0]["uid"]},
        {"class_id": cid, "kind": "bbox", "data": {"x": 40, "y": 40, "w": 10, "h": 10}},
    ]).json()["annotations"]
    assert (second[0]["id"], second[0]["uid"]) == (first[0]["id"], first[0]["uid"])
    assert second[1]["uid"] != first[0]["uid"]


def test_a_client_that_sends_no_uids_causes_no_churn(client):
    pid, cid, (iid,) = _project(client)
    a = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX}]).json()["annotations"][0]
    b = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX}]).json()["annotations"][0]
    assert (a["id"], a["uid"], b["revision"]) == (b["id"], b["uid"], 1)


def test_the_answer_is_in_the_order_sent(client):
    pid, cid, (iid,) = _project(client)
    b1, b2 = BOX, {"x": 60, "y": 60, "w": 10, "h": 10}
    saved = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": b1},
                                    {"class_id": cid, "kind": "bbox", "data": b2}]).json()["annotations"]
    again = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": b2, "uid": saved[1]["uid"]},
                                    {"class_id": cid, "kind": "bbox", "data": b1, "uid": saved[0]["uid"]}]).json()
    assert [a["uid"] for a in again["annotations"]] == [saved[1]["uid"], saved[0]["uid"]]


# ── revisions ────────────────────────────────────────────────────────
def test_create_update_delete_each_leave_a_revision_and_restore_brings_it_back(client, monkeypatch):
    monkeypatch.setattr(ann_svc, "COALESCE_SECONDS", 0)
    pid, cid, (iid,) = _project(client)
    a = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX}]).json()["annotations"][0]
    moved = {**BOX, "x": 30}
    _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": moved, "uid": a["uid"]}])
    _put(client, pid, iid, [])
    hist = client.get(f"/api/projects/{pid}/images/{iid}/annotations/history").json()
    assert [h["op"] for h in hist] == ["delete", "update", "create"]
    assert hist[2]["data"] == BOX and hist[1]["data"] == moved and hist[0]["actor"] == "human"

    r = client.post(f"/api/projects/{pid}/images/{iid}/annotations/restore", json={"revision_id": hist[2]["id"]})
    assert r.status_code == 200 and r.json()["status"] == "labeled"
    back = r.json()["annotations"]
    assert len(back) == 1 and back[0]["uid"] == a["uid"] and back[0]["data"] == BOX and back[0]["revision"] == 4


def test_autosaves_of_one_drag_are_one_revision(client):
    pid, cid, (iid,) = _project(client)
    a = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX}]).json()["annotations"][0]
    for x in (6, 7, 8, 9):
        _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": {**BOX, "x": x}, "uid": a["uid"]}])
    hist = client.get(f"/api/projects/{pid}/images/{iid}/annotations/history", params={"uid": a["uid"]}).json()
    assert [h["op"] for h in hist] == ["update", "create"] and hist[0]["data"]["x"] == 9


def test_an_image_can_be_put_back_to_a_moment(client, monkeypatch):
    monkeypatch.setattr(ann_svc, "COALESCE_SECONDS", 0)
    pid, cid, (iid,) = _project(client)
    a = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX}]).json()["annotations"][0]
    db = SessionLocal()
    db.query(AnnotationRevision).update({"created_at": dt.datetime(2020, 1, 1)})   # "long ago"
    db.commit(); db.close()
    _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": {**BOX, "w": 50}, "uid": a["uid"]},
                            {"class_id": cid, "kind": "bbox", "data": {"x": 70, "y": 70, "w": 9, "h": 9}}])
    r = client.post(f"/api/projects/{pid}/images/{iid}/annotations/restore", json={"at": "2021-01-01T00:00:00"})
    assert r.json()["restored"] == 1 and r.json()["removed"] == 1
    assert [x["data"] for x in r.json()["annotations"]] == [BOX]


def test_deleting_a_class_keeps_history_but_it_cannot_be_restored(client):
    pid, cid, (iid,) = _project(client)
    _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX}])
    assert client.delete(f"/api/projects/{pid}/classes/{cid}").status_code == 200
    hist = client.get(f"/api/projects/{pid}/images/{iid}/annotations/history").json()
    assert hist[0]["op"] == "delete"
    r = client.post(f"/api/projects/{pid}/images/{iid}/annotations/restore", json={"revision_id": hist[1]["id"]})
    assert r.status_code == 409


# ── provenance ───────────────────────────────────────────────────────
def test_the_browser_cannot_claim_to_be_an_agent(client):
    pid, cid, (iid,) = _project(client)
    a = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX, "source": "agent",
                                 "confidence": 0.2}]).json()["annotations"][0]
    assert (a["source"], a["confidence"], a["source_agent"]) == ("manual", 1.0, "")


def test_a_sam_shape_from_the_editor_stays_a_model_shape(client):
    pid, cid, (iid,) = _project(client)
    a = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX, "source": "model",
                                 "origin": "sam", "confidence": 0.7}]).json()["annotations"][0]
    assert (a["source"], a["origin"], a["source_model"], a["confidence"]) == ("model", "sam", "sam3.pt", 0.7)


def test_a_person_editing_a_prediction_takes_it_over_but_the_model_stays_on_record(client, monkeypatch):
    from backend.routers import models as models_router
    monkeypatch.setattr(models_router.inference, "predict", _fake_predict)
    pid, cid, (iid,) = _project(client)
    client.post(f"/api/projects/{pid}/autolabel", json={"model_name": "yolo11n.pt"})
    a = client.get(f"/api/projects/{pid}/images/{iid}/annotations").json()[0]
    assert (a["source"], a["source_model"], a["origin"]) == ("model", "yolo11n.pt", "autolabel") and a["job_id"]
    # resent untouched (as the editor's autosave does): still the model's
    same = _put(client, pid, iid, [{**a, "source": "manual"}]).json()["annotations"][0]
    assert same["source"] == "model" and same["confidence"] == 0.9
    moved = _put(client, pid, iid, [{**a, "data": {**a["data"], "x": 1}}]).json()["annotations"][0]
    assert (moved["source"], moved["source_model"], moved["confidence"]) == ("manual", "yolo11n.pt", 1.0)


# ── status rules ─────────────────────────────────────────────────────
def test_an_unknown_status_is_refused(client):
    pid, cid, (iid,) = _project(client)
    assert client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "done!"}).status_code == 422
    assert client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"}).json()["status"] == "approved"


@pytest.mark.parametrize("old,new,ok", [
    ("auto", "ready", True), ("auto", "fix", True),
    ("labeled", "ready", True), ("auto", "approved", False),
    ("approved", "fix", False), ("approved", "ready", False),
    ("auto", "labeled", False), ("ready", "auto", False),
    ("auto", "new", False),
])
def test_what_an_agent_may_do_to_a_status(old, new, ok):
    if ok:
        status.check(old, new, "agent")
    else:
        with pytest.raises(status.StatusError):
            status.check(old, new, "agent")


def test_an_agent_approves_only_where_the_project_allows_it():
    with pytest.raises(status.StatusError) as e:
        status.check("ready", "approved", "agent", settings={"agent_can_approve": False})
    assert e.value.code == "APPROVE_NOT_ALLOWED"
    status.check("ready", "approved", "agent", settings={"agent_can_approve": True})
    with pytest.raises(status.StatusError):       # even then, never over a person's approval
        status.check("approved", "ready", "agent", settings={"agent_can_approve": True})


def test_an_image_without_boxes_cannot_be_handed_over_and_jobs_only_mark_their_output(client):
    with pytest.raises(status.StatusError) as e:
        status.check("new", "ready", "agent", has_annotations=False)
    assert e.value.code == "NOTHING_TO_REVIEW"
    status.check("new", "fix", "agent", has_annotations=False)        # …but it can be sent back with a note
    with pytest.raises(status.StatusError):                            # "empty" is not a status any more
        status.check("new", "empty", "agent", has_annotations=False)
    status.check("new", "auto", "job")
    with pytest.raises(status.StatusError):
        status.check("auto", "approved", "job")
    # a person can approve an image with no boxes: "checked, nothing here"
    pid, cid, (iid,) = _project(client)
    r = client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"})
    assert r.json()["status"] == "approved"
    # …and un-approving an image without boxes makes it new again, not "labeled"
    assert client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "labeled"}).json()["status"] == "new"


# ── settings and guidelines ──────────────────────────────────────────
def test_project_settings_have_safe_defaults_and_refuse_nonsense(client):
    pid, cid, _ = _project(client, 0)
    s = client.get(f"/api/projects/{pid}").json()["settings"]
    assert s["agent_can_approve"] is False and s["agent_can_create_classes"] is False
    assert s["review_mode"] == "full_review" and s["auto_accept"]["enabled"] is False
    r = client.patch(f"/api/projects/{pid}", json={"settings": {"agent_visual_access": "off",
                                                               "auto_accept": {"audit_rate": 0.1}},
                                                   "guidelines": "Count occluded cats."})
    assert r.json()["settings"]["agent_visual_access"] == "off"
    assert r.json()["settings"]["auto_accept"] == {**s["auto_accept"], "audit_rate": 0.1}
    assert r.json()["guidelines"] == "Count occluded cats."
    for bad in ({"review_mode": "yolo"}, {"nope": 1}, {"agent_can_approve": "yes"}, {"auto_accept": {"x": 1}}):
        assert client.patch(f"/api/projects/{pid}", json={"settings": bad}).status_code == 422


def test_class_guidelines_are_stored_and_returned(client):
    pid, cid, _ = _project(client, 0)
    r = client.patch(f"/api/projects/{pid}/classes/{cid}", json={
        "description": "House cats; lions don't count.", "prompts": ["cat", " kitten ", ""], "min_size_px": 12})
    assert r.json()["description"].startswith("House cats") and r.json()["prompts"] == ["cat", "kitten"]
    c = client.get(f"/api/projects/{pid}").json()["classes"][0]
    assert (c["min_size_px"], c["exemplars"], c["name"]) == (12, [], "cat")


# ── the unified job list ─────────────────────────────────────────────
def test_an_autolabel_run_is_a_job_with_scope_and_events(client, monkeypatch):
    from backend.routers import models as models_router
    monkeypatch.setattr(models_router.inference, "predict", _fake_predict)
    pid, cid, iids = _project(client, 3)
    aj = client.post(f"/api/projects/{pid}/autolabel", json={"model_name": "yolo11n.pt"}).json()
    j = client.get(f"/api/projects/{pid}/jobs/{aj['job_id']}").json()
    assert (j["type"], j["status"], j["total"], j["processed"]) == ("autolabel", "done", 3, 3)
    assert j["result"]["images_labeled"] == 3 and j["can_rollback"] and j["actor"] == "human"
    kinds = [e["kind"] for e in client.get(f"/api/projects/{pid}/activity").json()["events"]]
    assert kinds == ["job.done", "job.started"]
    assert client.get(f"/api/projects/{pid}/jobs").json()["total"] == 1


def test_rolling_a_job_back_removes_what_it_added_and_resets_statuses(client, monkeypatch):
    from backend.routers import models as models_router
    monkeypatch.setattr(models_router.inference, "predict", _fake_predict)
    pid, cid, (i1, i2) = _project(client, 2)
    mine = _put(client, pid, i1, [{"class_id": cid, "kind": "bbox", "data": BOX}]).json()["annotations"][0]
    jid = client.post(f"/api/projects/{pid}/autolabel", json={"model_name": "yolo11n.pt"}).json()["job_id"]
    assert len(client.get(f"/api/projects/{pid}/images/{i1}/annotations").json()) == 2
    r = client.post(f"/api/projects/{pid}/jobs/{jid}/rollback").json()
    assert (r["removed"], r["restored"], r["kept_later_edits"], r["statuses_reset"]) == (2, 0, 0, 2)
    assert r["job"]["status"] == "rolled_back"
    left = client.get(f"/api/projects/{pid}/images/{i1}/annotations").json()
    assert [a["uid"] for a in left] == [mine["uid"]]
    st = {im["id"]: im["status"] for im in client.get(f"/api/projects/{pid}/images").json()}
    assert st == {i1: "labeled", i2: "new"}
    assert client.post(f"/api/projects/{pid}/jobs/{jid}/rollback").status_code == 409


def test_rollback_restores_what_replace_existing_deleted(client, monkeypatch):
    from backend.routers import models as models_router
    monkeypatch.setattr(models_router.inference, "predict", _fake_predict)
    pid, cid, (iid,) = _project(client)
    mine = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX}]).json()["annotations"][0]
    client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"})
    jid = client.post(f"/api/projects/{pid}/autolabel",
                      json={"model_name": "yolo11n.pt", "replace_existing": True}).json()["job_id"]
    now = client.get(f"/api/projects/{pid}/images/{iid}/annotations").json()
    assert len(now) == 1 and now[0]["source"] == "model"
    r = client.post(f"/api/projects/{pid}/jobs/{jid}/rollback").json()
    assert (r["removed"], r["restored"]) == (1, 1)
    back = client.get(f"/api/projects/{pid}/images/{iid}/annotations").json()
    assert [(a["uid"], a["source"], a["data"]) for a in back] == [(mine["uid"], "manual", BOX)]
    assert client.get(f"/api/projects/{pid}/images").json()[0]["status"] == "approved"


def test_replace_existing_can_spare_a_persons_annotations(client, monkeypatch):
    from backend.routers import models as models_router
    monkeypatch.setattr(models_router.inference, "predict", _fake_predict)
    pid, cid, (iid,) = _project(client)
    mine = _put(client, pid, iid, [{"class_id": cid, "kind": "bbox", "data": BOX}]).json()["annotations"][0]
    client.post(f"/api/projects/{pid}/autolabel",
                json={"model_name": "yolo11n.pt", "replace_existing": True, "replace_manual": False})
    anns = client.get(f"/api/projects/{pid}/images/{iid}/annotations").json()
    assert sorted(a["source"] for a in anns) == ["manual", "model"] and mine["uid"] in [a["uid"] for a in anns]


def test_rollback_keeps_what_a_person_changed_after_the_job(client, monkeypatch):
    from backend.routers import models as models_router
    monkeypatch.setattr(models_router.inference, "predict", _fake_predict)
    pid, cid, (i1, i2) = _project(client, 2)
    jid = client.post(f"/api/projects/{pid}/autolabel", json={"model_name": "yolo11n.pt"}).json()["job_id"]
    a = client.get(f"/api/projects/{pid}/images/{i1}/annotations").json()[0]
    _put(client, pid, i1, [{**a, "data": {**a["data"], "w": 33}}])          # a person fixes the box
    r = client.post(f"/api/projects/{pid}/jobs/{jid}/rollback").json()
    assert (r["removed"], r["kept_later_edits"]) == (1, 1)
    assert client.get(f"/api/projects/{pid}/images/{i1}/annotations").json()[0]["data"]["w"] == 33
    assert client.get(f"/api/projects/{pid}/images/{i2}/annotations").json() == []


def test_a_cancelled_job_stops_and_reports_how_far_it_got(client, monkeypatch):
    from backend.routers import models as models_router
    pid, cid, iids = _project(client, 4)
    calls = []

    def predict_then_cancel(*a):
        calls.append(1)
        if len(calls) == 2:                 # someone presses Cancel while image 2 is processed
            db = SessionLocal()
            db.query(Job).update({"cancel_requested": True})
            db.commit(); db.close()
        return _fake_predict(*a)
    monkeypatch.setattr(models_router.inference, "predict", predict_then_cancel)
    jid = client.post(f"/api/projects/{pid}/autolabel", json={"model_name": "yolo11n.pt"}).json()["job_id"]
    j = client.get(f"/api/projects/{pid}/jobs/{jid}").json()
    assert (j["status"], j["processed"], j["total"], len(calls)) == ("cancelled", 2, 4, 2)
    assert client.post(f"/api/projects/{pid}/jobs/{jid}/cancel").status_code == 409     # nothing left to cancel


def test_class_map_thresholds_and_sample(client, monkeypatch):
    from backend.routers import models as models_router

    def predict(*a):
        return [{"class_name": "tiger", "kind": "bbox", "data": BOX, "confidence": 0.9},
                {"class_name": "lion", "kind": "bbox", "data": {"x": 60, "y": 60, "w": 9, "h": 9}, "confidence": 0.9},
                {"class_name": "cat", "kind": "bbox", "data": {"x": 30, "y": 60, "w": 9, "h": 9}, "confidence": 0.5}]
    monkeypatch.setattr(models_router.inference, "predict", predict)
    pid, cid, iids = _project(client, 6)
    body = {"model_name": "yolo11n.pt", "class_map": {"tiger": "cat", "lion": None}, "class_conf": {"cat": 0.8},
            "sample": 2}
    aj = client.post(f"/api/projects/{pid}/autolabel", json=body).json()
    aj = client.get(f"/api/projects/{pid}/autolabel/{aj['id']}").json()
    assert aj["total"] == 2 and aj["annotations_added"] == 2            # one mapped tiger per sampled image
    bad = client.post(f"/api/projects/{pid}/autolabel", json={**body, "class_map": {"tiger": "dog"}})
    assert bad.status_code == 400 and "dog" in bad.json()["detail"]


def test_jobs_cut_off_by_a_restart_are_interrupted(client):
    pid, cid, _ = _project(client, 0)
    db = SessionLocal()
    j = jobs.open_job(db, pid, "autolabel", total=10)
    db.commit(); jid = j.id; db.close()
    jobs.fail_interrupted_jobs()
    assert client.get(f"/api/projects/{pid}/jobs/{jid}").json()["status"] == "interrupted"


def test_an_agent_at_work_keeps_yaap_alive(client):
    assert client.post("/api/system/leaving").json()["ok"] is True
    jobs.cancel_leave()
    jobs.agent_seen()
    assert client.post("/api/system/leaving").json() == {"ok": False, "reason": "an agent is connected"}


def test_deleting_a_project_removes_its_jobs_events_and_history(client, monkeypatch):
    from backend.routers import models as models_router
    monkeypatch.setattr(models_router.inference, "predict", _fake_predict)
    pid, cid, (iid,) = _project(client)
    client.post(f"/api/projects/{pid}/autolabel", json={"model_name": "yolo11n.pt"})
    assert client.delete(f"/api/projects/{pid}").status_code == 200
    db = SessionLocal()
    assert db.query(Job).count() == db.query(AnnotationRevision).count() == db.query(Annotation).count() == 0
    db.close()


# ── migration ────────────────────────────────────────────────────────
def test_annotations_from_before_uids_get_one_and_their_first_change_is_recorded(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'old.db'}")
    with eng.begin() as c:
        c.execute(text("CREATE TABLE projects (id INTEGER PRIMARY KEY, name VARCHAR NOT NULL)"))
        c.execute(text("CREATE TABLE images (id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL, "
                       "filename VARCHAR NOT NULL, status VARCHAR)"))
        c.execute(text("CREATE TABLE annotations (id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL, "
                       "class_id INTEGER NOT NULL, kind VARCHAR NOT NULL, data TEXT, source VARCHAR, confidence FLOAT)"))
        c.execute(text("INSERT INTO projects (name) VALUES ('old')"))
        c.execute(text("INSERT INTO images (project_id, filename, status) VALUES (1, 'a.png', 'annotated')"))
        for _ in range(3):
            c.execute(text("INSERT INTO annotations (image_id, class_id, kind, data, source, confidence) "
                           "VALUES (1, 1, 'bbox', :d, 'manual', 1.0)"), {"d": '{"x":1,"y":1,"w":2,"h":2}'})
    dbmod.init_db(eng)
    dbmod.init_db(eng)                                   # a second start changes nothing
    with eng.connect() as c:
        rows = c.execute(text("SELECT uid, revision FROM annotations")).all()
    assert len({u for u, _ in rows}) == 3 and all(len(u) == 32 and r == 0 for u, r in rows)
    assert {"jobs", "events", "annotation_revisions"} <= set(inspect(eng).get_table_names())

    from sqlalchemy.orm import sessionmaker
    db = sessionmaker(bind=eng, autoflush=False)()
    a = db.query(Annotation).first()
    ann_svc.change(db, a, actor="human", data={"x": 9, "y": 1, "w": 2, "h": 2})
    db.commit()
    ops = [(r.op, r.revision) for r in db.query(AnnotationRevision).order_by(AnnotationRevision.id)]
    assert ops == [("create", 1), ("update", 2)]         # the original state was written down first
    db.close()
