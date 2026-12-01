"""Team mode, step 1: an image assigned to a member is locked for everyone else (main, jobs,
agents), a member may only save or hand over, and their name stays on what they drew."""
import pytest
from conftest import create_project, put_annotations

from backend.db import Annotation, Assignment, ImageAsset, SessionLocal, TeamMember
from backend.services import annotations as ann_svc
from backend.services import jobs, status
from backend.services.team import locks

BOX = {"x": 5, "y": 5, "w": 10, "h": 10}


def _project(client, n=2):
    pid, (cid,), iids = create_project(client, n_images=n)
    return pid, cid, iids


def _assign(pid, iid, state="assigned", name="Ana"):
    with SessionLocal() as db:
        m = db.query(TeamMember).filter_by(name=name).first() or TeamMember(name=name)
        db.add(m); db.flush()
        a = Assignment(project_id=pid, image_id=iid, member_id=m.id, state=state)
        db.add(a); db.commit()
        return a.id


_put = put_annotations


def test_main_cannot_edit_or_restatus_or_delete_an_assigned_image(client):
    pid, cid, (a, b) = _project(client)
    _assign(pid, a)
    r = _put(client, pid, a, [{"class_id": cid, "kind": "bbox", "data": BOX}])
    assert r.status_code == 423 and "Ana" in r.json()["detail"]
    assert client.patch(f"/api/projects/{pid}/images/{a}", json={"status": "approved"}).status_code == 423
    assert client.delete(f"/api/projects/{pid}/images/{a}").status_code == 423
    assert _put(client, pid, b, [{"class_id": cid, "kind": "bbox", "data": BOX}]).status_code == 200   # others are free


@pytest.mark.parametrize("state,locked", [("assigned", True), ("rejected", True), ("submitted", False),
                                          ("approved", False), ("reclaimed", False)])
def test_only_assigned_and_rejected_lock_the_image(client, state, locked):
    pid, cid, (a, _) = _project(client)
    _assign(pid, a, state)
    r = _put(client, pid, a, [{"class_id": cid, "kind": "bbox", "data": BOX}])
    assert r.status_code == (423 if locked else 200)


def test_jobs_and_agents_cannot_touch_an_assigned_image(client):
    pid, cid, (a, b) = _project(client)
    _assign(pid, a)
    with SessionLocal() as db:
        assert jobs.claim_image(db, a, "new") is False and jobs.claim_image(db, b, "new") is True
        with pytest.raises(ann_svc.AnnotationError) as e:
            ann_svc.add(db, a, cid, "bbox", BOX, actor="job")
        assert e.value.code == "IMAGE_ASSIGNED"
        with pytest.raises(status.StatusError) as e:
            status.set_status(db.get(ImageAsset, a), "ready", "agent")
        assert e.value.code == "IMAGE_ASSIGNED"
        assert locks.locked_ids(db, [a, b]) == {a}


def test_a_member_saves_and_hands_over_with_their_name_on_the_labels(client):
    pid, cid, (a, _) = _project(client)
    _assign(pid, a)
    with SessionLocal() as db:
        im = db.get(ImageAsset, a)
        item = type("A", (), {"class_id": cid, "kind": "bbox", "data": BOX, "uid": None})()
        ann_svc.save_set(db, im, [item], actor="member", annotator="Ana")
        db.flush(); db.expire(im, ["annotations"])
        assert status.set_status(im, "labeled", "member") == "labeled"
        assert status.set_status(im, "ready", "member") == "ready" and im.reviewed_by in ("", None)
        db.commit()
        ann = db.query(Annotation).filter_by(image_id=a).one()
        assert ann.annotator == "Ana" and ann.source == "manual"
        hist = ann_svc.history(db, a)
        assert hist[0].actor == "member" and hist[0].annotator == "Ana"


def test_a_member_may_hand_over_an_empty_image_but_nothing_else(client):
    pid, cid, (a, b) = _project(client)
    with SessionLocal() as db:
        im = db.get(ImageAsset, a)
        assert status.set_status(im, "ready", "member") == "ready"          # nothing here
        for bad in ("approved", "fix", "new", "auto"):
            with pytest.raises(status.StatusError):
                status.set_status(im, bad, "member")
        done = db.get(ImageAsset, b)
        done.status = "approved"
        with pytest.raises(status.StatusError):
            status.set_status(done, "labeled", "member")


def test_mains_own_edit_clears_the_members_name(client):
    pid, cid, (a, _) = _project(client)
    with SessionLocal() as db:
        ann = ann_svc.add(db, a, cid, "bbox", BOX, actor="member", annotator="Ana")
        db.commit()
        ann_svc.change(db, ann, actor="human", data={"x": 1, "y": 1, "w": 9, "h": 9})
        db.commit()
        assert ann.annotator == ""


def test_deleting_an_image_or_project_takes_its_assignments_along(client):
    pid, cid, (a, b) = _project(client)
    _assign(pid, a, "approved"); _assign(pid, b)
    assert client.delete(f"/api/projects/{pid}/images/{a}").status_code == 200
    assert client.delete(f"/api/projects/{pid}").status_code == 200
    with SessionLocal() as db:
        assert db.query(Assignment).count() == 0
