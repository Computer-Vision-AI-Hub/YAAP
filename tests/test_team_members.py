"""Team mode, step 2 (main's side): members and expiring keys, handing images out with a preview,
taking them back, the progress board, and what lands in the activity log."""
import datetime as dt

import pytest
from conftest import create_project

from backend.db import Assignment, SessionLocal, TeamMember
from backend.services.team import members as mem


def _project(client, n=10):
    pid, _, iids = create_project(client, n_images=n, size=(40, 40), color_step=9)
    return pid, iids


def _member(client, name="Ana", days=7):
    return client.post("/api/team/members", json={"name": name, "days": days}).json()


# ── members and keys ─────────────────────────────────────────────────
def test_a_key_is_shown_once_and_only_its_hash_is_kept(client):
    m = _member(client)
    key = m["key"]
    assert key.startswith("YAAP-") and len(key) == 29 and m["key_hint"] == key[-4:] and m["status"] == "active"
    listed = client.get("/api/team/members").json()
    assert "key" not in listed[0] and listed[0]["name"] == "Ana"
    with SessionLocal() as db:
        row = db.query(TeamMember).one()
        assert key not in (row.key_hash, row.key_hint) and row.key_hash == mem.key_hash(key.lower().replace("-", " "))
        assert mem.verify(db, key).id == row.id
        with pytest.raises(mem.TeamError) as e:
            mem.verify(db, "YAAP-AAAA-AAAA-AAAA-AAAA-AAAA")
        assert e.value.code == "BAD_KEY"


def test_keys_expire_and_can_be_extended_or_revoked(client):
    m = _member(client, days=3)
    exp = dt.datetime.fromisoformat(m["expires_at"])
    assert dt.timedelta(days=2, hours=23) < exp - dt.datetime.utcnow() < dt.timedelta(days=3, minutes=1)
    with SessionLocal() as db:
        row = db.query(TeamMember).one()
        row.expires_at = dt.datetime.utcnow() - dt.timedelta(minutes=1)
        db.commit()
        with pytest.raises(mem.TeamError) as e:
            mem.verify(db, m["key"])
        assert e.value.code == "KEY_EXPIRED"
    assert client.get("/api/team/members").json()[0]["status"] == "expired"
    assert client.post(f"/api/team/members/{m['id']}/extend", json={"days": 5}).json()["status"] == "active"
    with SessionLocal() as db:
        assert mem.verify(db, m["key"]).name == "Ana"
    assert client.delete(f"/api/team/members/{m['id']}").json()["status"] == "revoked"
    with SessionLocal() as db:
        with pytest.raises(mem.TeamError) as e:
            mem.verify(db, m["key"])
        assert e.value.code == "KEY_REVOKED"
    assert client.post(f"/api/team/members/{m['id']}/extend", json={"days": 5}).status_code == 409


def test_bad_names_and_days_are_refused(client):
    _member(client)
    assert client.post("/api/team/members", json={"name": "Ana"}).status_code == 409
    assert client.post("/api/team/members", json={"name": "  "}).status_code == 422
    assert client.post("/api/team/members", json={"name": "Bo", "days": 0}).status_code == 422
    assert client.post("/api/team/members", json={"name": "Bo", "days": 400}).status_code == 422


# ── distribute ───────────────────────────────────────────────────────
def test_preview_shows_the_counts_and_writes_nothing(client):
    pid, iids = _project(client, 10)
    a, b = _member(client, "Ana"), _member(client, "Bo")
    body = {"members": [{"id": a["id"], "share": 2}, {"id": b["id"], "share": 1}], "main_share": 1, "seed": 3}
    out = client.post(f"/api/projects/{pid}/team/distribute/preview", json=body).json()
    assert out["total"] == 10 and [m["count"] for m in out["members"]] == [5, 3] and out["main"] == 2
    assert "image_ids" not in out["members"][0]
    with SessionLocal() as db:
        assert db.query(Assignment).count() == 0


def test_distribute_is_repeatable_and_never_gives_one_image_to_two_people(client):
    pid, iids = _project(client, 9)
    a, b = _member(client, "Ana"), _member(client, "Bo")
    body = {"members": [{"id": a["id"]}, {"id": b["id"]}], "seed": 7}
    out = client.post(f"/api/projects/{pid}/team/distribute", json=body).json()
    assert sorted(m["count"] for m in out["members"]) == [4, 5] and out["batch"] == 1
    with SessionLocal() as db:
        rows = db.query(Assignment).all()
        assert len(rows) == 9 == len({r.image_id for r in rows})
        first = {r.image_id: r.member_id for r in rows}
    again = client.post(f"/api/projects/{pid}/team/distribute", json=body).json()     # nothing left to give
    assert again["total"] == 0 and again["already_assigned"] == 9
    client.post(f"/api/projects/{pid}/team/reclaim", json={"member_id": a["id"]})
    client.post(f"/api/projects/{pid}/team/reclaim", json={"member_id": b["id"]})
    client.post(f"/api/projects/{pid}/team/distribute", json=body)
    with SessionLocal() as db:
        second = {r.image_id: r.member_id for r in db.query(Assignment).filter_by(state="assigned")}
    assert second == first                                                             # same seed, same split


def test_distribute_by_state_in_order_and_refuses_bad_input(client):
    pid, iids = _project(client, 6)
    a = _member(client, "Ana")
    client.patch(f"/api/projects/{pid}/images/{iids[0]}", json={"status": "approved"})
    one = {"members": [{"id": a["id"]}]}
    out = client.post(f"/api/projects/{pid}/team/distribute",
                      json={**one, "image_ids": iids[:3], "strategy": "sequential"}).json()
    assert out["total"] == 2                                                           # the approved one is finished
    assert client.post(f"/api/projects/{pid}/team/distribute/preview", json={**one, "states": ["approved"]}).status_code == 422
    assert client.post(f"/api/projects/{pid}/team/distribute/preview", json={"members": []}).status_code == 422
    assert client.post(f"/api/projects/{pid}/team/distribute/preview", json={**one, "strategy": "x"}).status_code == 422
    client.delete(f"/api/team/members/{a['id']}")
    assert client.post(f"/api/projects/{pid}/team/distribute/preview", json=one).status_code == 422


# ── reclaim, revoke, progress, activity ──────────────────────────────
def test_reclaim_unlocks_and_revoke_brings_unfinished_images_back(client):
    pid, iids = _project(client, 4)
    a = _member(client, "Ana")
    client.post(f"/api/projects/{pid}/team/distribute", json={"members": [{"id": a["id"]}]})
    assert client.patch(f"/api/projects/{pid}/images/{iids[0]}", json={"status": "approved"}).status_code == 423
    assert client.post(f"/api/projects/{pid}/team/reclaim", json={"image_ids": [iids[0]]}).json() == {"reclaimed": 1}
    assert client.patch(f"/api/projects/{pid}/images/{iids[0]}", json={"status": "approved"}).status_code == 200
    assert client.post(f"/api/projects/{pid}/team/reclaim", json={}).status_code == 422
    with SessionLocal() as db:
        db.query(Assignment).filter_by(image_id=iids[1]).update({"state": "submitted"})
        db.commit()
    assert client.delete(f"/api/team/members/{a['id']}").json()["reclaimed"] == 2
    with SessionLocal() as db:
        assert {r.image_id: r.state for r in db.query(Assignment)} == {
            iids[0]: "reclaimed", iids[1]: "submitted", iids[2]: "reclaimed", iids[3]: "reclaimed"}


def test_progress_board_image_list_and_activity(client):
    pid, iids = _project(client, 6)
    a, b = _member(client, "Ana"), _member(client, "Bo")
    client.post(f"/api/projects/{pid}/team/distribute",
                json={"members": [{"id": a["id"]}, {"id": b["id"]}], "strategy": "sequential"})
    with SessionLocal() as db:
        rows = db.query(Assignment).filter_by(member_id=a["id"]).order_by(Assignment.id).all()
        rows[0].state, rows[1].state, rows[1].round = "approved", "submitted", 2
        db.commit()
    board = {m["name"]: m for m in client.get(f"/api/projects/{pid}/team/progress").json()["members"]}
    assert (board["Ana"]["assigned"], board["Ana"]["submitted"], board["Ana"]["approved"]) == (1, 1, 1)
    assert board["Ana"]["sent_back"] == 1 and board["Ana"]["reject_rate"] == 0.5 and board["Bo"]["reject_rate"] is None
    listed = {im["id"]: im.get("assigned") for im in client.get(f"/api/projects/{pid}/images").json()}
    assert listed[iids[0]] is None and listed[iids[1]]["member"] == "Ana" and listed[iids[1]]["state"] == "submitted"
    assert listed[iids[5]] == {"member": "Bo", "color": b["color"], "state": "assigned"}
    kinds = [e["kind"] for e in client.get(f"/api/projects/{pid}/activity").json()["events"]]
    assert "team.distributed" in kinds
    assert [e["kind"] for e in client.get("/api/team/events").json()] == ["member.added", "member.added"]
    st = client.get("/api/team/status").json()
    assert st["members"] == 2 and st["hosting"] is False and st["enabled"] is False
