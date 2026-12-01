"""Team mode, step 3: the members' app. Hosting switch, login with lockout, the restricted routes,
"only my own images" on every route, saving, Done / take back, and immediate revoke and expiry."""
import datetime as dt

import pytest
from conftest import make_png_bytes
from fastapi.testclient import TestClient

from backend import team_app as ta
from backend.db import Annotation, Assignment, ImageAsset, SessionLocal, TeamMember

BOX = {"x": 5, "y": 5, "w": 10, "h": 10}
H = {"X-YAAP-Team": "1"}


@pytest.fixture
def team(client, monkeypatch):
    """Main with two members (Ana: images 0-2, Bo: image 3), hosting on. → (main client, project, ids, members)."""
    monkeypatch.setenv("YAAP_TEAM", "1")
    ta._fails.clear()
    pid = client.post("/api/projects", json={"name": "P", "task_type": "detect"}).json()["id"]
    cid = client.post(f"/api/projects/{pid}/classes", json={"name": "cat"}).json()["id"]
    files = [("files", (f"{i}.png", make_png_bytes(100, 100, (i * 20, 9, 9)), "image/png")) for i in range(5)]
    iids = [c["id"] for c in client.post(f"/api/projects/{pid}/images", files=files).json()["created"]]
    ana = client.post("/api/team/members", json={"name": "Ana"}).json()
    bo = client.post("/api/team/members", json={"name": "Bo"}).json()
    client.post(f"/api/projects/{pid}/team/distribute", json={"members": [{"id": ana["id"]}], "image_ids": iids[:3]})
    client.post(f"/api/projects/{pid}/team/distribute", json={"members": [{"id": bo["id"]}], "image_ids": iids[3:4]})
    assert client.post("/api/team/hosting", json={"on": True, "addrs": ["192.168.1.20"]}).json()["hosting"] is True
    return client, pid, cid, iids, ana, bo


def _browser(key=None):
    c = TestClient(ta.team_app, base_url="https://testserver")
    if key:
        assert c.post("/team/login", json={"key": key}, headers=H).status_code == 200
    return c


def test_nothing_is_served_until_hosting_is_on_and_it_needs_team_mode(client, monkeypatch):
    assert _browser().get("/").status_code == 503
    assert client.post("/api/team/hosting", json={"on": True}).status_code == 409        # YAAP_TEAM is not set
    monkeypatch.setenv("YAAP_TEAM", "1")
    st = client.post("/api/team/hosting", json={"on": True, "addrs": ["192.168.1.20"]}).json()
    assert st["hosting"] and st["addrs"] == ["192.168.1.20"] and st["fingerprint"].count(":") == 31
    page = _browser().get("/")
    assert page.status_code == 200 and "/static/js/member.js" in page.text
    assert client.post("/api/team/hosting", json={"on": False}).json()["hosting"] is False
    assert _browser().get("/").status_code == 503
    assert client.post("/api/team/hosting", json={"on": False, "addrs": ["bad address!"]}).status_code == 422


def test_login_needs_a_valid_key_and_locks_after_ten_wrong_ones(team):
    client, pid, cid, iids, ana, bo = team
    b = _browser()
    assert b.get("/team/me").status_code == 401
    assert b.post("/team/login", json={"key": ana["key"]}).status_code == 403            # not sent by the page
    for _ in range(10):
        assert b.post("/team/login", json={"key": "YAAP-AAAA-AAAA-AAAA-AAAA-AAAA"}, headers=H).status_code == 401
    assert b.post("/team/login", json={"key": ana["key"]}, headers=H).status_code == 429
    ta._fails.clear()
    r = b.post("/team/login", json={"key": ana["key"].lower()}, headers=H)
    assert r.status_code == 200 and "httponly" in r.headers["set-cookie"].lower() and "secure" in r.headers["set-cookie"].lower()
    assert b.get("/team/me").json()["name"] == "Ana"
    kinds = [e["kind"] for e in client.get("/api/team/events").json()]
    assert kinds.count("login.failed") == 10 and "login" in kinds
    assert client.get("/api/team/members").json()[0]["online"] is True
    b.post("/team/logout", headers=H)
    assert b.get("/team/me").status_code == 401


def test_mains_own_routes_are_not_reachable_through_the_members_app(team):
    client, pid, cid, iids, ana, bo = team
    b = _browser(ana["key"])
    for path in ("/api/projects", f"/api/projects/{pid}", f"/api/projects/{pid}/images", "/api/team/members", "/mcp", "/docs"):
        assert b.get(path).status_code == 404, path
    assert b.delete(f"/api/projects/{pid}", headers=H).status_code in (404, 405)


def test_a_member_sees_only_their_own_images_on_every_route(team):
    client, pid, cid, iids, ana, bo = team
    b = _browser(ana["key"])
    assert [p["image_count"] for p in b.get("/team/projects").json()] == [3]
    assert [im["id"] for im in b.get(f"/team/projects/{pid}/images").json()] == iids[:3]
    proj = b.get(f"/team/projects/{pid}").json()
    assert proj["classes"][0]["name"] == "cat" and "settings" not in proj and "prompts" not in proj["classes"][0]
    for other in (iids[3], iids[4], 99999):                         # Bo's, nobody's, no such image
        assert b.get(f"/team/images/{other}/file").status_code == 404
        assert b.get(f"/team/images/{other}/thumb").status_code == 404
        assert b.get(f"/team/images/{other}/annotations").status_code == 404
        assert b.put(f"/team/images/{other}/annotations", json={"annotations": []}, headers=H).status_code == 404
        assert b.post(f"/team/images/{other}/done", headers=H).status_code == 404
        assert b.post(f"/team/images/{other}/undone", headers=H).status_code == 404
    assert b.get(f"/team/images/{iids[0]}/file").status_code == 200
    assert b.get("/team/projects/999").status_code == 404
    assert b.get("/team/projects/999/images").status_code == 404


def test_save_done_take_back_and_what_main_sees(team):
    client, pid, cid, iids, ana, bo = team
    b = _browser(ana["key"])
    a = iids[0]
    r = b.put(f"/team/images/{a}/annotations", json={"annotations": [{"class_id": cid, "kind": "bbox", "data": BOX}]}, headers=H)
    assert r.status_code == 200 and r.json()["status"] == "labeled"
    with SessionLocal() as db:
        ann = db.query(Annotation).filter_by(image_id=a).one()
        assert ann.annotator == "Ana" and ann.source == "manual"
    assert client.put(f"/api/projects/{pid}/images/{a}/annotations", json={"annotations": []}).status_code == 423
    out = b.post(f"/team/images/{a}/done", headers=H).json()
    assert out["status"] == "approved" and out["assigned"]["state"] == "submitted"
    main = {im["id"]: im for im in client.get(f"/api/projects/{pid}/images").json()}
    assert main[a]["status"] == "ready" and main[a]["assigned"] == {"member": "Ana", "color": ana["color"], "state": "submitted"}
    assert b.put(f"/team/images/{a}/annotations", json={"annotations": []}, headers=H).status_code == 423   # sent
    assert client.put(f"/api/projects/{pid}/images/{a}/annotations",                                         # main reviews
                      json={"annotations": [{"class_id": cid, "kind": "bbox", "data": BOX}]}).status_code == 200
    assert b.post(f"/team/images/{a}/undone", headers=H).json()["assigned"]["state"] == "assigned"
    assert b.put(f"/team/images/{a}/annotations", json={"annotations": []}, headers=H).status_code == 200
    # nothing here: Done on an image without boxes
    assert b.post(f"/team/images/{iids[1]}/done", headers=H).json()["status"] == "approved"
    with SessionLocal() as db:
        assert db.get(ImageAsset, iids[1]).status == "ready" and not db.get(ImageAsset, iids[1]).annotations
    b.post(f"/team/images/{a}/done", headers=H)
    events = [e for e in client.get(f"/api/projects/{pid}/activity").json()["events"] if e["kind"] == "team.done"]
    assert len(events) == 1 and events[0]["message"] == "Ana finished 3 image(s)" and events[0]["actor"] == "member"


def test_accepted_images_are_read_only_and_reclaimed_ones_disappear(team):
    client, pid, cid, iids, ana, bo = team
    b = _browser(ana["key"])
    with SessionLocal() as db:
        db.query(Assignment).filter_by(image_id=iids[0]).update({"state": "approved"})
        db.commit()
    assert b.get(f"/team/images/{iids[0]}/annotations").status_code == 200
    assert b.put(f"/team/images/{iids[0]}/annotations", json={"annotations": []}, headers=H).status_code == 423
    assert b.post(f"/team/images/{iids[0]}/undone", headers=H).status_code == 423
    client.post(f"/api/projects/{pid}/team/reclaim", json={"image_ids": [iids[1]]})
    assert b.get(f"/team/images/{iids[1]}/file").status_code == 404
    assert [im["id"] for im in b.get(f"/team/projects/{pid}/images").json()] == [iids[0], iids[2]]


def test_revoking_or_expiry_ends_the_session_at_once(team):
    client, pid, cid, iids, ana, bo = team
    b, b2 = _browser(ana["key"]), _browser(bo["key"])
    with SessionLocal() as db:
        db.get(TeamMember, ana["id"]).expires_at = dt.datetime.utcnow() - dt.timedelta(seconds=1)
        db.commit()
    assert b.get("/team/projects").status_code == 401
    assert _browser().post("/team/login", json={"key": ana["key"]}, headers=H).status_code == 401
    client.delete(f"/api/team/members/{bo['id']}")
    assert b2.get(f"/team/images/{iids[3]}/file").status_code == 401
    forged = _browser()
    forged.cookies.set(ta.COOKIE, f"{ana['id']}.9999999999.{'0' * 64}")
    assert forged.get("/team/me").status_code == 401


def test_oversized_and_overlong_requests_are_refused(team):
    client, pid, cid, iids, ana, bo = team
    b = _browser(ana["key"])
    many = [{"class_id": cid, "kind": "bbox", "data": BOX}] * (ta.MAX_ANNOTATIONS + 1)
    assert b.put(f"/team/images/{iids[0]}/annotations", json={"annotations": many}, headers=H).status_code == 422
    assert b.put(f"/team/images/{iids[0]}/annotations", content=b"x", headers={**H, "content-length": str(ta.MAX_BODY + 1)}).status_code == 413


# ── step 4: main's verdict goes back to the member ───────────────────
def test_reject_with_a_note_fix_resubmit_and_approve(team):
    client, pid, cid, iids, ana, bo = team
    b = _browser(ana["key"])
    a = iids[0]
    box = {"annotations": [{"class_id": cid, "kind": "bbox", "data": BOX}]}
    b.put(f"/team/images/{a}/annotations", json=box, headers=H)
    b.post(f"/team/images/{a}/done", headers=H)
    # main rejects with a note
    r = client.patch(f"/api/projects/{pid}/images/{a}", json={"status": "fix", "review_note": "the box is too small"})
    assert r.status_code == 200
    mine = {im["id"]: im for im in b.get(f"/team/projects/{pid}/images").json()}
    assert mine[a]["status"] == "fix" and mine[a]["assigned"] == {"state": "rejected", "round": 1, "note": "the box is too small"}
    assert client.put(f"/api/projects/{pid}/images/{a}/annotations", json=box).status_code == 423      # theirs again
    # the member fixes it and sends it again: round 2
    fixed = {"annotations": [{"class_id": cid, "kind": "bbox", "data": {"x": 1, "y": 1, "w": 50, "h": 50}}]}
    assert b.put(f"/team/images/{a}/annotations", json=fixed, headers=H).status_code == 200
    assert b.post(f"/team/images/{a}/done", headers=H).json()["assigned"] == {"state": "submitted", "round": 2, "note": "the box is too small"}
    # main approves: accepted, read-only for the member, and the history holds both rounds
    assert client.patch(f"/api/projects/{pid}/images/{a}", json={"status": "approved"}).json()["status"] == "approved"
    mine = {im["id"]: im for im in b.get(f"/team/projects/{pid}/images").json()}
    assert mine[a]["assigned"]["state"] == "approved"
    assert b.put(f"/team/images/{a}/annotations", json=box, headers=H).status_code == 423
    hist = client.get(f"/api/projects/{pid}/images/{a}/annotations/history").json()
    assert [h["op"] for h in hist] == ["create", "delete", "create"] and all(h["annotator"] == "Ana" for h in hist)
    board = {m["name"]: m for m in client.get(f"/api/projects/{pid}/team/progress").json()["members"]}
    assert board["Ana"]["approved"] == 1 and board["Ana"]["sent_back"] == 1 and board["Ana"]["reject_rate"] == 1.0
    kinds = [e["kind"] for e in client.get(f"/api/projects/{pid}/activity").json()["events"]]
    assert {"team.done", "team.rejected", "team.approved"} <= set(kinds)


def test_approve_all_from_one_member_leaves_the_others_alone(team):
    client, pid, cid, iids, ana, bo = team
    b, b2 = _browser(ana["key"]), _browser(bo["key"])
    for i in iids[:2]:
        b.post(f"/team/images/{i}/done", headers=H)
    b2.post(f"/team/images/{iids[3]}/done", headers=H)
    assert client.post(f"/api/projects/{pid}/team/approve-all", json={"member_id": ana["id"]}).json() == {"approved": 2}
    with SessionLocal() as db:
        assert {r.image_id: r.state for r in db.query(Assignment)} == {
            iids[0]: "approved", iids[1]: "approved", iids[2]: "assigned", iids[3]: "submitted"}
        assert db.get(ImageAsset, iids[0]).status == "approved" and db.get(ImageAsset, iids[3]).status == "ready"
    assert client.post(f"/api/projects/{pid}/team/approve-all", json={"member_id": 999}).status_code == 404


# ── step 5: SAM for members ──────────────────────────────────────────
def test_sam_prompts_run_only_on_the_members_own_images(team, monkeypatch):
    client, pid, cid, iids, ana, bo = team
    seen = []

    def fake(path, model, prompt, device, simplify):
        seen.append((model, prompt["type"], device))
        return [{"polygon": [[1, 1], [9, 1], [9, 9]], "bbox": {"x": 1, "y": 1, "w": 8, "h": 8}, "score": 0.9}] * 30
    monkeypatch.setattr(ta.sam, "predict", fake)
    b = _browser(ana["key"])
    click = {"model_name": "anything-else.pt", "prompt": {"type": "point", "points": [[5, 5]], "labels": [1]}}
    r = b.post(f"/team/images/{iids[0]}/sam", json=click, headers=H)
    assert r.status_code == 200 and len(r.json()["results"]) == 20
    assert seen == [("sam3.pt", "point", "auto")]                              # main's model and device, whatever was asked
    assert b.post(f"/team/images/{iids[3]}/sam", json=click, headers=H).status_code == 404      # Bo's image
    similar = {"prompt": {"type": "exemplar", "box": [1, 1, 9, 9]}}
    assert b.post(f"/team/images/{iids[0]}/sam", json=similar, headers=H).status_code == 422
    b.post(f"/team/images/{iids[0]}/done", headers=H)
    assert b.post(f"/team/images/{iids[0]}/sam", json=click, headers=H).status_code == 423      # already sent
    assert len(seen) == 1
    assert _browser().post(f"/team/images/{iids[0]}/sam", json=click, headers=H).status_code == 401
