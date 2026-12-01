"""The agent surface (backend/mcp): what an agent can read, what it may write, and what it
can't do at all. Tools are called directly (they need no MCP SDK); the last tests speak
real MCP over HTTP to /mcp and are skipped when the SDK isn't installed."""
import json

import pytest
from conftest import create_project, make_png_bytes

from backend.mcp import tools as T
from backend.services import jobs

BOX = {"x": 5, "y": 5, "w": 10, "h": 10}


@pytest.fixture(autouse=True)
def _inline_jobs(monkeypatch):
    monkeypatch.setattr(jobs, "spawn", lambda fn, *a: fn(*a))      # background work runs at once


def _fake_predict(model_name, path, task_type, conf, iou, device, db):
    return [{"class_name": "car", "kind": "bbox", "data": {"x": 50, "y": 50, "w": 20, "h": 20}, "confidence": 0.9},
            {"class_name": "truck", "kind": "bbox", "data": {"x": 10, "y": 70, "w": 20, "h": 20}, "confidence": 0.45}]


def _project(client, n_images=2, name="P"):
    pid, (cid,), iids = create_project(client, name=name, classes=("vehicle",), n_images=n_images)
    return pid, cid, iids


def _labelled(client, monkeypatch, n=2):
    from backend.services import inference
    monkeypatch.setattr(inference, "predict", _fake_predict)
    pid, cid, iids = _project(client, n)
    r = T.start_autolabel(pid, "yolo11n.pt", class_map={"car": "vehicle", "truck": "vehicle"})
    assert r["ok"], r
    return pid, cid, iids, r["data"]["job_id"]


# ── the contract ─────────────────────────────────────────────────────
def test_destructive_and_path_taking_tools_do_not_exist():
    names = set(T.TOOLS)
    for absent in ("delete_project", "delete_image", "delete_class", "reorder_classes", "create_class",
                   "upload_weights", "start_training", "rename_class"):
        assert absent not in names
    import inspect
    for name, fn in T.TOOLS.items():
        params = inspect.signature(inspect.unwrap(fn)).parameters
        assert not [p for p in params if "path" in p or "file" in p or p == "dir"], name
        assert name == "list_projects" or "project_id" in params, name       # no implicit project


def test_every_answer_has_the_same_envelope(client):
    pid, cid, iids = _project(client)
    ok = T.get_project(pid)
    assert set(ok) == {"ok", "data", "next_cursor", "warnings"} and ok["ok"] is True
    assert "no description" in ok["warnings"][0]
    bad = T.get_project(999)
    assert bad == {"ok": False, "error": {"code": "PROJECT_NOT_FOUND", "message": "No project 999.",
                                          "hint": "Call list_projects for valid ids."}}
    assert T.get_image(pid, "x")["error"]["code"] in ("IMAGE_NOT_IN_PROJECT", "INTERNAL")


def test_ids_from_another_project_are_refused(client):
    p1, c1, i1 = _project(client, 1, "A")
    p2, c2, i2 = _project(client, 1, "B")
    assert T.get_image(p1, i2[0])["error"]["code"] == "IMAGE_NOT_IN_PROJECT"
    assert T.get_annotations(p1, [i1[0], i2[0]])["error"]["code"] == "IMAGE_NOT_IN_PROJECT"
    assert T.set_image_review(p1, [i2[0]], status="ready")["error"]["code"] == "IMAGE_NOT_IN_PROJECT"
    r = T.update_annotations(p1, i1[0], [{"op": "add", "class_id": c2, "kind": "bbox", "data": BOX}])
    assert r["error"]["code"] == "CLASS_NOT_IN_PROJECT"
    assert T.render_class_crops(p1, c2)["error"]["code"] == "CLASS_NOT_IN_PROJECT"
    assert T.start_autolabel(p1, "yolo11n.pt", image_ids=i2)["error"]["code"] == "IMAGE_NOT_IN_PROJECT"


def test_lists_carry_summaries_not_geometry_and_page(client, monkeypatch):
    pid, cid, iids, _ = _labelled(client, monkeypatch, 3)
    page = T.list_images(pid, limit=2)
    assert page["data"]["total"] == 3 and len(page["data"]["images"]) == 2 and page["next_cursor"] == 2
    assert "data" not in page["data"]["images"][0] and "annotation_list" not in page["data"]["images"][0]
    assert T.list_images(pid, limit=2, cursor=2)["next_cursor"] is None
    assert T.list_images(pid, status="nope")["error"]["code"] == "BAD_STATUS"
    one = T.get_image(pid, iids[0])["data"]
    assert one["annotation_list"][0]["data"] and one["annotation_list"][0]["source_model"] == "yolo11n.pt"


# ── auto-label through an agent ──────────────────────────────────────
def test_an_agent_job_maps_classes_and_is_recorded_as_the_agents(client, monkeypatch):
    pid, cid, iids, jid = _labelled(client, monkeypatch)
    j = T.get_job(pid, jid)["data"]
    assert (j["status"], j["actor"], j["agent"], j["total"], j["processed"]) == ("done", "agent", "mcp-agent", 2, 2)
    anns = T.get_annotations(pid, iids)["data"][str(iids[0])]
    assert {a["class"] for a in anns} == {"vehicle"} and all(a["source"] == "model" and a["job_id"] == jid for a in anns)
    assert T.get_project(pid)["data"]["classes"] == [c for c in T.get_project(pid)["data"]["classes"] if c["name"] == "vehicle"]
    assert T.list_images(pid, status="auto")["data"]["total"] == 2


def test_an_agent_job_never_creates_classes(client, monkeypatch):
    from backend.services import inference
    monkeypatch.setattr(inference, "predict", _fake_predict)
    pid, cid, iids = _project(client)
    r = T.start_autolabel(pid, "yolo11n.pt")                       # no class_map: car/truck aren't project classes
    assert r["ok"] and T.get_job(pid, r["data"]["job_id"])["data"]["result"]["annotations_added"] == 0
    assert [c["name"] for c in T.get_project(pid)["data"]["classes"]] == ["vehicle"]
    assert T.start_autolabel(pid, "yolo11n.pt", class_map={"car": "dog"})["error"]["code"] == "CLASS_NOT_IN_PROJECT"


def test_a_large_run_needs_its_scope_confirmed(client, monkeypatch):
    from backend.services import inference
    monkeypatch.setattr(inference, "predict", _fake_predict)
    pid, cid, iids = _project(client, 4)
    client.patch(f"/api/projects/{pid}", json={"settings": {"confirm_scope_above": 2}})
    r = T.start_autolabel(pid, "yolo11n.pt", class_map={"car": "vehicle"})
    assert r["error"]["code"] == "SCOPE_CONFIRMATION_REQUIRED" and r["error"]["scope"] == 4
    assert T.list_jobs(pid)["data"] == []                          # nothing ran
    assert T.start_autolabel(pid, "yolo11n.pt", class_map={"car": "vehicle"}, confirm_scope=3)["ok"] is False
    assert T.start_autolabel(pid, "yolo11n.pt", class_map={"car": "vehicle"}, confirm_scope=4)["ok"] is True
    client.patch(f"/api/projects/{pid}", json={"settings": {"max_images_per_agent_job": 1}})
    r = T.start_autolabel(pid, "yolo11n.pt", statuses=["auto"], confirm_scope=4)
    assert r["error"]["code"] == "SCOPE_TOO_LARGE"


def test_a_sample_run_and_a_retried_call(client, monkeypatch):
    from backend.services import inference
    monkeypatch.setattr(inference, "predict", _fake_predict)
    pid, cid, iids = _project(client, 6)
    a = T.start_autolabel(pid, "yolo11n.pt", class_map={"car": "vehicle"}, sample=2, request_key="k1")
    assert a["data"]["scope"] == 2
    b = T.start_autolabel(pid, "yolo11n.pt", class_map={"car": "vehicle"}, sample=2, request_key="k1")
    assert b["data"]["job_id"] == a["data"]["job_id"] and b["data"]["status"] == "already started"
    assert len(T.list_jobs(pid)["data"]) == 1


def test_by_default_only_unlabeled_images_are_touched(client, monkeypatch):
    from backend.services import inference
    monkeypatch.setattr(inference, "predict", _fake_predict)
    pid, cid, (i1, i2) = _project(client)
    client.put(f"/api/projects/{pid}/images/{i1}/annotations",
               json={"annotations": [{"class_id": cid, "kind": "bbox", "data": BOX}]})
    r = T.start_autolabel(pid, "yolo11n.pt", class_map={"car": "vehicle"})
    assert r["data"]["scope"] == 1
    assert [a["source"] for a in T.get_annotations(pid, [i1])["data"][str(i1)]] == ["manual"]
    client.patch(f"/api/projects/{pid}/images/{i1}", json={"status": "approved"})
    r = T.start_autolabel(pid, "yolo11n.pt", statuses=["approved"], replace_existing=True)
    assert r["error"]["code"] == "APPROVED_PROTECTED"


def test_an_agent_rolls_back_its_own_job_but_not_a_persons(client, monkeypatch):
    pid, cid, iids, jid = _labelled(client, monkeypatch)
    r = T.rollback_job(pid, jid)
    assert r["ok"] and r["data"]["removed"] == 4 and r["data"]["images"] == 2
    assert T.list_images(pid, status="new")["data"]["total"] == 2
    assert T.rollback_job(pid, jid)["error"]["code"] == "ALREADY_ROLLED_BACK"
    human = client.post(f"/api/projects/{pid}/autolabel", json={"model_name": "yolo11n.pt"}).json()["job_id"]
    assert T.rollback_job(pid, human)["error"]["code"] == "NOT_YOUR_JOB"
    assert T.cancel_job(pid, human)["error"]["code"] == "JOB_NOT_RUNNING"


# ── editing ──────────────────────────────────────────────────────────
def test_agent_edits_are_the_agents_and_leave_history(client, monkeypatch):
    pid, cid, iids, jid = _labelled(client, monkeypatch)
    uid = T.get_image(pid, iids[0])["data"]["annotation_list"][0]["uid"]
    r = T.update_annotations(pid, iids[0], [
        {"op": "move", "uid": uid, "data": {"x": 48, "y": 48, "w": 24, "h": 24}},
        {"op": "add", "class_id": cid, "kind": "bbox", "data": BOX}], agent="claude-code")
    assert r["ok"] and r["data"]["changed"] == 1 and len(r["data"]["added"]) == 1
    anns = {a["uid"]: a for a in T.get_image(pid, iids[0])["data"]["annotation_list"]}
    assert (anns[uid]["source"], anns[uid]["source_agent"], anns[uid]["source_model"]) == \
        ("agent", "claude-code", "yolo11n.pt")
    assert anns[r["data"]["added"][0]]["source"] == "agent"
    hist = T.get_annotation_history(pid, iids[0], uid)["data"]
    assert [(h["op"], h["actor"]) for h in hist] == [("update", "agent"), ("create", "job")]
    assert T.get_image(pid, iids[0])["data"]["status"] == "auto"     # still to be reviewed


def test_a_persons_annotation_is_protected(client):
    pid, cid, (iid, _) = _project(client)
    mine = client.put(f"/api/projects/{pid}/images/{iid}/annotations",
                      json={"annotations": [{"class_id": cid, "kind": "bbox", "data": BOX}]}).json()["annotations"][0]
    r = T.update_annotations(pid, iid, [{"op": "delete", "uid": mine["uid"]}])
    assert r["error"]["code"] == "MANUAL_PROTECTED"
    assert len(T.get_image(pid, iid)["data"]["annotation_list"]) == 1
    assert T.update_annotations(pid, iid, [{"op": "delete", "uid": mine["uid"]}], confirm_manual=True)["ok"]
    assert client.get(f"/api/projects/{pid}/images/{iid}/annotations/history").json()[0]["actor"] == "agent"


def test_edits_are_validated_before_any_is_applied(client):
    pid, cid, (iid, _) = _project(client)
    for bad, code in (
        ([{"op": "add", "class_id": cid, "kind": "bbox", "data": BOX},
          {"op": "add", "class_id": cid, "kind": "bbox", "data": {"x": 90, "y": 90, "w": 50, "h": 50}}], "OUT_OF_BOUNDS"),
        ([{"op": "add", "class_id": cid, "kind": "bbox", "data": {"x": 1, "y": 1, "w": 0, "h": 5}}], "INVALID_INPUT"),
        ([{"op": "add", "class_id": cid, "kind": "polygon", "data": {"points": [[1, 1], [5, 5], [1, 5]]}}], "WRONG_KIND"),
        ([{"op": "move", "uid": "nope", "data": BOX}], "ANNOTATION_NOT_ON_IMAGE"),
        ([{"op": "explode"}], "ANNOTATION_NOT_ON_IMAGE"),
    ):
        assert T.update_annotations(pid, iid, bad)["error"]["code"] == code
    assert T.get_image(pid, iid)["data"]["annotations"] == 0
    client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"})
    r = T.update_annotations(pid, iid, [{"op": "add", "class_id": cid, "kind": "bbox", "data": BOX}])
    assert r["error"]["code"] == "IMAGE_APPROVED"


# ── review ───────────────────────────────────────────────────────────
def test_an_agent_cannot_approve_under_default_settings(client, monkeypatch):
    pid, cid, iids, _ = _labelled(client, monkeypatch)
    r = T.set_image_review(pid, iids, status="approved")
    assert r["error"]["code"] == "APPROVE_NOT_ALLOWED"
    assert T.list_images(pid, status="approved")["data"]["total"] == 0
    assert T.set_image_review(pid, [iids[0]], status="ready")["ok"]
    r = T.set_image_review(pid, [iids[1]], status="fix", note="Box 2 is a shadow, not a vehicle.")
    assert r["ok"]
    im = T.get_image(pid, iids[1])["data"]
    assert (im["status"], im["note"], im["flags"], im["reviewed_by"]) == \
        ("fix", "Box 2 is a shadow, not a vehicle.", ["agent_doubt"], "agent")
    client.patch(f"/api/projects/{pid}", json={"settings": {"agent_can_approve": True}})
    assert T.set_image_review(pid, [iids[0]], status="approved")["ok"]
    assert T.set_image_review(pid, [iids[0]], status="ready")["error"]["code"] == "STATUS_NOT_ALLOWED"


def test_a_verdict_on_several_images_is_all_or_nothing(client, monkeypatch):
    pid, cid, iids, _ = _labelled(client, monkeypatch)
    client.patch(f"/api/projects/{pid}/images/{iids[1]}", json={"status": "approved"})
    r = T.set_image_review(pid, iids, status="ready")
    assert r["ok"] is False and f"Image {iids[1]}" in r["error"]["message"]
    assert T.get_image(pid, iids[0])["data"]["status"] == "auto"
    assert T.set_image_review(pid, iids, flags=["sparkly"])["error"]["code"] == "BAD_FLAG"


def test_validation_flags_and_orders_the_review_queue(client, monkeypatch):
    pid, cid, iids, _ = _labelled(client, monkeypatch, 3)
    uid = T.get_image(pid, iids[2])["data"]["annotation_list"][0]["uid"]
    T.update_annotations(pid, iids[2], [{"op": "add", "class_id": cid, "kind": "bbox",
                                         "data": {"x": 50, "y": 50, "w": 20, "h": 20}}])    # on top of box 1
    T.set_image_review(pid, [iids[1]], flags=["agent_doubt"], note="unsure")
    v = T.run_validation(pid)["data"]
    assert v["validated"] == 3 and v["by_flag"]["low_conf"] == 3 and v["by_flag"]["overlap_dup"] == 1
    assert v["by_flag"]["agent_doubt"] == 1                       # an agent's flag survives revalidation
    q = T.get_review_queue(pid)["data"]
    assert [im["id"] for im in q["images"]][-1] == iids[0] and q["images"][0]["priority"] > q["images"][-1]["priority"]
    assert [im["id"] for im in T.get_review_queue(pid, flag="overlap_dup")["data"]["images"]] == [iids[2]]
    assert T.list_images(pid, flag="agent_doubt")["data"]["total"] == 1 and uid
    kinds = [e["kind"] for e in T.get_activity(pid)["data"]]
    assert "validation.done" in kinds and "review.set" in kinds and "annotation.edit" in kinds


def test_health_and_guidelines(client, monkeypatch):
    pid, cid, iids, _ = _labelled(client, monkeypatch)
    h = T.get_dataset_health(pid)
    assert h["data"]["images"] == 2 and h["data"]["objects"] == 4 and h["data"]["by_source"] == {"model": 4}
    assert h["data"]["by_status"] == {"auto": 2}
    assert any("no description" in w for w in h["warnings"]) and any("guidelines" in w for w in h["warnings"])
    uid = T.get_image(pid, iids[0])["data"]["annotation_list"][0]["uid"]
    g = T.set_class_guidelines(pid, cid, description="Cars, vans, trucks; trailers alone don't count.",
                               prompts=["car", "truck"], exemplars=[{"image_id": iids[0], "annotation_uid": uid}])
    assert g["data"]["prompts"] == ["car", "truck"] and g["data"]["name"] == "vehicle" and g["data"]["index"] == 0
    assert not any("no description" in w for w in T.get_dataset_health(pid)["warnings"])
    bad = T.set_class_guidelines(pid, cid, exemplars=[{"image_id": iids[0], "annotation_uid": "x"}])
    assert bad["error"]["code"] == "ANNOTATION_NOT_ON_IMAGE"
    assert T.list_models(pid)["data"]["models"][0]["license"] == "AGPL-3.0"


# ── pictures ─────────────────────────────────────────────────────────
def _jpeg_size(b):
    import io

    from PIL import Image
    return Image.open(io.BytesIO(b)).size


def test_pictures_are_capped_and_come_with_a_legend(client, monkeypatch):
    from backend.services import inference
    monkeypatch.setattr(inference, "predict", _fake_predict)
    pid = client.post("/api/projects", json={"name": "big", "task_type": "detect"}).json()["id"]
    cid = client.post(f"/api/projects/{pid}/classes", json={"name": "vehicle"}).json()["id"]
    files = [("files", ("big.png", make_png_bytes(3000, 1500), "image/png"))]
    iid = client.post(f"/api/projects/{pid}/images", files=files).json()["created"][0]["id"]
    T.start_autolabel(pid, "yolo11n.pt", class_map={"car": "vehicle", "truck": "vehicle"})
    r = T.render_image(pid, iid)
    assert max(_jpeg_size(r["_image"])) == 1024 and [x["n"] for x in r["data"]["legend"]] == [1, 2]
    assert max(_jpeg_size(T.render_image(pid, iid, max_side=99999)["_image"])) == 1024
    z = T.render_image(pid, iid, region={"x": 40, "y": 40, "w": 40, "h": 40})
    assert _jpeg_size(z["_image"]) == (160, 160)
    crops = T.render_class_crops(pid, cid)
    assert [t["tile"] for t in crops["data"]["tiles"]] == [1, 2] and crops["data"]["tiles"][0]["confidence"] == 0.45
    assert _jpeg_size(crops["_image"])[0] <= 1280
    sheet = T.render_contact_sheet(pid, [iid])
    assert sheet["data"]["tiles"][0]["image_id"] == iid and len(sheet["_image"]) < 200_000


def test_visual_access_can_be_limited_or_switched_off(client, monkeypatch):
    pid, cid, iids, _ = _labelled(client, monkeypatch)
    client.patch(f"/api/projects/{pid}", json={"settings": {"agent_visual_access": "crops_only"}})
    assert T.render_image(pid, iids[0])["error"]["code"] == "VISUAL_ACCESS_CROPS_ONLY"
    assert T.render_contact_sheet(pid, iids)["error"]["code"] == "VISUAL_ACCESS_CROPS_ONLY"
    assert T.render_class_crops(pid, cid)["ok"]
    client.patch(f"/api/projects/{pid}", json={"settings": {"agent_visual_access": "off"}})
    assert T.render_class_crops(pid, cid)["error"]["code"] == "VISUAL_ACCESS_OFF"
    assert T.get_image(pid, iids[0])["ok"]                         # geometry and statistics still work


def test_versions_ship_only_reviewed_work_unless_told_otherwise(client, monkeypatch):
    pid, cid, iids, _ = _labelled(client, monkeypatch)
    assert T.create_version(pid)["error"]["code"] == "NOTHING_TO_EXPORT"
    client.patch(f"/api/projects/{pid}/images/{iids[0]}", json={"status": "approved"})
    v = T.create_version(pid, name="first")
    assert v["ok"] and v["data"]["images_in_scope"] == 1
    assert T.list_versions(pid)["data"][0]["status"] == "ready"


def test_a_tool_call_counts_as_presence():
    jobs._agent_seen = 0.0
    T.list_projects()
    assert jobs.agent_recently_active()


# ── real MCP over HTTP ───────────────────────────────────────────────
try:
    import mcp.server.mcpserver  # noqa: F401
    HAVE_SDK = True
except ImportError:
    HAVE_SDK = False
needs_sdk = pytest.mark.skipif(not HAVE_SDK, reason="MCP SDK not installed")


def _rpc(c, method, params=None, headers=None, rid=1):
    h = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json",
         "Host": "127.0.0.1:8811", "MCP-Protocol-Version": "2025-06-18", **(headers or {})}
    return c.post("/mcp", headers=h, json={"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})


@pytest.fixture
def mcp_client(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import app
    monkeypatch.setenv("YAAP_MCP", "1")
    with TestClient(app) as c:
        yield c


def test_mcp_is_off_unless_enabled(client, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import app
    from backend.services import agents
    monkeypatch.delenv("YAAP_MCP", raising=False)
    agents.set_on(False)
    with TestClient(app) as c:
        r = _rpc(c, "tools/list")
        assert r.status_code == 403 and "Auto-label → Agent" in r.json()["error"]
        assert c.get("/api/projects").status_code == 200           # the GUI works exactly as before


@needs_sdk
def test_agents_are_switched_on_and_off_in_the_app_without_a_restart(client, monkeypatch):
    """Auto-label → Agent: the switch takes effect at once; the status says who used YAAP and when."""
    from fastapi.testclient import TestClient

    from backend.app import app
    monkeypatch.delenv("YAAP_MCP", raising=False)
    with TestClient(app) as c:
        c.put("/api/system/agents", json={"enabled": False})
        st = c.get("/api/system/agents").json()
        assert st["enabled"] is False and st["forced"] is False and st["url"].endswith("/mcp")
        assert _rpc(c, "tools/list").status_code == 403
        assert c.put("/api/system/agents", json={"enabled": True}).json()["enabled"] is True
        _rpc(c, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "claude-code", "version": "2"}})
        assert len(_rpc(c, "tools/list").json()["result"]["tools"]) == len(T.TOOLS)
        _rpc(c, "tools/call", {"name": "list_projects", "arguments": {}})
        st = c.get("/api/system/agents").json()
        assert st["last_seen_seconds"] is not None and st["last_seen_seconds"] < 5 and st["agent"]
        c.put("/api/system/agents", json={"enabled": False})
        assert _rpc(c, "tools/list").status_code == 403                # off again, at once
    monkeypatch.setenv("YAAP_MCP", "1")                                 # the environment keeps them on
    with TestClient(app) as c:
        st = c.get("/api/system/agents").json()
        assert st["enabled"] is True and st["forced"] is True


@needs_sdk
def test_mcp_lists_the_tools_and_calls_one(mcp_client):
    pid, cid, iids = _project(mcp_client)
    init = _rpc(mcp_client, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                            "clientInfo": {"name": "pytest", "version": "0"}})
    assert init.status_code == 200 and init.json()["result"]["serverInfo"]["name"] == "yaap"
    listed = {t["name"]: t for t in _rpc(mcp_client, "tools/list").json()["result"]["tools"]}
    assert set(listed) == set(T.TOOLS)
    props = listed["update_annotations"]["inputSchema"]["properties"]
    assert "db" not in props and "agent" not in props and {"project_id", "image_id", "ops"} <= set(props)
    assert listed["get_project"]["annotations"]["readOnlyHint"] is True
    r = _rpc(mcp_client, "tools/call", {"name": "get_project", "arguments": {"project_id": pid}}).json()["result"]
    body = json.loads(r["content"][0]["text"])
    assert body["ok"] and body["data"]["classes"][0]["name"] == "vehicle"
    r = _rpc(mcp_client, "tools/call", {"name": "get_project", "arguments": {"project_id": 999}}).json()["result"]
    assert json.loads(r["content"][0]["text"])["error"]["code"] == "PROJECT_NOT_FOUND"


@needs_sdk
def test_mcp_render_tools_answer_with_an_image(mcp_client):
    pid, cid, iids = _project(mcp_client)
    r = _rpc(mcp_client, "tools/call", {"name": "render_image",
                                        "arguments": {"project_id": pid, "image_id": iids[0]}}).json()["result"]
    assert [c["type"] for c in r["content"]] == ["image", "text"] and r["content"][0]["mimeType"] == "image/jpeg"


@needs_sdk
def test_mcp_refuses_foreign_hosts_and_origins(mcp_client):
    assert _rpc(mcp_client, "tools/list", headers={"Host": "evil.example.com"}).status_code in (400, 403, 421)
    assert _rpc(mcp_client, "tools/list", headers={"Origin": "https://evil.example.com"}).status_code in (400, 403)
    assert _rpc(mcp_client, "tools/list", headers={"Origin": "http://127.0.0.1:8811"}).status_code == 200


@needs_sdk
def test_mcp_token_when_set(mcp_client, monkeypatch):
    monkeypatch.setenv("YAAP_MCP_TOKEN", "s3cret")
    assert _rpc(mcp_client, "tools/list").status_code == 401
    assert _rpc(mcp_client, "tools/list", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert _rpc(mcp_client, "tools/list", headers={"Authorization": "Bearer s3cret"}).status_code == 200


@needs_sdk
def test_mcp_resources_and_prompts(mcp_client):
    pid, cid, iids = _project(mcp_client)
    r = _rpc(mcp_client, "resources/read", {"uri": f"yaap://project/{pid}/classes"}).json()["result"]
    assert json.loads(r["contents"][0]["text"])[0]["name"] == "vehicle"
    names = {p["name"] for p in _rpc(mcp_client, "prompts/list").json()["result"]["prompts"]}
    assert names == {"annotate_dataset", "review_flagged", "find_label_errors", "prepare_training_set",
                     "bootstrap_from_few_labels", "tune_from_feedback", "auto_annotate"}
