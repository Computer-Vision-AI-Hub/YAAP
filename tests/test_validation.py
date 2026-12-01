"""Requests that make no sense are refused with a sentence, not run: version / training / auto-label numbers, models of
the wrong task, settings ranges, duplicate prompts, reused project ids, and arguments an agent gets wrong."""
import json

import pytest
from conftest import create_project

from backend.config import DATA_DIR


def _project(client, task="detect", **kw):
    return create_project(client, task=task, classes=("a",), **kw)


def test_version_numbers_are_checked(client):
    pid, _, _ = _project(client)
    post = lambda **b: client.post(f"/api/projects/{pid}/versions", json={"approved_only": False, **b})   # noqa: E731
    assert post(splits={"train": -1, "val": 1, "test": 0}).status_code == 422
    assert post(splits={"train": 0, "val": 0, "test": 0}).status_code == 422
    assert post(splits={"train": 1, "dev": 1}).status_code == 422
    assert post(preprocess={"resize": 99999, "mode": "stretch"}).status_code == 422
    assert post(preprocess={"resize": 640, "mode": "wobble"}).status_code == 422
    assert post(augment={"multiplier": 0, "ops": {}}).status_code == 422
    assert post(augment={"multiplier": 11, "ops": {}}).status_code == 422
    for ok in ({"splits": {"train": 7, "val": 2, "test": 1}}, {"preprocess": {"resize": 0, "mode": "stretch"}}):
        assert post(**ok).status_code == 200


def test_training_numbers_are_checked(client):
    pid, _, _ = _project(client)
    for bad in ({"epochs": 0}, {"epochs": 99999}, {"batch": -5}, {"batch": 0}, {"imgsz": 5}, {"patience": -1}):
        r = client.post(f"/api/projects/{pid}/train", json={"version_id": 1, "model_arch": "yolo11n.pt", **bad})
        assert r.status_code == 422, bad


def test_auto_label_checks_confidence_and_the_model_task(client):
    pid, _, _ = _project(client, task="segment")
    for body in ({"model_name": "yolo11n-seg.pt", "conf": 5}, {"model_name": "yolo11n-seg.pt", "iou": -1}):
        assert client.post(f"/api/projects/{pid}/autolabel", json=body).status_code == 422
    for wrong in ("yolo11n.pt", "yolo11n-cls.pt", "rtdetr-l.pt"):
        r = client.post(f"/api/projects/{pid}/autolabel", json={"model_name": wrong})
        assert r.status_code == 400 and "segment project" in r.json()["detail"], (wrong, r.text)
    det, _, _ = _project(client)
    r = client.post(f"/api/projects/{det}/autolabel", json={"model_name": "yolo11n-seg.pt"})
    assert r.status_code == 400 and "segment model" in r.json()["detail"]


def test_training_refuses_a_model_of_another_task(client):
    pid, (cid,), (iid,) = _project(client, task="segment", n_images=1)
    client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": [
        {"class_id": cid, "kind": "polygon", "data": {"points": [[10, 10], [60, 10], [60, 60]]}}]})
    client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"})
    vid = client.post(f"/api/projects/{pid}/versions", json={}).json()["id"]
    import time
    for _ in range(40):
        if [v for v in client.get(f"/api/projects/{pid}/versions").json() if v["id"] == vid][0]["status"] == "ready":
            break
        time.sleep(0.25)
    r = client.post(f"/api/projects/{pid}/train", json={"version_id": vid, "model_arch": "yolo11n.pt", "epochs": 1})
    assert r.status_code >= 400 and "segment" in json.dumps(r.json())


def test_settings_ranges_and_duplicate_prompts(client):
    pid, (cid,), _ = _project(client)
    for bad in ({"auto_accept": {"min_precision": 5}}, {"auto_accept": {"audit_rate": -0.1}}, {"confirm_scope_above": 1.5},
                {"max_images_per_agent_job": 0}, {"confirm_scope_above": 10 ** 9}):
        assert client.patch(f"/api/projects/{pid}", json={"settings": bad}).status_code == 422, bad
    assert client.patch(f"/api/projects/{pid}", json={"settings": {"auto_accept": {"min_precision": 0.9}}}).status_code == 200
    r = client.patch(f"/api/projects/{pid}/classes/{cid}", json={"prompts": ["dart", " dart ", "", "arrow", "dart"]})
    assert r.json()["prompts"] == ["dart", "arrow"]


def test_a_deleted_projects_id_is_not_given_out_again(client):
    a = client.post("/api/projects", json={"name": "a"}).json()["id"]
    b = client.post("/api/projects", json={"name": "b"}).json()["id"]
    assert client.delete(f"/api/projects/{b}").status_code == 200
    c = client.post("/api/projects", json={"name": "c"}).json()["id"]
    assert c > b > a and (DATA_DIR / "project_id_floor").read_text().strip() == str(c)


def test_wrong_agent_arguments_get_the_error_envelope(client):
    from tests.test_mcp import HAVE_SDK, _rpc  # noqa: PLC0415
    if not HAVE_SDK:
        pytest.skip("MCP SDK not installed")
    import os

    from fastapi.testclient import TestClient

    from backend.app import app
    os.environ["YAAP_MCP"] = "1"
    try:
        with TestClient(app) as c:
            _rpc(c, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}})
            r = _rpc(c, "tools/call", {"name": "get_annotations", "arguments": {"project_id": 1, "image_id": 5}}).json()["result"]
            body = json.loads(r["content"][0]["text"])
            assert body["ok"] is False and body["error"]["code"] == "INVALID_INPUT"
            assert "image_ids is required" in body["error"]["message"] and "did you mean image_ids" in body["error"]["message"]
            assert "project_id*" in body["error"]["hint"]
            # an argument the tool does not have is refused, not silently dropped (sample= on a tool without it ran everything)
            r = _rpc(c, "tools/call", {"name": "get_project", "arguments": {"project_id": 1, "sampel": 5}}).json()["result"]
            body = json.loads(r["content"][0]["text"])
            assert body["ok"] is False and body["error"]["code"] == "INVALID_INPUT"
            assert "sampel is not a parameter" in body["error"]["message"]
    finally:
        os.environ.pop("YAAP_MCP", None)
