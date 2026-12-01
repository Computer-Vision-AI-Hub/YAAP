"""The "few hand labels" loop (YAAP-Agent-SETUP follow-up): score SAM 3 prompts against what a
person labeled, find-all with the winners, sample-check, Bootstrap on checked images, and
tune from the reviewer's corrections. SAM 3 and the training worker are replaced: sam
.predict_phrases returns canned boxes and trainer.launch is a harmless shell."""
import os
import signal
import subprocess

import pytest
from conftest import create_project

from backend.db import SessionLocal
from backend.mcp import tools as T
from backend.services import jobs, trainer

BOX = {"x": 10, "y": 10, "w": 30, "h": 30}
OTHER = {"x": 60, "y": 50, "w": 20, "h": 20}


@pytest.fixture(autouse=True)
def _inline_jobs(monkeypatch):
    monkeypatch.setattr(jobs, "spawn", lambda fn, *a: fn(*a))


class FakeLaunch:
    def __init__(self):
        self.procs = []

    def __call__(self, db, job):
        proc = subprocess.Popen(["sh", "-c", "sleep 60; true", "backend.services.train_worker", "--job", str(job.id)],
                                start_new_session=True)
        self.procs.append(proc)
        job.pid, job.status = proc.pid, "running"
        db.commit()
        return job


@pytest.fixture
def launch(monkeypatch):
    fake = FakeLaunch()
    monkeypatch.setattr(trainer, "launch", fake)
    yield fake
    for p in fake.procs:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def _project(client, labeled=3, unlabeled=4):
    pid, ids_, ids = create_project(client, name="UP", classes=("Battery", "USB"), n_images=labeled + unlabeled)
    cids = dict(zip(("Battery", "USB"), ids_))
    for iid in ids[:labeled]:                     # a person labels these
        client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": [
            {"class_id": cids["Battery"], "kind": "bbox", "data": BOX}]})
    return pid, cids, ids[:labeled], ids[labeled:]


def _sam(monkeypatch, table):
    """table: {phrase: [bbox, ...]} — every image 'contains' those boxes for that phrase."""
    from backend.services import sam
    calls = []

    def fake(path, model, phrases, **kw):
        calls.append(list(phrases))
        return {ph: [{"bbox": b, "polygon": [[b["x"], b["y"]], [b["x"] + b["w"], b["y"]], [b["x"], b["y"] + b["h"]]],
                      "score": 0.8, "label": ph} for b in table.get(ph, [])] for ph in phrases}
    monkeypatch.setattr(sam, "predict_phrases", fake)
    return calls


# ── score_prompts ────────────────────────────────────────────────────
def test_prompts_are_scored_against_what_a_person_labeled(client, monkeypatch):
    pid, cids, labeled, unlabeled = _project(client)
    calls = _sam(monkeypatch, {"coin cell battery": [BOX], "round thing": [BOX, OTHER], "usb port": [OTHER]})
    r = T.score_prompts(pid, {"Battery": ["coin cell battery", "round thing", "nothing"], "USB": ["usb port"]})
    assert r["ok"] and r["data"]["reference_images"] == 3 and r["data"]["phrases"] == 4
    assert len(calls) == 3 and sorted(calls[0]) == ["coin cell battery", "nothing", "round thing", "usb port"]  # one SAM call per image
    j = T.get_job(pid, r["data"]["job_id"])["data"]
    assert (j["type"], j["status"], j["actor"], j["processed"], j["total"]) == ("score_prompts", "done", "agent", 3, 3)
    bat = {x["phrase"]: x for x in j["result"]["classes"]["Battery"]["phrases"]}
    assert bat["coin cell battery"]["f1"] == 1.0 and bat["coin cell battery"]["tp"] == 3
    assert bat["round thing"]["precision"] == 0.5 and bat["round thing"]["recall"] == 1.0   # an extra box each time
    assert bat["nothing"]["f1"] == 0.0 and bat["nothing"]["fn"] == 3
    assert [x["phrase"] for x in j["result"]["classes"]["Battery"]["phrases"]][0] == "coin cell battery"
    assert j["result"]["suggested_prompts"] == {"Battery": ["coin cell battery", "round thing"]}
    assert j["result"]["classes"]["USB"]["status"] == "no_reference_examples"
    assert j["result"]["no_reference_examples"] == ["USB"]


def test_a_class_no_phrase_finds_is_reported_uncovered(client, monkeypatch):
    pid, cids, *_ = _project(client)
    _sam(monkeypatch, {"battery": [{"x": 70, "y": 70, "w": 5, "h": 5}]})
    j = T.get_job(pid, T.score_prompts(pid, {"Battery": ["battery"]})["data"]["job_id"])["data"]
    assert j["result"]["uncovered"] == ["Battery"] and j["result"]["suggested_prompts"] == {}


def test_scoring_needs_labeled_images_real_classes_and_phrases(client, monkeypatch):
    _sam(monkeypatch, {})
    pid, cids, *_ = _project(client, labeled=0)
    assert T.score_prompts(pid, {"Battery": ["x"]})["error"]["code"] == "NO_REFERENCE_IMAGES"
    pid, cids, *_ = _project(client)
    assert T.score_prompts(pid, {"Nope": ["x"]})["error"]["code"] == "CLASS_NOT_IN_PROJECT"
    assert T.score_prompts(pid, {"Battery": ["", "  "]})["error"]["code"] == "NO_CANDIDATES"
    assert T.score_prompts(pid, {"Battery": ["x"]}, image_ids=[99999])["error"]["code"] == "IMAGE_NOT_IN_PROJECT"


def test_a_retried_scoring_call_runs_once(client, monkeypatch):
    pid, cids, *_ = _project(client)
    calls = _sam(monkeypatch, {"battery": [BOX]})
    a = T.score_prompts(pid, {"Battery": ["battery"]}, request_key="k")
    b = T.score_prompts(pid, {"Battery": ["battery"]}, request_key="k")
    assert a["data"]["job_id"] == b["data"]["job_id"] and len(calls) == 3


def test_a_running_scoring_job_keeps_yaap_awake(client):
    pid, cids, *_ = _project(client)
    db = SessionLocal()
    j = jobs.open_job(db, pid, "score_prompts", total=3)
    db.commit()
    assert jobs.busy_reason(db) == "a job is running"
    jobs.close_job(db, j.id, "done")
    db.commit()
    assert jobs.busy_reason(db) is None
    db.close()


# ── find-all with the saved prompts ──────────────────────────────────
def test_find_all_uses_saved_prompts_and_never_touches_labeled_images(client, monkeypatch):
    pid, cids, labeled, unlabeled = _project(client)
    _sam(monkeypatch, {"coin cell battery": [BOX]})
    assert T.start_find_all(pid)["error"]["code"] == "CLASS_HAS_NO_PROMPTS"
    T.set_class_guidelines(pid, cids["Battery"], prompts=["coin cell battery"])
    assert T.start_find_all(pid, class_ids=[cids["USB"]])["error"]["code"] == "CLASS_HAS_NO_PROMPTS"
    r = T.start_find_all(pid)
    assert r["ok"] and r["data"]["scope"] == 4 and any("USB" in w for w in r["warnings"])
    j = T.get_job(pid, r["data"]["job_id"])["data"]
    assert (j["type"], j["status"], j["actor"], j["processed"]) == ("find_all", "done", "agent", 4)
    assert j["params"]["phrases"] == ["coin cell battery"]
    for iid in unlabeled:
        a = T.get_image(pid, iid)["data"]
        assert a["status"] == "auto" and a["annotation_list"][0]["class"] == "Battery"
        assert a["annotation_list"][0]["source_model"] == "sam3.pt"
    for iid in labeled:
        assert [x["source"] for x in T.get_image(pid, iid)["data"]["annotation_list"]] == ["manual"]
    assert T.start_find_all(pid)["error"]["code"] == "NO_IMAGES"            # nothing left without annotations


def test_find_all_asks_for_scope_confirmation_and_can_be_rolled_back(client, monkeypatch):
    pid, cids, labeled, unlabeled = _project(client)
    _sam(monkeypatch, {"coin cell battery": [BOX]})
    T.set_class_guidelines(pid, cids["Battery"], prompts=["coin cell battery"])
    client.patch(f"/api/projects/{pid}", json={"settings": {"confirm_scope_above": 2}})
    assert T.start_find_all(pid)["error"]["code"] == "SCOPE_CONFIRMATION_REQUIRED"
    r = T.start_find_all(pid, confirm_scope=4)
    assert r["ok"]
    out = T.rollback_job(pid, r["data"]["job_id"])
    assert out["ok"] and out["data"]["removed"] == 4
    assert T.list_images(pid, status="new")["data"]["total"] == 4


def test_find_all_can_try_the_prompts_on_a_sample_first(client, monkeypatch):
    pid, cids, labeled, unlabeled = _project(client)
    _sam(monkeypatch, {"coin cell battery": [BOX]})
    T.set_class_guidelines(pid, cids["Battery"], prompts=["coin cell battery"])
    assert T.start_find_all(pid, sample=-1)["error"]["code"] == "BAD_SAMPLE"
    r = T.start_find_all(pid, sample=2)
    assert r["ok"] and r["data"]["scope"] == 2
    assert T.list_images(pid, status="new")["data"]["total"] == 2         # the other two are left for the full run
    assert T.start_find_all(pid)["data"]["scope"] == 2


# ── checking, then handing over ──────────────────────────────────────
def test_a_job_s_output_is_handed_on_after_a_sample_check(client, monkeypatch):
    pid, cids, labeled, unlabeled = _project(client)
    _sam(monkeypatch, {"coin cell battery": [BOX]})
    T.set_class_guidelines(pid, cids["Battery"], prompts=["coin cell battery"])
    jid = T.start_find_all(pid)["data"]["job_id"]
    assert T.set_image_review(pid, job_id=jid, status="ready")["error"]["code"] == "INVALID_INPUT"   # needs a note
    assert T.set_image_review(pid, job_id=jid, status="fix", note="x")["error"]["code"] == "INVALID_INPUT"
    assert T.set_image_review(pid, [unlabeled[0]], job_id=jid, status="ready", note="x")["error"]["code"] == "INVALID_INPUT"
    client.patch(f"/api/projects/{pid}/images/{unlabeled[0]}", json={"status": "approved"})    # a person got there first
    r = T.set_image_review(pid, job_id=jid, status="ready", note="sample-checked 12 objects, all ok")
    assert r["ok"] and r["data"]["images"] == 3
    assert T.get_image(pid, unlabeled[0])["data"]["status"] == "approved"
    im = T.get_image(pid, unlabeled[1])["data"]
    assert (im["status"], im["note"]) == ("ready", "sample-checked 12 objects, all ok")
    assert T.set_image_review(pid, job_id=jid, status="ready", note="again")["error"]["code"] == "NOTHING_TO_REVIEW"


# ── Bootstrap through the agent ──────────────────────────────────────
def test_bootstrap_learns_from_checked_images_only_if_the_project_says_so(client, monkeypatch, launch):
    pid, cids, labeled, unlabeled = _project(client, labeled=5, unlabeled=8)
    _sam(monkeypatch, {"coin cell battery": [BOX]})
    T.set_class_guidelines(pid, cids["Battery"], prompts=["coin cell battery"])
    jid = T.start_find_all(pid, image_ids=unlabeled[:5])["data"]["job_id"]    # three stay unlabeled for Bootstrap
    T.set_image_review(pid, job_id=jid, status="ready", note="sample-checked 20 objects, all ok")
    s = client.get(f"/api/projects/{pid}/bootstrap").json()
    assert s["labeled"] == 5
    r = T.start_bootstrap(pid)
    assert r["ok"] and r["data"]["train_images"] == 5 and "bootstrap_uses_reviewed" in r["warnings"][0] and "5 image" in r["warnings"][0]
    j = T.get_job(pid, r["data"]["job_id"])["data"]
    assert (j["type"], j["actor"], j["status"]) == ("bootstrap", "agent", "running")
    assert T.start_bootstrap(pid)["error"]["code"] == "BOOTSTRAP_BUSY"
    assert T.cancel_job(pid, r["data"]["job_id"])["data"]["status"] == "cancelled"
    client.patch(f"/api/projects/{pid}", json={"settings": {"bootstrap_uses_reviewed": True}})
    assert client.get(f"/api/projects/{pid}/bootstrap").json()["labeled"] == 10
    r2 = T.start_bootstrap(pid, request_key="b")
    assert r2["data"]["train_images"] == 10 and r2["warnings"] == []
    assert T.start_bootstrap(pid, request_key="b")["data"]["status"] == "already started"


def test_bootstrap_needs_enough_labeled_images(client, launch):
    pid, *_ = _project(client, labeled=2, unlabeled=3)
    assert T.start_bootstrap(pid)["error"]["code"] == "BOOTSTRAP_NOT_READY"


def test_an_agent_cannot_change_the_policy(client):
    assert not [n for n in T.TOOLS if "setting" in n or "policy" in n]


# ── feedback ─────────────────────────────────────────────────────────
def test_feedback_counts_what_people_changed_in_machine_output(client, monkeypatch):
    pid, cids, labeled, unlabeled = _project(client, labeled=0, unlabeled=6)
    _sam(monkeypatch, {"coin cell battery": [BOX, OTHER]})
    T.set_class_guidelines(pid, cids["Battery"], prompts=["coin cell battery"])
    T.start_find_all(pid)
    P = f"/api/projects/{pid}/images"
    anns = {iid: client.get(f"{P}/{iid}/annotations").json() for iid in unlabeled}
    i1, i2, i3, i4, i5, i6 = unlabeled
    put = lambda iid, items: client.put(f"{P}/{iid}/annotations", json={"annotations": items})   # noqa: E731
    pick = lambda iid, box: next(a for a in anns[iid] if a["data"]["x"] == box["x"])             # noqa: E731
    other = lambda iid, box: next(a for a in anns[iid] if a["data"]["x"] != box["x"])            # noqa: E731
    put(i1, anns[i1])                                                       # accepted as it is
    client.patch(f"{P}/{i1}", json={"status": "approved"})
    put(i2, [{**pick(i2, BOX), "data": {**BOX, "w": 12}}, other(i2, BOX)])   # one box resized
    put(i3, [pick(i3, BOX)])                                                 # one box deleted
    put(i4, [{**pick(i4, BOX), "class_id": cids["USB"]}, other(i4, BOX)])    # one given another class
    put(i5, [*anns[i5], {"class_id": cids["Battery"], "kind": "bbox", "data": {"x": 1, "y": 80, "w": 9, "h": 9}}])
    client.patch(f"{P}/{i6}", json={"status": "fix"})         # rejected as a whole
    f = T.get_feedback(pid)["data"]
    bat = next(c for c in f["classes"] if c["class"] == "Battery")
    assert {k: bat[k] for k in ("machine_objects", "kept", "adjusted", "relabeled", "deleted", "rejected_with_image",
                                "missed_by_machine")} == \
        {"machine_objects": 12, "kept": 7, "adjusted": 1, "relabeled": 1, "deleted": 1, "rejected_with_image": 2,
         "missed_by_machine": 1}
    assert bat["keep_rate"] == round(7 / 12, 3) and f["weakest_classes"] == ["Battery"]
    assert f["images_with_machine_output"] == 6
    job = T.list_jobs(pid)["data"][0]["id"]
    assert T.get_feedback(pid, job_id=job)["data"]["classes"][0]["machine_objects"] == 12
    assert T.get_feedback(pid, job_id=job + 99)["error"]["code"] == "JOB_NOT_IN_PROJECT"


def test_remarks_are_stored_listed_and_incremental(client):
    pid, cids, *_ = _project(client)
    r = client.post(f"/api/projects/{pid}/feedback", json={"text": "  USB boxes\n include the sticker ",
                                                          "class_id": cids["USB"]}).json()
    assert r["remarks"][0]["text"] == "USB boxes include the sticker" and r["remarks"][0]["class"] == "USB"
    assert client.post(f"/api/projects/{pid}/feedback", json={"text": "  "}).status_code == 400
    assert client.post(f"/api/projects/{pid}/feedback", json={"text": "x", "class_id": 999}).status_code == 400
    f = T.get_feedback(pid)["data"]
    assert [x["text"] for x in f["remarks"]] == ["USB boxes include the sticker"]
    assert T.get_feedback(pid, since_event_id=f["remarks"][0]["id"])["data"]["remarks"] == []
    assert client.get(f"/api/projects/{pid}/feedback").json()["remarks"][0]["actor"] == "human"
