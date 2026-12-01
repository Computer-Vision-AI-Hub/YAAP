"""The automatic workflow: a few labeled images teach rules, a model trained on them fills in the classes
SAM 3 prompts could not find, a rule check removes strays and routes every image to review or
fix, and a coverage report says what comes next. Training and inference are replaced:
trainer.launch is a harmless shell and inference.predict returns canned boxes."""
import os
import signal
import subprocess
from pathlib import Path

import pytest
from conftest import create_project

from backend.db import Annotation, ImageAsset, ModelWeight, Project, SessionLocal
from backend.mcp import tools as T
from backend.services import annotations as ann_svc
from backend.services import bootstrap, inference, jobs, trainer

BOARD = {"x": 5, "y": 5, "w": 90, "h": 90}
BATTERY = {"x": 10, "y": 10, "w": 20, "h": 20}
USB1 = {"x": 60, "y": 10, "w": 15, "h": 15}
USB2 = {"x": 60, "y": 40, "w": 15, "h": 15}
STRAY = {"x": 1, "y": 97, "w": 2, "h": 2}          # centre outside the board


@pytest.fixture(autouse=True)
def _inline_jobs(monkeypatch):
    monkeypatch.setattr(jobs, "spawn", lambda fn, *a: fn(*a))


@pytest.fixture(autouse=True)
def _no_sam(monkeypatch):
    """fill_missing compares SAM 3 with the model per class (pick_route, the default): SAM finds nothing here unless a
    test says otherwise, so a class with prompts keeps SAM's objects on a tie and the model adds the rest."""
    from backend.services import sam
    monkeypatch.setattr(sam, "predict_phrases", lambda *a, **k: {})
    monkeypatch.setattr(sam, "release_gpu", lambda: None)


@pytest.fixture
def launch(monkeypatch):
    procs = []

    def fake(db, job):
        proc = subprocess.Popen(["sh", "-c", "sleep 60; true", "backend.services.train_worker", "--job", str(job.id)],
                                start_new_session=True)
        procs.append(proc)
        job.pid, job.status = proc.pid, "running"
        db.commit()
        return job

    monkeypatch.setattr(trainer, "launch", fake)
    yield
    for p in procs:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def _project(client, human=12, machine=0):
    """A board with a battery and two USB ports on it, labeled by hand on `human` images."""
    pid, ids_, ids = create_project(client, name="UP", classes=("Board", "Battery", "USB"), n_images=human + machine,
                                    color_step=11)
    cids = dict(zip(("Board", "Battery", "USB"), ids_))
    for iid in ids[:human]:
        client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": [
            {"class_id": cids["Board"], "kind": "bbox", "data": BOARD},
            {"class_id": cids["Battery"], "kind": "bbox", "data": BATTERY},
            {"class_id": cids["USB"], "kind": "bbox", "data": USB1},
            {"class_id": cids["USB"], "kind": "bbox", "data": USB2}]})
    return pid, cids, ids[:human], ids[human:]


def _machine(iid, items, status="auto"):
    """Machine-made boxes on an image, as a SAM find-all would leave them."""
    db = SessionLocal()
    try:
        for cid, box in items:
            ann_svc.add(db, iid, cid, "bbox", box, actor="job", confidence=0.8, origin="sam", source_model="sam3.pt")
        db.get(ImageAsset, iid).status = status
        db.commit()
    finally:
        db.close()


def _image(client, pid, iid):
    return next(i for i in client.get(f"/api/projects/{pid}/images").json() if i["id"] == iid)


def _classes_on(client, pid, iid):
    return sorted(a["class_id"] for a in client.get(f"/api/projects/{pid}/images/{iid}/annotations").json())


# ── rules ────────────────────────────────────────────────────────────
def test_rules_are_learned_from_labeled_images(client):
    pid, c, *_ = _project(client)
    r = {x["class"]: x for x in T.learn_class_rules(pid)["data"]}
    assert (r["Board"]["count"], r["Board"]["required"], r["Board"]["inside"]) == ([1, 1], True, None)
    assert (r["USB"]["count"], r["USB"]["required"], r["USB"]["inside_class"]) == ([2, 2], True, "Board")
    assert r["Battery"]["inside"] == c["Board"] and r["Battery"]["learned_from"] == 12
    p = T.get_project(pid)["data"]
    assert next(x for x in p["classes"] if x["name"] == "USB")["rules"]["count"] == [2, 2]


def test_rules_need_five_labeled_images_and_hand_edits_are_validated(client):
    pid, c, *_ = _project(client, human=3)
    assert T.learn_class_rules(pid)["error"]["code"] == "NOT_ENOUGH_EXAMPLES"
    r = T.set_class_guidelines(pid, c["USB"], rules={"required": False, "count": [0, 3], "inside": c["Board"]})
    assert r["data"]["rules"] == {"required": False, "count": [0, 3], "inside": c["Board"]}
    assert T.set_class_guidelines(pid, c["USB"], rules={"inside": 999})["error"]["code"] == "CLASS_NOT_IN_PROJECT"
    assert T.set_class_guidelines(pid, c["USB"], rules={"count": [3, 1]})["error"]["code"] == "INVALID_INPUT"
    assert T.set_class_guidelines(pid, c["USB"], rules={"colour": "red"})["error"]["code"] == "INVALID_INPUT"
    assert client.patch(f"/api/projects/{pid}/classes/{c['USB']}", json={"rules": {"count": [1, 2]}}).json()["rules"][
        "count"] == [1, 2]


# ── the rule check ───────────────────────────────────────────────────
def test_check_removes_strays_and_routes_every_image(client):
    pid, c, human, rest = _project(client, human=12, machine=7)
    base = [(c["Board"], BOARD), (c["Battery"], BATTERY)]
    clean, stray, missing, extra, approved, manual, nothing = rest
    _machine(clean, base + [(c["USB"], USB1), (c["USB"], USB2)])
    _machine(stray, base + [(c["USB"], USB1), (c["USB"], USB2), (c["USB"], STRAY)])
    _machine(missing, [(c["Board"], BOARD), (c["USB"], USB1), (c["USB"], USB2)])                  # no battery
    _machine(extra, base + [(c["USB"], USB1), (c["USB"], USB2), (c["USB"], {"x": 60, "y": 70, "w": 15, "h": 15})])
    _machine(approved, base + [(c["USB"], STRAY)], status="approved")
    _machine(manual, base + [(c["USB"], USB1)])
    # a person's own USB box outside the board, on a machine-labeled image: it counts, and it stays
    client.put(f"/api/projects/{pid}/images/{manual}/annotations", json={"annotations": [
        *client.get(f"/api/projects/{pid}/images/{manual}/annotations").json(),
        {"class_id": c["USB"], "kind": "bbox", "data": STRAY}]})
    client.patch(f"/api/projects/{pid}/images/{manual}", json={"status": "auto"})

    r = T.check_images(pid)["data"]                                  # the rules are learned on first use
    assert (r["checked"], r["ready"], r["fix"], r["stray_removed"]) == (5, 3, 2, 1)
    assert r["problems"] == {"missing Battery": 1, "too many USB": 1} and r["rules_learned_from"] == 13
    # 13 = the 12 hand-labeled images + the approved one: approved counts as a person's work

    assert _image(client, pid, clean)["status"] == "ready"
    assert _image(client, pid, stray)["status"] == "ready"
    assert _classes_on(client, pid, stray).count(c["USB"]) == 2                    # the stray one is gone
    assert "stray_removed" in _image(client, pid, stray)["review_flags"]
    assert _image(client, pid, missing)["status"] == "fix"
    assert "missing Battery" in _image(client, pid, missing)["review_note"]
    assert "missing_class" in _image(client, pid, missing)["review_flags"]
    assert _image(client, pid, extra)["status"] == "fix"
    assert "extra_boxes" in _image(client, pid, extra)["review_flags"]
    assert "Not visually checked" in _image(client, pid, clean)["review_note"]
    # an approved image is never touched; neither is a person's own box
    assert _image(client, pid, approved)["status"] == "approved" and _classes_on(client, pid, approved).count(c["USB"]) == 1
    assert _classes_on(client, pid, manual).count(c["USB"]) == 2 and _image(client, pid, manual)["status"] == "ready"
    assert _image(client, pid, nothing)["status"] == "new"
    # rechecking is stable, and the removal is in the history
    again = T.check_images(pid, statuses=["ready", "fix"])["data"]
    assert (again["ready"], again["fix"], again["stray_removed"]) == (3, 2, 0)
    kinds = [e["kind"] for e in T.get_activity(pid)["data"]]
    assert "check.done" in kinds


def test_check_by_job_and_scope_confirmation(client):
    pid, c, human, rest = _project(client, human=12, machine=3)
    for iid in rest:
        _machine(iid, [(c["Board"], BOARD), (c["Battery"], BATTERY), (c["USB"], USB1), (c["USB"], USB2)])
    assert T.check_images(pid, image_ids=human)["data"]["checked"] == 0               # a person's images: skipped
    assert T.check_images(pid, image_ids=[9999])["error"]["code"] == "IMAGE_NOT_IN_PROJECT"
    client.patch(f"/api/projects/{pid}", json={"settings": {"confirm_scope_above": 2}})
    assert T.check_images(pid)["error"]["code"] == "SCOPE_CONFIRMATION_REQUIRED"
    db = SessionLocal()                                         # a job that touched exactly these three images
    try:
        j = jobs.open_job(db, pid, "autolabel", total=3)
        jobs.close_job(db, j.id, "done", states={str(i): "new" for i in rest})
        db.commit()
        jid = j.id
    finally:
        db.close()
    assert T.check_images(pid, job_id=jid, confirm_scope=3)["data"]["ready"] == 3
    assert T.check_images(pid, job_id=jid + 50)["error"]["code"] == "JOB_NOT_IN_PROJECT"


# ── fill_missing ─────────────────────────────────────────────────────
def _fill_setup(client, monkeypatch, *, holdout_hits=True):
    pid, c, human, rest = _project(client, human=12, machine=7)
    for name in ("Board", "Battery"):                                  # SAM 3 found these: prompts are saved
        T.set_class_guidelines(pid, c[name], prompts=[name.lower()])
    base = [(c["Board"], BOARD), (c["Battery"], BATTERY)]
    m0, m1, m2, m3, m4, m5, m6 = rest
    for iid in (m0, m1, m2, m3):
        _machine(iid, base)
    _machine(m4, base, status="ready")
    _machine(m6, [(c["Board"], BOARD)], status="approved")           # m5 stays unannotated
    db = SessionLocal()
    try:
        w = ModelWeight(project_id=pid, name="Bootstrap r1 fill", arch="yolo11n.pt", task="detect", path="/none",
                        source="trained")
        db.add(w)
        db.commit()
        wid = w.id
        names = {i.id: i.filename for i in db.query(ImageAsset).filter_by(project_id=pid)}
    finally:
        db.close()
    usb = lambda box, conf=0.9: {"class_name": "USB", "kind": "bbox", "data": box, "confidence": conf}  # noqa: E731
    table = {names[m0]: [usb(USB1), usb(USB2)],
             names[m1]: [usb(USB1), usb(USB2), usb(STRAY)],
             names[m2]: [usb(USB1)],
             names[m3]: [],
             names[m4]: [usb(USB1), usb(USB2)],
             names[m5]: [usb(USB1), usb(USB2)],
             names[m6]: [usb(USB1), usb(USB2)]}
    db = SessionLocal()
    try:
        held = bootstrap.pick_holdout(bootstrap.human_images(db.get(Project, pid)))
        for im in held:
            table[names[im.id]] = [usb(USB1), usb(USB2)] if holdout_hits else [usb({"x": 70, "y": 80, "w": 5, "h": 5})]
    finally:
        db.close()
    monkeypatch.setattr(inference, "predict", lambda model, path, task, conf, iou, device, db:
                        [dict(p) for p in table.get(Path(path).name, [])])
    return pid, c, human, rest, wid


def _run_fill(pid, wid, **kw):
    r = T.start_bootstrap(pid, mode="fill_missing", **kw)
    assert r["ok"], r
    db = SessionLocal()
    try:
        bootstrap.label_phase(db, r["data"]["run_id"], wid)
    finally:
        db.close()
    return r["data"], T.get_job(pid, r["data"]["job_id"])["data"]


def test_fill_missing_adds_the_class_checks_and_routes(client, monkeypatch, launch):
    pid, c, human, rest, wid = _fill_setup(client, monkeypatch)
    client.patch(f"/api/projects/{pid}", json={"settings": {"bootstrap_uses_reviewed": True}})   # must not matter
    m0, m1, m2, m3, m4, m5, m6 = rest
    before = {iid: client.get(f"/api/projects/{pid}/images/{iid}/annotations").json() for iid in rest}
    start = T.start_bootstrap(pid, mode="fill_missing")
    assert start["ok"] and start["data"]["train_images"] == 10 and start["data"]["holdout_images"] == 3
    assert sorted(start["data"]["fill_classes"]) == sorted(c.values()) and start["data"]["target_images"] == 6   # all: compared
    T.cancel_job(pid, start["data"]["job_id"])
    data, job = _run_fill(pid, wid, request_key="fill-1")
    assert (job["type"], job["status"]) == ("bootstrap", "done")
    res = job["result"]
    assert res["evaluated"] and res["holdout_images"] == 3
    assert res["classes"]["USB"]["decision"] == "added" and res["classes"]["USB"]["f1"] == 1.0
    assert (res["images_labeled"], res["annotations_added"]) == (5, 10)         # m3 found nothing, m6 is approved
    assert res["check"]["stray_removed"] == 1 and res["check"]["ready"] == 3 and res["check"]["fix"] == 3

    img = lambda iid: _image(client, pid, iid)                                    # noqa: E731
    assert [img(i)["status"] for i in (m0, m1, m4)] == ["ready"] * 3
    assert [img(i)["status"] for i in (m2, m3, m5)] == ["fix"] * 3
    assert "USB (1 of 2)" in img(m2)["review_note"] and "missing Board, Battery" in img(m5)["review_note"]
    assert _classes_on(client, pid, m1).count(c["USB"]) == 2                      # the stray was removed
    assert img(m6)["status"] == "approved" and _classes_on(client, pid, m6) == [c["Board"]]
    # SAM's boxes are exactly as they were: same ids, nothing replaced
    for iid in (m0, m1, m2, m3, m4):
        kept = [a["uid"] for a in client.get(f"/api/projects/{pid}/images/{iid}/annotations").json()
                if a["class_id"] != c["USB"]]
        assert kept == [a["uid"] for a in before[iid]]
    usb_box = next(a for a in client.get(f"/api/projects/{pid}/images/{m0}/annotations").json() if a["class_id"] == c["USB"])
    assert (usb_box["source"], usb_box["origin"], usb_box["source_model"]) == ("model", "bootstrap_fill", f"weight:{wid}")
    # people's labeled images are untouched
    assert all(img(i)["status"] == "labeled" for i in human)
    # undo: the added boxes go, the images go back to what they were
    rb = T.rollback_job(pid, job["id"])["data"]
    assert rb["removed"] >= 6
    assert _classes_on(client, pid, m0).count(c["USB"]) == 0 and img(m0)["status"] == "auto"
    assert img(m4)["status"] == "ready" and img(m5)["status"] == "new"
    # the rule check's routing of an image the fill added nothing to goes back too, and its verdict note with it
    assert img(m3)["status"] == "auto" and img(m3)["review_note"] == ""
    assert img(m1)["status"] == "auto"                         # the check removed a stray box of the fill: that is not a later edit
    assert [i for i in (m0, m1, m2, m3, m5) if img(i)["review_note"].startswith("Rule check")] == []


def test_a_class_scored_on_too_few_held_out_objects_is_added_but_marked_unverified(client, monkeypatch, launch):
    monkeypatch.setattr(bootstrap, "MIN_HOLDOUT_OBJECTS", 100)
    pid, c, human, rest, wid = _fill_setup(client, monkeypatch)
    data, job = _run_fill(pid, wid)
    row = job["result"]["classes"]["USB"]
    assert row["unverified"] and "too few to trust" in row["decision"] and row["f1"] == 1.0
    assert job["result"]["added_classes"] == ["USB"] and job["result"]["unverified_classes"] == ["USB"]
    assert "not verified" in client.get(f"/api/projects/{pid}/bootstrap/{data['run_id']}").json()["message"]


def test_fill_skips_a_class_that_scores_badly_on_held_out_images(client, monkeypatch, launch):
    pid, c, human, rest, wid = _fill_setup(client, monkeypatch, holdout_hits=False)
    data, job = _run_fill(pid, wid)
    res = job["result"]
    assert res["classes"]["USB"]["decision"].startswith("not added: held-out F1 0.0")
    assert res["added_classes"] == [] and res["annotations_added"] == 0
    # the rule check still ran and reports the gaps instead of filling them
    assert res["check"]["fix"] >= 5 and res["check"]["ready"] == 0
    assert all(_classes_on(client, pid, i).count(c["USB"]) == 0 for i in rest)


def test_fill_trains_on_people_only_and_skips_the_score_below_ten_images(client, monkeypatch, launch):
    pid, c, human, rest, wid = _fill_setup(client, monkeypatch)
    r = T.start_bootstrap(pid, mode="fill_missing", holdout=False)["data"]
    assert (r["train_images"], r["holdout_images"]) == (13, 0)    # the 12 + the approved one; SAM's images not used
    T.cancel_job(pid, r["job_id"])
    small, cs, *_ = _project(client, human=6)
    r2 = T.start_bootstrap(small, mode="fill_missing")
    assert r2["error"]["code"] == "BOOTSTRAP_NOT_READY"                          # nothing to fill: no unlabeled image
    pid3, c3, h3, rest3 = _project(client, human=6, machine=1)
    _machine(rest3[0], [(c3["Board"], BOARD)])
    r3 = T.start_bootstrap(pid3, mode="fill_missing")["data"]
    assert (r3["train_images"], r3["holdout_images"]) == (6, 0)                  # too few to hold any out


def test_fill_classes_default_and_relabel_mode_points_to_fill(client, launch):
    pid, c, human, rest = _project(client, human=12, machine=2)
    for iid in rest:
        _machine(iid, [(c["Board"], BOARD)])
    for name in c:
        T.set_class_guidelines(pid, c[name], prompts=[name.lower()])
    every = T.start_bootstrap(pid, mode="fill_missing")                # all classes have prompts: all may be filled
    assert every["ok"] and sorted(every["data"]["fill_classes"]) == sorted(c.values())
    T.cancel_job(pid, every["data"]["job_id"])
    assert T.start_bootstrap(pid, mode="fill_missing", fill_class_ids=[999])["error"]["code"] == "CLASS_NOT_IN_PROJECT"
    ok = T.start_bootstrap(pid, mode="fill_missing", fill_class_ids=[c["USB"]])
    assert ok["ok"]
    T.cancel_job(pid, ok["data"]["job_id"])
    assert T.start_bootstrap(pid, mode="nonsense")["error"]["code"] == "INVALID_INPUT"
    client.patch(f"/api/projects/{pid}/images/{rest[0]}", json={"status": "approved"})
    client.patch(f"/api/projects/{pid}/images/{rest[1]}", json={"status": "approved"})
    msg = T.start_bootstrap(pid)["error"]["message"]                              # relabel mode: nothing left
    assert "fill_missing" in msg


# ── coverage ─────────────────────────────────────────────────────────
def test_coverage_names_the_next_step_from_the_projects_state(client, monkeypatch, launch):
    pid, c, human, rest = _project(client, human=3, machine=0)
    first = T.get_coverage(pid)["data"]
    assert first["stage"] == "label_examples" and first["who"] == "person"
    pid, c, human, rest = _project(client, human=12, machine=8)
    assert cov_stage(pid) == "score_prompts"
    for name in ("Board", "Battery"):
        T.set_class_guidelines(pid, c[name], prompts=[name.lower()])
    assert cov_stage(pid) == "find_all"
    for iid in rest:
        _machine(iid, [(c["Board"], BOARD), (c["Battery"], BATTERY)])
    d = T.get_coverage(pid)["data"]
    by = {x["class"]: x for x in d["classes"]}
    assert (by["Board"]["labeled_by"], by["Board"]["state"]) == ("SAM 3 prompt", "covered")
    assert (by["USB"]["labeled_by"], by["USB"]["state"], by["USB"]["your_images"]) == ("you only", "needs_your_labels", 12)
    assert d["needs_your_labels"] == ["USB"] and d["stage"] == "fill" and d["who"] == "agent"
    # only 6 of the 12 are enough once fewer examples exist: too thin → the person is asked
    pid2, c2, h2, r2 = _project(client, human=7, machine=3)
    for name in ("Board", "Battery"):
        T.set_class_guidelines(pid2, c2[name], prompts=[name.lower()])
    for iid in r2:
        _machine(iid, [(c2["Board"], BOARD), (c2["Battery"], BATTERY)])
    d2 = T.get_coverage(pid2)["data"]
    assert d2["stage"] == "label_missing" and "USB" in d2["next_step"] and d2["who"] == "person"
    assert client.get(f"/api/projects/{pid}/quality/coverage").json()["stage"] == "fill"


def test_coverage_never_says_done_while_images_have_no_labels(client):
    pid, c, human, rest = _project(client, human=12, machine=6)
    _machine(rest[0], [(c["Board"], BOARD), (c["Battery"], BATTERY), (c["USB"], USB1)], status="ready")
    # every class has machine boxes, no prompts are saved, no fill is pending — but 5 images are still empty
    d = T.get_coverage(pid)["data"]
    assert d["stage"] != "done" and d["stage"] == "label_rest" and d["who"] == "agent"
    assert "5 image(s) have no labels" in d["next_step"]
    for iid in rest:                                              # approve everything → now it is done
        client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"})
    assert T.get_coverage(pid)["data"]["stage"] == "review"      # the 12 hand-labeled ones are not approved yet
    for iid in human:
        client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"})
    assert T.get_coverage(pid)["data"]["stage"] == "done"


def test_a_failed_scoring_run_does_not_count_as_scored(client):
    pid, c, human, rest = _project(client, human=12, machine=3)
    assert T.get_coverage(pid)["data"]["stage"] == "score_prompts"
    db = SessionLocal()
    try:
        j = jobs.open_job(db, pid, "score_prompts", total=5)
        jobs.close_job(db, j.id, "failed", error="CUDA error")
        db.commit()
    finally:
        db.close()
    assert T.get_coverage(pid)["data"]["stage"] == "score_prompts"      # still the agent's turn, not "label more"


def cov_stage(pid):
    return T.get_coverage(pid)["data"]["stage"]


def test_new_tools_are_registered_with_the_right_permissions():
    assert {"get_coverage", "learn_class_rules", "check_images"} <= set(T.TOOLS)
    assert "get_coverage" in T.READ_ONLY and "check_images" not in T.READ_ONLY and "learn_class_rules" not in T.READ_ONLY


def test_a_size_rule_catches_an_outline_far_from_the_labeled_ones(client):
    """With one class the counts say little; the size of the labeled outlines still does (a background mask, a speck)."""
    pid, (cid,), ids = create_project(client, name="One", classes=("dart",), n_images=14, color_step=11)
    for iid in ids[:10]:
        client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": [
            {"class_id": cid, "kind": "bbox", "data": {"x": 10, "y": 10, "w": 10 + iid % 3, "h": 30}}]})
    good, huge, speck, ok2 = ids[10:]
    _machine(good, [(cid, {"x": 50, "y": 50, "w": 11, "h": 30})])
    _machine(huge, [(cid, {"x": 2, "y": 2, "w": 95, "h": 95})])
    _machine(speck, [(cid, {"x": 50, "y": 50, "w": 2, "h": 2})])
    _machine(ok2, [(cid, {"x": 5, "y": 5, "w": 12, "h": 28})])
    rules = T.learn_class_rules(pid)["data"][0]
    assert rules["area"] and 0 < rules["area"][0] < rules["area"][1] < 0.2
    out = T.check_images(pid)["data"]
    assert out["fix"] == 2 and out["ready"] == 2 and out["problems"] == {"odd size dart": 2}
    img = lambda iid: next(i for i in client.get(f"/api/projects/{pid}/images").json() if i["id"] == iid)    # noqa: E731
    assert img(huge)["status"] == "fix" and "size far from the labeled ones" in img(huge)["review_note"]
    assert img(speck)["status"] == "fix" and "size_outlier" in img(speck)["review_flags"]
    assert img(good)["status"] == "ready" and "With one class only counts and sizes" in img(good)["review_note"]
    # a hand-written range is validated
    assert T.set_class_guidelines(pid, cid, rules={"area": [0.9, 0.1]})["ok"] is False


def test_fill_missing_fills_every_class_when_all_have_prompts(client, monkeypatch, launch):
    """SAM 3 had prompts for every class but found them badly (colours): fill_missing used to refuse; now the
    model may add any class it scores well on, next to SAM's objects."""
    pid, c, human, rest, wid = _fill_setup(client, monkeypatch)
    T.set_class_guidelines(pid, c["USB"], prompts=["usb port"])
    r = T.start_bootstrap(pid, mode="fill_missing")
    assert r["ok"], r
    assert sorted(r["data"]["fill_classes"]) == sorted(c.values())
    T.cancel_job(pid, r["data"]["job_id"])
    assert T.start_bootstrap(pid, mode="fill_missing", fill_class_ids=[c["USB"]])["data"]["fill_classes"] == [c["USB"]]


def test_a_relabel_round_says_it_keeps_sam_predictions_and_can_replace_them(client, monkeypatch, launch):
    pid, c, human, rest, wid = _fill_setup(client, monkeypatch)            # 4 machine images hold SAM-made boxes
    db = SessionLocal()
    try:
        for a in db.query(Annotation).filter(Annotation.source == "model").all():
            a.origin = "sam"
        db.commit()
    finally:
        db.close()
    r = T.start_bootstrap(pid)
    assert r["ok"] and any("replace_other_tools" in w for w in r["warnings"])
    kept = r["data"]["target_images"]
    T.cancel_job(pid, r["data"]["job_id"])
    r2 = T.start_bootstrap(pid, replace_other_tools=True)
    assert r2["ok"] and r2["data"]["target_images"] > kept and not any("replace_other_tools" in w for w in (r2.get("warnings") or []))


def test_pick_route_keeps_the_better_source_per_class_and_rolls_back(client, monkeypatch, launch):
    """SAM 3 finds the board well and the battery not at all; the model finds battery and USB. Per class the better
    source wins: Board stays SAM's, Battery moves to the model (SAM's battery boxes are replaced), USB is added."""
    from backend.services import sam
    pid, c, human, rest, wid = _fill_setup(client, monkeypatch)
    m0 = rest[0]
    _machine(m0, [], status="auto")
    usb = lambda box: {"class_name": "USB", "kind": "bbox", "data": box, "confidence": 0.9}   # noqa: E731
    bat = {"class_name": "Battery", "kind": "bbox", "data": dict(BATTERY), "confidence": 0.9}
    monkeypatch.setattr(inference, "predict", lambda model, path, task, conf, iou, device, db:
                        [usb(USB1), usb(USB2), dict(bat)])
    monkeypatch.setattr(sam, "predict_phrases", lambda path, model, phrases, conf=0.4, device="auto", simplify=0.008:
                        {"board": [{"bbox": dict(BOARD), "score": 0.9}], "battery": [{"bbox": {"x": 70, "y": 70, "w": 20, "h": 20}, "score": 0.9}]})
    monkeypatch.setattr(sam, "release_gpu", lambda: None)
    before = client.get(f"/api/projects/{pid}/images/{m0}/annotations").json()
    data, job = _run_fill(pid, wid, pick_route=True)
    assert sorted(data["fill_classes"]) == sorted(c.values())
    res = job["result"]["classes"]
    assert (res["Board"]["route"], res["Battery"]["route"], res["USB"]["route"]) == ("sam", "model", "model")
    assert res["Battery"]["sam_f1"] == 0.0 and res["Battery"]["f1"] == 1.0 and job["result"]["replaced_classes"] == ["Battery"]
    after = client.get(f"/api/projects/{pid}/images/{m0}/annotations").json()
    bats = [a for a in after if a["class_id"] == c["Battery"]]
    assert len(bats) == 1 and bats[0]["origin"] == "bootstrap_fill"                 # SAM's battery replaced, not doubled
    assert [a["origin"] for a in after if a["class_id"] == c["Board"]] == ["sam"]     # SAM keeps the board
    assert all(a["source"] == "manual" for h in human for a in client.get(f"/api/projects/{pid}/images/{h}/annotations").json())
    T.rollback_job(pid, job["id"])
    back = client.get(f"/api/projects/{pid}/images/{m0}/annotations").json()
    assert sorted((a["class_id"], a["origin"]) for a in back) == sorted((a["class_id"], a["origin"]) for a in before)
