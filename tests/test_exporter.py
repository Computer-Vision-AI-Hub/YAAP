"""Dataset version generation — YOLO layout, and the additive COCO layout
fix (a "coco" version must stay trainable in-platform too, see
backend/services/exporter.py)."""
from pathlib import Path

from conftest import make_png_bytes


def _annotated_project(client, task_type="detect", n_images=3):
    pid = client.post("/api/projects", json={"name": "P", "task_type": task_type}).json()["id"]
    cid = client.post(f"/api/projects/{pid}/classes", json={"name": "cat"}).json()["id"]
    image_ids = []
    for i in range(n_images):
        files = [("files", (f"img{i}.png", make_png_bytes(100, 100), "image/png"))]
        iid = client.post(f"/api/projects/{pid}/images", files=files).json()["created"][0]["id"]
        kind = "polygon" if task_type == "segment" else "bbox"
        data = ({"points": [[10, 10], [50, 10], [50, 50], [10, 50]]} if kind == "polygon"
                else {"x": 10, "y": 10, "w": 30, "h": 20})
        client.put(f"/api/projects/{pid}/images/{iid}/annotations",
                   json={"annotations": [{"class_id": cid, "kind": kind, "data": data}]})
        client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"})
        image_ids.append(iid)
    return pid, cid, image_ids


def _create_version(client, pid, **cfg):
    r = client.post(f"/api/projects/{pid}/versions", json={"name": "v1", **cfg})
    assert r.status_code == 200
    vid = r.json()["id"]
    v = client.get(f"/api/projects/{pid}/versions").json()[0]
    assert v["id"] == vid
    return v


def _version_dir(pid, vid):
    from backend.config import DATA_DIR
    return Path(DATA_DIR) / "projects" / str(pid) / "versions" / f"v{vid}"


def test_yolo_export_builds_data_yaml_and_labels(client):
    pid, cid, _ = _annotated_project(client)
    v = _create_version(client, pid, format="yolo")
    assert v["status"] == "ready"
    assert v["stats"]["format"] == "yolo"

    vdir = _version_dir(pid, v["id"])
    assert (vdir / "data.yaml").exists()
    label_files = list((vdir / "train" / "labels").glob("*.txt")) + \
        list((vdir / "val" / "labels").glob("*.txt")) + \
        list((vdir / "test" / "labels").glob("*.txt"))
    assert label_files
    line = label_files[0].read_text().strip()
    parts = line.split()
    assert parts[0] == "0"                                    # first (only) class index
    assert len(parts) == 5                                    # class cx cy w h
    # bbox (10,10,30,20) on a 100x100 image -> cx=(10+15)/100, cy=(10+10)/100
    assert abs(float(parts[1]) - 0.25) < 1e-4
    assert abs(float(parts[2]) - 0.20) < 1e-4


def test_coco_export_is_additive_not_exclusive(client):
    """The bug we fixed: a 'coco' version must still contain a working
    data.yaml + images/labels (so it trains in-platform), plus the COCO
    json+flat-images layout on top — not one or the other."""
    pid, cid, _ = _annotated_project(client)
    v = _create_version(client, pid, format="coco")
    assert v["status"] == "ready", v["stats"]
    assert v["stats"]["format"] == "coco"

    vdir = _version_dir(pid, v["id"])
    # YOLO layout must exist regardless of format=coco
    assert (vdir / "data.yaml").exists()
    yolo_splits = [s for s in ("train", "val", "test") if (vdir / s / "images").exists()]
    assert yolo_splits
    for s in yolo_splits:
        assert list((vdir / s / "images").glob("*.jpg"))
        assert list((vdir / s / "labels").glob("*.txt"))

    # COCO layout must ALSO exist, flat images + json per split
    coco_splits = [s for s in ("train", "val", "test") if (vdir / s / "_annotations.coco.json").exists()]
    assert coco_splits
    for s in coco_splits:
        assert list((vdir / s).glob("*.jpg"))   # flat, not under images/


def test_coco_json_content_matches_annotations(client):
    pid, cid, _ = _annotated_project(client, n_images=1)
    # force everything into train, and keep the default 640 resize from
    # rescaling our 100x100 source image (which would scale the bbox too)
    v = _create_version(client, pid, format="coco", splits={"train": 1, "val": 0, "test": 0},
                        preprocess={"resize": 100, "mode": "stretch", "grayscale": False})
    vdir = _version_dir(pid, v["id"])

    import json
    coco = json.loads((vdir / "train" / "_annotations.coco.json").read_text())
    assert len(coco["images"]) == 1
    assert len(coco["annotations"]) == 1
    assert coco["categories"] == [{"id": 1, "name": "cat", "supercategory": "none"}]
    assert coco["annotations"][0]["category_id"] == 1
    assert coco["annotations"][0]["bbox"] == [10, 10, 30, 20]


def test_coco_format_rejected_for_classify_projects(client):
    pid, _, _ = _annotated_project(client, task_type="classify", n_images=0)
    r = client.post(f"/api/projects/{pid}/versions", json={"name": "v1", "format": "coco"})
    assert r.status_code == 200          # version row is created...
    v = client.get(f"/api/projects/{pid}/versions").json()[0]
    assert v["status"] == "failed"       # ...but the background build rejects it
    assert "classif" in v["stats"]["error"].lower()


def test_segment_task_writes_polygon_labels(client):
    pid, cid, _ = _annotated_project(client, task_type="segment", n_images=1)
    v = _create_version(client, pid, format="yolo")
    vdir = _version_dir(pid, v["id"])
    label_files = [f for s in ("train", "val", "test") for f in (vdir / s / "labels").glob("*.txt")]
    line = label_files[0].read_text().strip().split()
    assert line[0] == "0"
    assert len(line) == 1 + 4 * 2        # class + 4 (x,y) pairs for the square polygon


def test_no_approved_images_raises(client):
    pid = client.post("/api/projects", json={"name": "P"}).json()["id"]
    client.post(f"/api/projects/{pid}/classes", json={"name": "cat"})
    r = client.post(f"/api/projects/{pid}/versions", json={"name": "v1"})
    vid = r.json()["id"]
    v = client.get(f"/api/projects/{pid}/versions").json()[0]
    assert v["id"] == vid
    assert v["status"] == "failed"
    assert "no approved images" in v["stats"]["error"].lower()


def test_coco_area_of_an_outline_is_the_outlines_area(client):
    import json
    pid, cid, _ = _annotated_project(client, task_type="segment", n_images=1)       # a 40 x 40 square
    v = _create_version(client, pid, format="coco", splits={"train": 1, "val": 0, "test": 0},
                        preprocess={"resize": 100, "mode": "stretch", "grayscale": False})
    coco = json.loads((_version_dir(pid, v["id"]) / "train" / "_annotations.coco.json").read_text())
    a = coco["annotations"][0]
    assert a["area"] == 1600 and a["bbox"] == [10, 10, 40, 40]
    # a triangle: half of its bounding box
    pid, cid, (iid,) = _annotated_project(client, task_type="segment", n_images=1)
    client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": [
        {"class_id": cid, "kind": "polygon", "data": {"points": [[10, 10], [50, 10], [10, 50]]}}]})
    client.patch(f"/api/projects/{pid}/images/{iid}", json={"status": "approved"})
    v = _create_version(client, pid, format="coco", splits={"train": 1, "val": 0, "test": 0},
                        preprocess={"resize": 100, "mode": "stretch", "grayscale": False})
    coco = json.loads((_version_dir(pid, v["id"]) / "train" / "_annotations.coco.json").read_text())
    assert coco["annotations"][0]["area"] == 800 and coco["annotations"][0]["bbox"] == [10, 10, 40, 40]


def test_flipped_and_rotated_copies_keep_polygons_exact():
    """The augmentation library counts a keypoint as a pixel index (x -> w-1-x); YAAP's outlines are continuous (x -> w-x)."""
    import albumentations as A
    import numpy as np

    from backend.services import augmenter
    img = np.zeros((60, 100, 3), dtype=np.uint8)                              # 100 wide, 60 high
    ann = [{"kind": "polygon", "class_id": 1, "data": {"points": [[10, 5], [40, 5], [40, 20], [10, 20]]}}]
    pipe = augmenter.compose_staged([], [A.HorizontalFlip(p=1)])
    _, out = augmenter.apply(pipe, img, ann)
    assert out[0]["data"]["points"] == [[90, 5], [60, 5], [60, 20], [90, 20]]
    pipe = augmenter.compose_staged([], [A.VerticalFlip(p=1)])
    _, out = augmenter.apply(pipe, img, ann)
    assert out[0]["data"]["points"] == [[10, 55], [40, 55], [40, 40], [10, 40]]
    pipe = augmenter.compose_staged([A.Resize(30, 50)], [A.HorizontalFlip(p=1)])   # a resize stays exact (x * 0.5)
    _, out = augmenter.apply(pipe, img, ann)
    assert out[0]["data"]["points"] == [[45, 2.5], [30, 2.5], [30, 10], [45, 10]]
    # a point on the right / bottom edge is kept there
    edge = [{"kind": "polygon", "class_id": 1, "data": {"points": [[0, 0], [100, 0], [100, 60], [0, 60]]}}]
    _, out = augmenter.apply(augmenter.compose_staged([A.Resize(60, 100)], [A.HorizontalFlip(p=1)]), img, edge)
    assert sorted(out[0]["data"]["points"]) == [[0, 0], [0, 60], [100, 0], [100, 60]]
