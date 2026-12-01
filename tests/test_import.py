"""Dataset zip import — Roboflow-style YOLO exports."""
import io
import zipfile

import pytest
from conftest import make_png_bytes

SEG_LINE = "0 0.1 0.2 0.5 0.2 0.5 0.6 0.1 0.6\n"   # polygon
BOX_LINE = "0 0.5 0.5 0.4 0.2\n"                  # cx cy w h


def _roboflow_zip(label_line):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("data.yaml", "nc: 1\nnames: ['dart']\n")
        for split in ("train", "valid"):
            zf.writestr(f"{split}/images/{split}1.png", make_png_bytes(100, 50))
            zf.writestr(f"{split}/labels/{split}1.txt", label_line)
    return buf.getvalue()


def _import(client, task, label_line):
    pid = client.post("/api/projects", json={"name": "P", "task_type": task}).json()["id"]
    r = client.post(f"/api/projects/{pid}/import",
                    files={"file": ("d.zip", _roboflow_zip(label_line), "application/zip")})
    assert r.status_code == 200
    ims = client.get(f"/api/projects/{pid}/images").json()
    anns = client.get(f"/api/projects/{pid}/images/{ims[0]['id']}/annotations").json()
    return ims, anns


def test_roboflow_valid_folder_maps_to_val_split(client):
    ims, _ = _import(client, "segment", SEG_LINE)
    assert sorted(i["split"] for i in ims) == ["train", "val"]
    assert all(i["status"] == "labeled" for i in ims)


def test_polygons_become_boxes_in_detect_project(client):
    _, anns = _import(client, "detect", SEG_LINE)
    assert len(anns) == 1 and anns[0]["kind"] == "bbox"
    assert anns[0]["data"] == pytest.approx({"x": 10, "y": 10, "w": 40, "h": 20})


def test_boxes_become_rectangles_in_segment_project(client):
    _, anns = _import(client, "segment", BOX_LINE)
    assert len(anns) == 1 and anns[0]["kind"] == "polygon"
    flat = [v for pt in anns[0]["data"]["points"] for v in pt]
    assert flat == pytest.approx([30, 20, 70, 20, 70, 30, 30, 30])


def test_unusable_label_lines_are_skipped_and_reported(client):
    """nan / zero-size / outside-the-image lines must not be stored: they broke every read of the project."""
    lines = ("0 nan 0.5 0.2 0.2\n0 0.5 0.5 0 0\n0 1.5 0.5 0.2 0.2\n0 0.5 0.5 inf 0.2\n"
             "0 0.95 0.5 0.2 0.2\n" + BOX_LINE)                       # the last two are fine (one is clipped)
    pid = client.post("/api/projects", json={"name": "P", "task_type": "detect"}).json()["id"]
    r = client.post(f"/api/projects/{pid}/import",
                    files={"file": ("d.zip", _roboflow_zip(lines), "application/zip")})
    assert r.status_code == 200
    assert r.json()["label_lines_skipped"] == 8                       # 4 bad lines x 2 images
    ims = client.get(f"/api/projects/{pid}/images").json()
    for im in ims:
        a = client.get(f"/api/projects/{pid}/images/{im['id']}/annotations")
        assert a.status_code == 200 and len(a.json()) == 2
        for x in a.json():
            d = x["data"]
            assert d["w"] > 0 and d["h"] > 0 and d["x"] + d["w"] <= 100.001
    assert client.get(f"/api/projects/{pid}/quality/health").status_code == 200
    assert client.get(f"/api/projects/{pid}/quality/coverage").status_code == 200
