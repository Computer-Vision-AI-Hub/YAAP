

def test_touching_the_border_is_not_suspect_when_people_do_it_too(client):
    from conftest import create_project

    from backend.services import quality
    pid, (cid,), ids = create_project(client, classes=("dart",), n_images=14, color_step=11)
    edge = {"x": 0, "y": 20, "w": 30, "h": 30}
    inside = {"x": 30, "y": 30, "w": 20, "h": 20}
    for k, iid in enumerate(ids[:10]):           # 4 of 10 person-made boxes touch the frame: objects the camera cuts off
        client.put(f"/api/projects/{pid}/images/{iid}/annotations", json={"annotations": [
            {"class_id": cid, "kind": "bbox", "data": edge if k < 4 else inside}]})
    from backend.db import ImageAsset, Project, SessionLocal
    from backend.services import annotations as ann_svc
    db = SessionLocal()
    try:
        im = db.get(ImageAsset, ids[12])
        ann_svc.add(db, im.id, cid, "bbox", edge, actor="job", confidence=0.9)
        db.commit()
        db.refresh(im)
        stats = quality._stats(db.get(Project, pid))
        assert cid in stats["edge_ok"]
        assert "edge_truncated" not in quality.image_flags(im, {}, stats)
        assert "edge_truncated" in quality.image_flags(im, {}, {**stats, "edge_ok": set()})     # without the rule it is flagged
    finally:
        db.close()
