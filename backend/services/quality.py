"""Where a reviewer should look first, and why: machine-readable flags per image, a
priority built from them, and the project health report. Needs no ground truth."""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict

from ..db import ImageAsset, Project
from . import jobs, status

# flag → how much it raises priority (0..1). Flags a model/agent sets elsewhere keep their place here.
FLAGS = {
    "invalid_geometry": 1.0,     # outside the image, or degenerate
    "agent_doubt": 0.9,          # an agent said so, with a note
    "model_disagree": 0.7,
    "box_mask_mismatch": 0.6,
    "overlap_dup": 0.6,          # two same-class shapes on one object
    "low_conf": 0.5,
    "count_outlier": 0.4,
    "size_outlier": 0.4,
    "below_min_size": 0.4,       # smaller than the class's size floor
    "aspect_outlier": 0.3,
    "tta_unstable": 0.5,
    "mask_fragmented": 0.4,
    "edge_truncated": 0.2,
    "nothing_found": 0.3,
    "dup_inconsistent": 0.5,
    "missing_class": 0.8,        # a class every labeled image has is absent here (services/checks.py)
    "extra_boxes": 0.6,          # more boxes of a class than any labeled image has
    "stray_removed": 0.3,        # a box outside the class it always sits in was removed
}
KEPT = ("agent_doubt", "model_disagree", "box_mask_mismatch", "tta_unstable", "mask_fragmented",
        "nothing_found", "dup_inconsistent", "missing_class", "extra_boxes", "stray_removed")  # set by others —
# validation doesn't clear them
LOW_CONF = 0.5
DUP_IOU = 0.9
MIN_SAMPLES = 20              # a class/project needs this many objects/images before "outlier" means anything
SIZE_BUCKETS = (("tiny (<16 px)", 16), ("small (<32 px)", 32), ("medium (<96 px)", 96), ("large", 10 ** 9))


def flags_of(im: ImageAsset) -> list[str]:
    try:
        v = json.loads(im.review_flags or "[]")
    except ValueError:
        return []
    return [f for f in v if isinstance(f, str)] if isinstance(v, list) else []


def priority(flags: list[str], min_conf: float | None = None) -> float:
    miss = 1.0
    for f in set(flags):
        miss *= 1.0 - FLAGS.get(f, 0.3)
    p = 1.0 - miss
    if min_conf is not None:                      # among equals, the least confident first
        p = p + (1.0 - p) * 0.2 * (1.0 - max(0.0, min(1.0, min_conf)))
    return round(p, 4)


def set_flags(im: ImageAsset, flags: list[str]):
    flags = sorted(set(flags))
    conf = [a.confidence for a in im.annotations if a.source != "manual"]
    im.review_flags = json.dumps(flags)
    im.review_priority = priority(flags, min(conf) if conf else None) if (flags or conf) else 0.0


EDGE_MIN_SHAPES, EDGE_OK_SHARE = 5, 0.2


def _touches_edge(b: dict, im: ImageAsset) -> bool:
    return b["x"] <= 1 or b["y"] <= 1 or b["x"] + b["w"] >= im.width - 1 or b["y"] + b["h"] >= im.height - 1


def _stats(project: Project) -> dict:
    areas, counts = defaultdict(list), []
    for im in project.images:
        n = 0
        for a in im.annotations:
            b = jobs.box_of(a.kind, a.data_obj)
            if b:
                areas[a.class_id].append(b["w"] * b["h"])
                n += 1
        if n:
            counts.append(n)
    # a class whose person-made shapes often touch the border (objects the camera frame cuts off) is not suspect for it
    touching, made = defaultdict(int), defaultdict(int)
    for im in project.images:
        if im.status not in status.PERSON or not im.width:
            continue
        for a in im.annotations:
            b = jobs.box_of(a.kind, a.data_obj)
            if b and a.source == "manual":
                made[a.class_id] += 1
                touching[a.class_id] += _touches_edge(b, im)
    edge_ok = {c for c, n in made.items() if n >= EDGE_MIN_SHAPES and touching[c] / n >= EDGE_OK_SHARE}
    return {"edge_ok": edge_ok, "median_area": {c: statistics.median(v) for c, v in areas.items() if len(v) >= MIN_SAMPLES},
            "count_mean": statistics.fmean(counts) if len(counts) >= MIN_SAMPLES else None,
            "count_sd": statistics.pstdev(counts) if len(counts) >= MIN_SAMPLES else None}


def image_flags(im: ImageAsset, classes: dict, stats: dict, low_conf: float = LOW_CONF) -> list[str]:
    """Structural and statistical checks on one image's annotations."""
    out = set()
    boxes = []
    for a in im.annotations:
        b = jobs.box_of(a.kind, a.data_obj)
        if b is None:
            continue
        x, y, w, h = b["x"], b["y"], b["w"], b["h"]
        if w < 1 or h < 1 or (im.width and (x < -2 or y < -2 or x + w > im.width + 2 or y + h > im.height + 2)):
            out.add("invalid_geometry")
        elif im.width and _touches_edge(b, im) and a.class_id not in stats.get("edge_ok", ()):
            out.add("edge_truncated")
        if a.source != "manual" and a.confidence < low_conf:
            out.add("low_conf")
        cls = classes.get(a.class_id)
        if cls is not None and cls.min_size_px and min(w, h) < cls.min_size_px:
            out.add("below_min_size")
        med = stats["median_area"].get(a.class_id)
        if med and (w * h > med * 12 or w * h < med / 12):
            out.add("size_outlier")
        boxes.append((a.class_id, b))
    for i in range(len(boxes)):
        for k in range(i + 1, len(boxes)):
            if boxes[i][0] == boxes[k][0] and jobs.iou(boxes[i][1], boxes[k][1]) >= DUP_IOU:
                out.add("overlap_dup")
    if stats["count_mean"] is not None and boxes and \
            abs(len(boxes) - stats["count_mean"]) > 3 * max(stats["count_sd"], 1.0):
        out.add("count_outlier")
    return sorted(out)


def run_validation(db, project: Project, image_ids: list[int] | None = None,
                   statuses: list[str] | None = None, low_conf: float = LOW_CONF) -> dict:
    """Recompute flags and priority. Flags set by an agent or a model stay."""
    classes = {c.id: c for c in project.classes}
    stats = _stats(project)
    wanted = set(image_ids or [])
    by_flag, n, flagged = Counter(), 0, 0
    for im in project.images:
        if (wanted and im.id not in wanted) or (statuses and im.status not in statuses):
            continue
        keep = [f for f in flags_of(im) if f in KEPT]
        flags = sorted(set(keep) | set(image_flags(im, classes, stats, low_conf))) if im.annotations else keep
        set_flags(im, flags)
        n += 1
        flagged += bool(flags)
        by_flag.update(flags)
    jobs.emit(db, project.id, "validation.done", f"Validated {n} image(s): {flagged} flagged",
              data={"by_flag": dict(by_flag)})
    db.commit()
    return {"validated": n, "flagged": flagged, "by_flag": dict(by_flag)}


def review_queue(db, project: Project, *, statuses: list[str] | None = None, flag: str = "",
                 limit: int = 50, offset: int = 0) -> dict:
    """Images still waiting for a verdict, most doubtful first."""
    statuses = statuses or ["auto", "ready", "fix"]
    rows = [im for im in project.images if im.status in statuses and (not flag or flag in flags_of(im))]
    rows.sort(key=lambda im: (-(im.review_priority or 0.0), im.id))
    page = rows[offset:offset + limit]
    return {"total": len(rows), "images": [summary(im) for im in page],
            "next_offset": offset + limit if offset + limit < len(rows) else None}


def summary(im: ImageAsset) -> dict:
    """One line about an image — ids and counts, never geometry."""
    conf = [a.confidence for a in im.annotations if a.source != "manual"]
    return {"id": im.id, "filename": im.filename, "status": im.status, "width": im.width, "height": im.height,
            "annotations": len(im.annotations), "min_conf": round(min(conf), 3) if conf else None,
            "priority": im.review_priority or 0.0, "flags": flags_of(im), "note": im.review_note or "",
            "split": im.split or ""}


def dataset_health(db, project: Project) -> dict:
    """The first thing to read about a project: size, statuses, class balance, object
    sizes, who made the labels, and what is missing."""
    classes = {c.id: c for c in project.classes}
    status_n, source_n, flag_n = Counter(), Counter(), Counter()
    per_class, per_class_images, sizes, per_image = Counter(), Counter(), Counter(), []
    for im in project.images:
        status_n[im.status] += 1
        flag_n.update(flags_of(im))
        seen = set()
        for a in im.annotations:
            per_class[a.class_id] += 1
            seen.add(a.class_id)
            source_n[a.source] += 1
            b = jobs.box_of(a.kind, a.data_obj)
            if b:
                side = min(b["w"], b["h"])
                sizes[next(name for name, top in SIZE_BUCKETS if side < top)] += 1
        for c in seen:
            per_class_images[c] += 1
        if im.annotations:
            per_image.append(len(im.annotations))
    total_obj = sum(per_class.values())
    warnings = []
    for c in project.classes:
        if not (c.description or "").strip():
            warnings.append(f"Class “{c.name}” has no description — say what counts and what doesn't.")
        if 0 < per_class[c.id] < 30:
            warnings.append(f"Class “{c.name}” has only {per_class[c.id]} object(s).")
        if per_class[c.id] == 0:
            warnings.append(f"Class “{c.name}” has no objects yet.")
    if not (project.guidelines or "").strip():
        warnings.append("The project has no labeling guidelines.")
    if total_obj and sizes["tiny (<16 px)"] / total_obj > 0.3:
        warnings.append("Over 30% of objects are under 16 px — consider tiled inference / a larger image size.")
    return {
        "images": len(project.images), "by_status": dict(status_n),
        "objects": total_obj, "by_source": dict(source_n),
        "classes": [{"id": c.id, "name": c.name, "objects": per_class[c.id], "images": per_class_images[c.id],
                     "has_description": bool((c.description or "").strip())} for c in project.classes],
        "objects_per_image": {"mean": round(statistics.fmean(per_image), 2) if per_image else 0,
                              "max": max(per_image) if per_image else 0,
                              "labeled_images": len(per_image)},
        "object_sizes": {name: sizes[name] for name, _ in SIZE_BUCKETS},
        "flags": dict(flag_n), "warnings": warnings,
        "unknown_class_annotations": sum(n for c, n in per_class.items() if c not in classes),
    }
