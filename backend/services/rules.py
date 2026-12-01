"""Label rules learned from what people labeled: how many of a class an image usually has, whether
it is always present, and whether it always sits inside another class (a USB port inside the board).
They let a machine-labeled image be checked without anyone looking at it — a box outside the board
is a stray, a missing required class is a gap — and they are stored per class so a person can edit them."""
from __future__ import annotations

import json
from collections import defaultdict

from ..db import ImageAsset, LabelClass, Project
from . import geometry, jobs, status

HUMAN_STATUSES = status.PERSON    # a person made or checked these
MIN_IMAGES = 5            # fewer labeled images say nothing about "usually"
REQUIRED_RATE = 0.9       # in at least this share of labeled images → expected on every image
INSIDE_RATE = 0.9         # at least this share of a class's boxes lie inside the other class's box
MIN_BOXES_FOR_INSIDE = 5
MIN_OBJECTS_FOR_SIZE = 8  # fewer labeled objects of a class say nothing about its size
SIZE_MARGIN = (0.4, 2.5)  # the learned range is the labeled min / max, widened by this: only gross outliers count


class RulesError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def reference(project: Project) -> list[ImageAsset]:
    """The images rules are learned from: a person's, with at least one box."""
    return [im for im in project.images if im.status in HUMAN_STATUSES and im.annotations
            and any(jobs.box_of(a.kind, a.data_obj) for a in im.annotations)]


def shape_area_fraction(kind: str, data: dict, width: int, height: int) -> float | None:
    """The area of an outline (or box) as a share of the image — comparable between images of different sizes."""
    if not width or not height:
        return None
    if kind == "polygon" and data.get("points"):
        a = geometry.area(data["points"])
    elif kind == "bbox":
        a = data["w"] * data["h"]
    else:
        return None
    return a / (width * height)


def _center_in(box: dict, outer: dict) -> bool:
    cx, cy = box["x"] + box["w"] / 2, box["y"] + box["h"] / 2
    return outer["x"] <= cx <= outer["x"] + outer["w"] and outer["y"] <= cy <= outer["y"] + outer["h"]


def learn(project: Project) -> dict[int, dict]:
    """→ {class_id: rules}. Raises RulesError with fewer than MIN_IMAGES labeled images."""
    if project.task_type == "classify":
        raise RulesError("NOT_FOR_CLASSIFY", "Rules describe boxes and outlines, not image classes.")
    refs = reference(project)
    if len(refs) < MIN_IMAGES:
        raise RulesError("NOT_ENOUGH_EXAMPLES",
                         f"Rules need at least {MIN_IMAGES} labeled images ({len(refs)} so far).")
    per_image: dict[int, dict[int, list[dict]]] = {}
    for im in refs:
        boxes = defaultdict(list)
        for a in im.annotations:
            b = jobs.box_of(a.kind, a.data_obj)
            if b:
                boxes[a.class_id].append(b)
        per_image[im.id] = boxes
    n = len(refs)
    mean_area = {}
    for c in project.classes:
        areas = [b["w"] * b["h"] for boxes in per_image.values() for b in boxes.get(c.id, [])]
        mean_area[c.id] = sum(areas) / len(areas) if areas else 0.0
    out = {}
    for c in project.classes:
        counts = [len(boxes[c.id]) for boxes in per_image.values() if boxes.get(c.id)]
        rate = len(counts) / n
        rule = {"learned_from": n, "images_with": len(counts), "present_rate": round(rate, 3),
                "required": bool(counts) and rate >= REQUIRED_RATE,
                "count": [min(counts), max(counts)] if counts else None, "inside": None}
        sizes = [f for im in refs for a in im.annotations if a.class_id == c.id
                 for f in [shape_area_fraction(a.kind, a.data_obj, im.width, im.height)] if f]
        if len(sizes) >= MIN_OBJECTS_FOR_SIZE:
            rule["area"] = [round(min(sizes) * SIZE_MARGIN[0], 8), round(min(1.0, max(sizes) * SIZE_MARGIN[1]), 8)]
        total = sum(counts)
        if total >= MIN_BOXES_FOR_INSIDE:
            best = None                        # the outermost class that holds (almost) all of this one's boxes
            for other in project.classes:
                if other.id == c.id or mean_area[other.id] <= mean_area[c.id]:
                    continue
                inside = sum(1 for boxes in per_image.values() for b in boxes.get(c.id, [])
                             if any(_center_in(b, o) for o in boxes.get(other.id, [])))
                if inside / total >= INSIDE_RATE and (best is None or mean_area[other.id] > mean_area[best]):
                    best = other.id
            rule["inside"] = best
        out[c.id] = rule
    return out


def get(c: LabelClass) -> dict:
    try:
        v = json.loads(c.rules or "{}")
    except ValueError:
        return {}
    return v if isinstance(v, dict) else {}


def save(project: Project, rules: dict[int, dict]):
    by_id = {c.id: c for c in project.classes}
    for cid, r in rules.items():
        if cid in by_id:
            by_id[cid].rules = json.dumps(r)


def ensure(project: Project) -> dict[int, dict]:
    """Rules as stored; learned (and saved) first if no class has any yet."""
    stored = {c.id: get(c) for c in project.classes}
    if any(stored.values()):
        return stored
    learned = learn(project)
    save(project, learned)
    return learned


def normalize(project: Project, raw: dict, current: dict | None = None) -> dict:
    """A hand-written rule, checked: required (bool), count ([min, max] ints), inside (a class id of this
    project, or null). Anything else is refused. Keys not given keep their current value."""
    known = {c.id for c in project.classes}
    out = dict(current or {})
    for k, v in raw.items():
        if k == "required":
            if not isinstance(v, bool):
                raise RulesError("INVALID_INPUT", "rules.required must be true or false.")
            out[k] = v
        elif k == "count":
            if v is None:
                out[k] = None
            elif (not isinstance(v, (list, tuple)) or len(v) != 2 or not all(isinstance(x, int) and not isinstance(x, bool)
                                                                            and x >= 0 for x in v) or v[0] > v[1]):
                raise RulesError("INVALID_INPUT", "rules.count must be [min, max] with 0 ≤ min ≤ max.")
            else:
                out[k] = [int(v[0]), int(v[1])]
        elif k == "inside":
            if v is not None and v not in known:
                raise RulesError("CLASS_NOT_IN_PROJECT", f"rules.inside: class {v} is not in this project.")
            out[k] = v
        elif k == "area":
            if v is None:
                out[k] = None
            elif (not isinstance(v, (list, tuple)) or len(v) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, float))
                                                                         for x in v)
                  or not 0 <= v[0] <= v[1] <= 1):
                raise RulesError("INVALID_INPUT", "rules.area must be [min, max] as shares of the image, 0 ≤ min ≤ max ≤ 1.")
            else:
                out[k] = [float(v[0]), float(v[1])]
        else:
            raise RulesError("INVALID_INPUT", f"Unknown rule “{k}”. Use required, count, inside, area.")
    return out


def describe(project: Project) -> list[dict]:
    """The rules with class names, for people and agents."""
    names = {c.id: c.name for c in project.classes}
    out = []
    for c in project.classes:
        r = get(c)
        out.append({"class_id": c.id, "class": c.name, **r,
                    "inside_class": names.get(r.get("inside")) if r.get("inside") else None})
    return out
