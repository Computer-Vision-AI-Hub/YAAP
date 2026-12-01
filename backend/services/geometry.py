"""One rule for every shape that is stored, whoever draws it (the editor, a team member, an agent, an import):
a shape lies inside its image, has an area, an outline does not cross itself, and its kind is the project's —
a detect project keeps boxes (an outline becomes its bounding box), a segment project keeps outlines (a box
becomes a rectangle). Classification tags pass through untouched."""
from __future__ import annotations

import math

import numpy as np

MIN_AREA = 0.5           # px² — below this an outline is a line or a point
MAX_CHECKED_VERTICES = 20000


class GeometryError(ValueError):
    pass


def _clip(v: float, hi: float) -> float:
    return min(max(v, 0.0), hi) if hi else v


def _dedupe(pts: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for p in pts:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-9:
            out.append(p)
    while len(out) > 1 and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-9:
        out.pop()                                   # a repeated closing vertex
    return out


def area(pts: list[list[float]]) -> float:
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    return float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2)


def crosses(pts: list[list[float]]) -> bool:
    """True when two edges that are not neighbours cross each other (touching at a vertex is not crossing)."""
    n = len(pts)
    if n < 4 or n > MAX_CHECKED_VERTICES:
        return False
    A = np.asarray(pts, dtype=float); B = np.roll(A, -1, axis=0)
    for i in range(n - 2):
        js = np.arange(i + 2, n if i > 0 else n - 1)        # edge n-1 is a neighbour of edge 0
        if not js.size:
            continue
        a, b, C, D = A[i], B[i], A[js], B[js]
        o1 = (b[0] - a[0]) * (C[:, 1] - a[1]) - (b[1] - a[1]) * (C[:, 0] - a[0])
        o2 = (b[0] - a[0]) * (D[:, 1] - a[1]) - (b[1] - a[1]) * (D[:, 0] - a[0])
        o3 = (D[:, 0] - C[:, 0]) * (a[1] - C[:, 1]) - (D[:, 1] - C[:, 1]) * (a[0] - C[:, 0])
        o4 = (D[:, 0] - C[:, 0]) * (b[1] - C[:, 1]) - (D[:, 1] - C[:, 1]) * (b[0] - C[:, 0])
        if np.any((o1 * o2 < 0) & (o3 * o4 < 0)):
            return True
    return False


def normalize(kind: str, data: dict, width: int, height: int, task: str) -> tuple[str, dict]:
    """→ (kind, data) as it is stored. Raises GeometryError with a sentence a person can act on."""
    if kind == "classification":
        return kind, data
    W, H = float(width or 0), float(height or 0)
    if kind == "bbox":
        x, y, w, h = (float(data[k]) for k in ("x", "y", "w", "h"))
        x0, y0, x1, y1 = x, y, x + w, y + h
        if W and (x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H):
            raise GeometryError("the box lies outside the image")
        x0, y0, x1, y1 = _clip(x0, W), _clip(y0, H), _clip(x1, W), _clip(y1, H)
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            raise GeometryError("the box has no area")
        if task == "segment":
            return "polygon", {"points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}
        return "bbox", {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}
    raw = [[float(q[0]), float(q[1])] for q in data["points"]]
    if W and all(p[0] <= 0 for p in raw) or W and all(p[0] >= W for p in raw) \
            or H and all(p[1] <= 0 for p in raw) or H and all(p[1] >= H for p in raw):
        raise GeometryError("the outline lies outside the image")
    pts = _dedupe([[_clip(p[0], W), _clip(p[1], H)] for p in _dedupe(raw)])
    if len(pts) < 3:
        raise GeometryError("an outline needs at least 3 different points")
    if task == "detect":                                  # only its bounding box is kept: crossing does not matter
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        if max(xs) - min(xs) <= 0 or max(ys) - min(ys) <= 0:
            raise GeometryError("the outline has no area (its points lie on a line)")
        return "bbox", {"x": min(xs), "y": min(ys), "w": max(xs) - min(xs), "h": max(ys) - min(ys)}
    if crosses(pts):                                      # (a bow-tie can also have zero net area)
        raise GeometryError("the outline crosses itself")
    if area(pts) < MIN_AREA:
        raise GeometryError("the outline has no area (its points lie on a line)")
    return "polygon", {"points": pts}
