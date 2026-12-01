"""Handing images to members: preview, distribute, reclaim, and the progress board."""
from __future__ import annotations

import random
from collections import Counter

from sqlalchemy import func

from ...db import Assignment, ImageAsset, Project, TeamMember, now
from .. import jobs
from ..status import OPEN
from . import locks
from .members import TeamError, serialize

DISTRIBUTABLE = OPEN     # approved images are finished


def _candidates(db, project: Project, states, image_ids) -> tuple[list[int], int]:
    """Image ids that can be handed out, in id order, and how many were left out because a member has them."""
    q = db.query(ImageAsset.id).filter(ImageAsset.project_id == project.id)
    if image_ids:
        q = q.filter(ImageAsset.id.in_(list(image_ids)), ImageAsset.status != "approved")
    else:
        states = list(states or ["new"])
        bad = [s for s in states if s not in DISTRIBUTABLE]
        if bad:
            raise TeamError("INVALID_INPUT", f"Can't distribute images that are {bad}. One of: {', '.join(DISTRIBUTABLE)}.")
        q = q.filter(ImageAsset.status.in_(states))
    ids = [r[0] for r in q.order_by(ImageAsset.id)]
    held = {r[0] for r in db.query(Assignment.image_id)
            .filter(Assignment.project_id == project.id, Assignment.state.in_(locks.OPEN))}
    return [i for i in ids if i not in held], len([i for i in ids if i in held])


def _shares(total: int, weights: list[float]) -> list[int]:
    """Split `total` by weight (largest remainder), so the counts add up exactly."""
    s = sum(weights)
    exact = [total * w / s for w in weights]
    out = [int(x) for x in exact]
    for i in sorted(range(len(out)), key=lambda i: exact[i] - out[i], reverse=True)[:total - sum(out)]:
        out[i] += 1
    return out


def plan(db, project: Project, *, members: list[dict], states=None, image_ids=None, strategy: str = "random",
         main_share: float = 0, seed: int = 0) -> dict:
    """Who would get which images. Writes nothing."""
    if strategy not in ("random", "sequential"):
        raise TeamError("INVALID_INPUT", "strategy is random or sequential.")
    rows = []
    for item in members or []:
        m = db.get(TeamMember, item.get("id"))
        share = float(item.get("share", 1))
        if m is None or m.status != "active" or (m.expires_at and m.expires_at <= now()):
            raise TeamError("MEMBER_NOT_ACTIVE", f"Member {item.get('id')} has no valid key.")
        if share <= 0:
            continue
        rows.append((m, share))
    if not rows:
        raise TeamError("INVALID_INPUT", "Choose at least one member.")
    if main_share < 0:
        raise TeamError("INVALID_INPUT", "Your own share can't be negative.")
    ids, held = _candidates(db, project, states, image_ids)
    if strategy == "random":
        random.Random(seed).shuffle(ids)
    counts = _shares(len(ids), [s for _, s in rows] + [main_share])
    per, at = [], 0
    for (m, _), n in zip(rows, counts):
        per.append({"id": m.id, "name": m.name, "color": m.color, "count": n, "image_ids": ids[at:at + n]})
        at += n
    return {"total": len(ids), "main": counts[-1], "already_assigned": held, "members": per}


def preview(db, project: Project, **kw) -> dict:
    out = plan(db, project, **kw)
    for m in out["members"]:
        del m["image_ids"]
    return out


def distribute(db, project: Project, **kw) -> dict:
    out = plan(db, project, **kw)
    batch = (db.query(func.max(Assignment.batch_no)).filter_by(project_id=project.id).scalar() or 0) + 1
    for m in out["members"]:
        for iid in m.pop("image_ids"):
            db.add(Assignment(project_id=project.id, image_id=iid, member_id=m["id"], batch_no=batch))
    given = sum(m["count"] for m in out["members"])
    jobs.emit(db, project.id, "team.distributed",
              f"{given} image(s) handed out: " + ", ".join(f"{m['name']} {m['count']}" for m in out["members"])
              + (f"; {out['main']} kept" if out["main"] else ""), actor="human",
              data={"batch": batch, "members": {m["name"]: m["count"] for m in out["members"]}})
    return {**out, "batch": batch}


def reclaim(db, project: Project, *, member_id: int | None = None, image_ids=None) -> int:
    """Take images back: one member's open ones, chosen images, or both filters together. → how many."""
    q = db.query(Assignment).filter(Assignment.project_id == project.id, Assignment.state.in_(locks.OPEN))
    if member_id:
        q = q.filter(Assignment.member_id == member_id)
    if image_ids:
        q = q.filter(Assignment.image_id.in_(list(image_ids)))
    if not member_id and not image_ids:
        raise TeamError("INVALID_INPUT", "Say whose images, or which images, to take back.")
    rows = q.all()
    names = Counter(a.member.name for a in rows)
    for a in rows:
        a.state = "reclaimed"
    if rows:
        jobs.emit(db, project.id, "team.reclaimed", f"{len(rows)} image(s) taken back from "
                  + ", ".join(f"{n} ({c})" for n, c in names.items()), actor="human")
    return len(rows)


def progress(db, project: Project) -> dict:
    """Per member: how many images are with them, handed over, approved, sent back."""
    counts: dict[int, Counter] = {}
    rounds: Counter = Counter()
    for mid, state, n, redo in db.query(Assignment.member_id, Assignment.state, func.count(Assignment.id),
                                        func.sum(Assignment.round - 1)).filter_by(project_id=project.id) \
            .group_by(Assignment.member_id, Assignment.state):
        counts.setdefault(mid, Counter())[state] = n
        rounds[mid] += redo or 0
    out = []
    for mid, c in counts.items():
        m = db.get(TeamMember, mid)
        handed = c["submitted"] + c["approved"] + c["rejected"]
        out.append({**serialize(m), "assigned": c["assigned"], "submitted": c["submitted"], "approved": c["approved"],
                    "rejected": c["rejected"], "reclaimed": c["reclaimed"],
                    "total": sum(c.values()) - c["reclaimed"],
                    "sent_back": rounds[mid] + c["rejected"],
                    "reject_rate": round((rounds[mid] + c["rejected"]) / handed, 3) if handed else None})
    out.sort(key=lambda r: r["name"].lower())
    return {"members": out, "open": sum(r["assigned"] + r["submitted"] + r["rejected"] for r in out)}


def assigned_map(db, project_id: int) -> dict[int, dict]:
    """image id → {member, color, state} for images a member has or has handed over."""
    return {iid: {"member": name, "color": color, "state": state}
            for iid, name, color, state in db.query(Assignment.image_id, TeamMember.name, TeamMember.color, Assignment.state)
            .join(TeamMember, TeamMember.id == Assignment.member_id)
            .filter(Assignment.project_id == project_id, Assignment.state.in_(locks.OPEN))}
