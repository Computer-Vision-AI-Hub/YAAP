"""The image status machine, enforced in one place and by actor.

  new → auto / labeled → ready → approved          (fix: sent back with a reason, from any of the middle ones)

  new       nothing on it yet
  auto      a model wrote boxes, nobody has looked
  labeled   a person labeled or edited it, not yet approved
  ready     looks right to the rule check or an agent — waiting for a person's decision
  fix       something is wrong; the note says what
  approved  a person approved it — training data. An approved image with no boxes means "checked, nothing here"

A person may set any status. A job only ever marks its own output. An agent triages: it hands images to
"ready" or sends them to "fix" — it approves only where the project says so, and never changes an image a
person approved.
"""
from __future__ import annotations

STATUSES = ("new", "auto", "labeled", "ready", "fix", "approved")
ACTORS = ("human", "agent", "job", "policy")
# what each status was called before the 6-status scheme (databases are migrated on start, db.py _m3)
LEGACY = {"unannotated": "new", "auto-annotated": "auto", "annotated": "labeled", "review": "ready",
          "needs_reannotation": "fix", "empty": "approved"}

_AGENT_FROM = ("new", "auto", "labeled", "ready", "fix")
_AGENT_TO = ("ready", "fix")


class StatusError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def check(old: str, new: str, actor: str, *, has_annotations: bool = True, settings: dict | None = None):
    """Raise StatusError unless `actor` may move an image from `old` to `new`."""
    if new not in STATUSES:
        raise StatusError("BAD_STATUS", f"Unknown status “{new}”. One of: {', '.join(STATUSES)}.")
    if actor == "human":
        return
    if actor == "job":
        if new not in ("auto", "new"):
            raise StatusError("STATUS_NOT_ALLOWED", "A job can only mark images auto.")
        return
    if actor == "policy":
        if not (old in ("auto", "ready") and new == "approved") and not (old == "approved" and new == "ready"):
            raise StatusError("STATUS_NOT_ALLOWED", "Auto-accept only approves reviewed predictions, or reopens them.")
        return
    if actor != "agent":
        raise StatusError("BAD_ACTOR", f"Unknown actor “{actor}”.")
    if old == "approved":
        raise StatusError("STATUS_NOT_ALLOWED", "This image was approved — an agent can't change that. "
                                                "Flag it with a note instead.")
    if new == "approved":
        if not (settings or {}).get("agent_can_approve"):
            raise StatusError("APPROVE_NOT_ALLOWED", "Only a person approves in this project "
                                                     "(agent_can_approve is off). Set status “ready” instead.")
        if old not in ("new", "auto", "labeled", "ready"):
            raise StatusError("STATUS_NOT_ALLOWED", f"Can't approve an image that is “{old}”.")
        return
    if old not in _AGENT_FROM or new not in _AGENT_TO:
        raise StatusError("STATUS_NOT_ALLOWED", f"An agent can't move an image from “{old}” to “{new}”. "
                                                f"Allowed: {', '.join(_AGENT_TO)}.")
    if new == "ready" and not has_annotations:
        raise StatusError("NOTHING_TO_REVIEW", "The image has no annotations — there is nothing to hand over; "
                                               "leave it new, or send it to fix with a note.")


def set_status(im, new: str, actor: str, *, settings: dict | None = None) -> str:
    """Apply a checked transition. “labeled” on an image without annotations becomes “new”
    (labeled needs labels). → the status the image now has."""
    has = bool(im.annotations)
    check(im.status, new, actor, has_annotations=has, settings=settings)
    if new == "labeled" and not has:
        new = "new"
    im.status = new
    if new in ("approved", "ready", "fix"):
        im.reviewed_by = actor
    return new
