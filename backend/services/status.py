"""The image status machine, enforced in one place and by actor.

  new → auto / labeled → ready → approved          (fix: sent back with a reason, from any of the middle ones)

  new       nothing on it yet
  auto      a model wrote boxes, nobody has looked
  labeled   a person labeled or edited it, not yet approved
  ready     looks right to the rule check or an agent — waiting for a person's decision
  fix       something is wrong; the note says what
  approved  a person approved it — training data. An approved image with no boxes means "checked, nothing here"

A person may set any status. A team member (annotating on main through the browser) saves ("labeled") and
hands over ("ready", also with no boxes: nothing here) the images assigned to them, and nothing else; while an
image is assigned, nobody else can change it. A job only ever marks its own output. An agent triages: it hands images to
"ready" or sends them to "fix" — it approves only where the project says so, and never changes an image a
person approved.
"""
from __future__ import annotations

from sqlalchemy.orm import object_session

from .team import locks

STATUSES = ("new", "auto", "labeled", "ready", "fix", "approved")
NEW, AUTO, LABELED, READY, FIX, APPROVED = STATUSES
ACTORS = ("human", "agent", "job", "policy", "member")
# what each status was called before the 6-status scheme (databases are migrated on start, db.py _m3)
LEGACY = {"unannotated": "new", "auto-annotated": "auto", "annotated": "labeled", "review": "ready",
          "needs_reannotation": "fix", "empty": "approved"}

# ── groups. Every module that needs a set of statuses takes it from here, so the meaning of each set is
# written down once. tests/test_status_usage.py checks that no other module writes an image's status itself
# and that every status string compared in the code is one of STATUSES.
# a person made or checked it: Bootstrap trains on these, rules and prompts are learned from them;
# model output nobody has looked at, and images sent back for a fix, don't count (FUNCTIONS.md §6.3)
PERSON = (LABELED, APPROVED)
LABELED_STATUSES = PERSON                  # (the project's "labeled" count)
PREDICTED_STATUSES = (AUTO, READY)         # model output nobody has decided on yet
UNCHECKED = (NEW, AUTO, READY)             # nobody has looked: "only unannotated" auto-label runs over these
MACHINE = (AUTO, READY, FIX)               # nothing a person made or approved: the rule check may route these
FILLABLE = (NEW, AUTO, READY, FIX)         # a fill_missing Bootstrap may add classes here, never to PERSON
OPEN = (NEW, AUTO, LABELED, READY, FIX)    # not finished: can be handed to a team member
REVIEWABLE = (AUTO, LABELED, READY)        # waiting for a person's decision (the Review queue)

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
    if actor == "member":
        if old == "approved" or new not in ("labeled", "ready"):
            raise StatusError("STATUS_NOT_ALLOWED", "A team member saves their image or hands it over as done.")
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


def check_lock(im):
    """Raise StatusError(IMAGE_ASSIGNED) while a team member is working on the image."""
    db = object_session(im)
    name = locks.locked_by(db, im.id) if db is not None and im.id is not None else None
    if name:
        raise StatusError("IMAGE_ASSIGNED", locks.message(name))


def set_status(im, new: str, actor: str, *, settings: dict | None = None) -> str:
    """Apply a checked transition. “labeled” on an image without annotations becomes “new”
    (labeled needs labels). → the status the image now has."""
    has = bool(im.annotations)
    if actor != "member":
        check_lock(im)
    check(im.status, new, actor, has_annotations=has, settings=settings)
    if new == "labeled" and not has:
        new = "new"
    im.status = new
    if new in ("approved", "ready", "fix") and actor != "member":
        im.reviewed_by = actor
    if actor != "member":                       # a member's handed-over image: approve accepts, fix sends it back
        from .team import review  # (here, not at the top: review → jobs → status would be a cycle)
        db = object_session(im)
        if db is not None and im.id is not None:
            review.after_status(db, im)
    return new


# ── the two writes that are not a transition by an actor
def restore(im, previous: str) -> str:
    """Job rollback: put back the status the image had before the job ran. It was legal when it was set, so no
    actor rule applies; a status that needs boxes falls back to NEW when the rollback left none."""
    check_lock(im)
    if previous not in STATUSES:
        previous = NEW
    im.status = previous if (im.annotations or previous in (NEW, FIX)) else NEW
    return im.status


def after_machine_edit(im) -> str:
    """A job's or an agent's edit to the boxes: the image is machine output until someone reviews it. An image a
    person labeled, or one waiting for a decision, keeps its status unless the edit left it empty."""
    check_lock(im)
    if im.status in (NEW, FIX, AUTO):
        im.status = AUTO if im.annotations else NEW
    elif not im.annotations:
        im.status = NEW
    return im.status
