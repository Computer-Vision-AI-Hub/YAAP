"""Team members and their keys. A key is shown once; only its hash is stored. Every key expires."""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import os
import secrets

from ...db import Assignment, TeamEvent, TeamMember, now
from . import locks

DEFAULT_DAYS = 7
MAX_DAYS = 90
COLORS = ("#FFC531", "#64D2FF", "#BF7AF0", "#32D74B", "#FF9F6B", "#FF6961", "#5EEAD4", "#F0A6CA")


class TeamError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def enabled() -> bool:
    """Team mode is switched on for this install (YAAP_TEAM=1); without it nothing team-related shows."""
    return os.environ.get("YAAP_TEAM", "") == "1"


def event(db, kind: str, message: str, member_id: int | None = None):
    db.add(TeamEvent(kind=kind, message=message[:500], member_id=member_id))


# ── keys ─────────────────────────────────────────────────────────────
def new_key() -> str:
    """YAAP-XXXX-XXXX-XXXX-XXXX-XXXX: 100 random bits, in blocks that can be read aloud."""
    raw = base64.b32encode(secrets.token_bytes(13)).decode()[:20]
    return "YAAP-" + "-".join(raw[i:i + 4] for i in range(0, 20, 4))


def normalize(key: str) -> str:
    return "".join(ch for ch in (key or "").upper() if ch.isalnum())


def key_hash(key: str) -> str:
    return hashlib.sha256(normalize(key).encode()).hexdigest()


def _days(days) -> int:
    try:
        days = int(days)
    except (TypeError, ValueError):
        raise TeamError("INVALID_INPUT", "Give the number of days the key stays valid.")
    if not 1 <= days <= MAX_DAYS:
        raise TeamError("INVALID_INPUT", f"A key is valid for 1 to {MAX_DAYS} days.")
    return days


# ── members ──────────────────────────────────────────────────────────
def serialize(m: TeamMember) -> dict:
    expired = m.expires_at is not None and m.expires_at <= now()
    seen = m.last_seen_at
    return {"id": m.id, "name": m.name, "color": m.color, "key_hint": m.key_hint,
            "status": "revoked" if m.status == "revoked" else "expired" if expired else "active",
            "expires_at": m.expires_at.isoformat() if m.expires_at else None,
            "created_at": m.created_at.isoformat() if m.created_at else None,
            "last_seen_at": seen.isoformat() if seen else None,
            "online": bool(seen and (now() - seen).total_seconds() < 120)}


def add(db, name: str, days=DEFAULT_DAYS) -> tuple[TeamMember, str]:
    """→ (member, key). The key is returned here and never again."""
    name = (name or "").strip()
    if not name or len(name) > 40:
        raise TeamError("INVALID_INPUT", "Give the member a name (up to 40 characters).")
    if db.query(TeamMember).filter(TeamMember.name == name, TeamMember.status == "active").first():
        raise TeamError("NAME_TAKEN", f"There is already a member called “{name}”.")
    key = new_key()
    m = TeamMember(name=name, color=COLORS[db.query(TeamMember).count() % len(COLORS)], key_hash=key_hash(key),
                   key_hint=key[-4:], expires_at=now() + dt.timedelta(days=_days(days)))
    db.add(m)
    db.flush()
    event(db, "member.added", f"{name} added — key valid for {_days(days)} day(s)", m.id)
    return m, key


def extend(db, m: TeamMember, days) -> TeamMember:
    if m.status == "revoked":
        raise TeamError("KEY_REVOKED", "This key was revoked — add the member again to give them a new one.")
    m.expires_at = now() + dt.timedelta(days=_days(days))
    event(db, "member.extended", f"{m.name}'s key now valid for {_days(days)} more day(s)", m.id)
    return m


def revoke(db, m: TeamMember) -> int:
    """The key stops working at once. What the member was still working on comes back to main;
    what they already handed over stays in Review. → how many images came back."""
    m.status = "revoked"
    back = (db.query(Assignment).filter(Assignment.member_id == m.id, Assignment.state.in_(locks.LOCKED))
            .update({"state": "reclaimed"}, synchronize_session=False))
    event(db, "member.revoked", f"{m.name}'s key revoked" + (f" — {back} image(s) came back to you" if back else ""), m.id)
    return back


def verify(db, key: str) -> TeamMember:
    """The active member this key belongs to, or TeamError (BAD_KEY / KEY_REVOKED / KEY_EXPIRED)."""
    h = key_hash(key)
    for m in db.query(TeamMember).all():           # constant-time compare against every member
        if m.key_hash and hmac.compare_digest(m.key_hash, h):
            if m.status == "revoked":
                raise TeamError("KEY_REVOKED", "This key was revoked. Ask the person running the session for a new one.")
            if m.expires_at is not None and m.expires_at <= now():
                raise TeamError("KEY_EXPIRED", "This key has expired. Ask the person running the session to extend it.")
            return m
    raise TeamError("BAD_KEY", "That key is not valid.")
