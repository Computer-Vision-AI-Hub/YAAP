"""Whether main is serving members, and where they reach it."""
from __future__ import annotations

import json
import os
import secrets
import threading

from ...db import TeamSettings
from . import members as mem
from . import tls


def settings(db) -> TeamSettings:
    s = db.get(TeamSettings, 1)
    if s is None:
        s = TeamSettings(id=1)
        db.add(s)
        db.flush()
    return s


def addresses(s: TeamSettings) -> list[str]:
    """Main's addresses on the local network: what the launcher detected (YAAP_HOST_ADDRS), unless edited."""
    try:
        saved = [a for a in json.loads(s.addrs or "[]") if a]
    except ValueError:
        saved = []
    return saved or [a.strip() for a in os.environ.get("YAAP_HOST_ADDRS", "").split(",") if a.strip()]


def status(db) -> dict:
    s = db.get(TeamSettings, 1)
    port = int(os.environ.get("YAAP_TEAM_PORT", "8812"))
    if s is None:
        return {"hosting": False, "addrs": addresses(TeamSettings()), "port": port, "fingerprint": ""}
    return {"hosting": bool(s.hosting_enabled), "addrs": addresses(s), "port": port,
            "fingerprint": s.cert_fingerprint or ""}


def set_hosting(db, on: bool, addrs: list[str] | None = None) -> dict:
    """Switch serving members on or off. Off: every request on the members' port is refused (503)."""
    s = settings(db)
    if addrs is not None:
        clean = [a.strip() for a in addrs if a and a.strip()][:8]
        if any(len(a) > 100 or not all(ch.isalnum() or ch in ".:-" for ch in a) for a in clean):
            raise mem.TeamError("INVALID_INPUT", "An address is an IP like 192.168.1.20 or a host name.")
        s.addrs = json.dumps(clean)
    if on:
        if not mem.enabled():
            raise mem.TeamError("TEAM_OFF", "Start YAAP with YAAP_TEAM=1 to host a team session.")
        if not s.session_secret:
            s.session_secret = secrets.token_hex(32)
        tls.ensure(db, s, addresses(s))
    if bool(s.hosting_enabled) != bool(on):
        s.hosting_enabled = bool(on)
        mem.event(db, "hosting.on" if on else "hosting.off", "Hosting switched " + ("on" if on else "off"))
    db.commit()
    return status(db)


def is_on(db) -> bool:
    s = db.get(TeamSettings, 1)
    return bool(s and s.hosting_enabled)


_server = None


def start_server():
    """Run the members' app on its own port (all interfaces, HTTPS), in a background thread of this process.
    Called once at startup when YAAP_TEAM=1; until hosting is switched on, the app answers 503."""
    global _server
    if _server is not None:
        return
    import uvicorn

    from ...db import SessionLocal
    from ...team_app import team_app
    with SessionLocal() as db:
        s = settings(db)
        if not s.session_secret:
            s.session_secret = secrets.token_hex(32)
        cert, key = tls.ensure(db, s, addresses(s))
        db.commit()
    port = int(os.environ.get("YAAP_TEAM_PORT", "8812"))
    cfg = uvicorn.Config(team_app, host=os.environ.get("YAAP_TEAM_BIND", "0.0.0.0"), port=port,
                         ssl_certfile=cert, ssl_keyfile=key, log_level="warning", access_log=False)
    _server = uvicorn.Server(cfg)
    threading.Thread(target=_server.run, name="yaap-team", daemon=True).start()


def stop_server():
    global _server
    if _server is not None:
        _server.should_exit = True
        _server = None
