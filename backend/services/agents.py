"""Agents (MCP) on or off — switched in the app (Auto-label → Agent), no restart. The MCP endpoint is always loaded;
while agents are off it refuses every call. YAAP_MCP=1 in the environment keeps them on regardless (scripts, CI)."""
from __future__ import annotations

import os
import time

from ..config import DATA_DIR

SWITCH = DATA_DIR / ".agents_on"        # a file, not memory: survives restarts, read by every request
URL = "http://127.0.0.1:8811/mcp"


def forced() -> bool:
    return os.environ.get("YAAP_MCP", "") == "1"


def is_on() -> bool:
    return forced() or SWITCH.exists()


def set_on(on: bool) -> None:
    if on:
        SWITCH.parent.mkdir(parents=True, exist_ok=True)
        SWITCH.write_text(str(int(time.time())))
    else:
        SWITCH.unlink(missing_ok=True)


def status() -> dict:
    from . import jobs
    seen = jobs.agent_last_seen()
    return {"enabled": is_on(), "forced": forced(), "url": URL,
            "token": bool(os.environ.get("YAAP_MCP_TOKEN")),
            "last_seen_seconds": round(seen[0]) if seen else None, "agent": seen[1] if seen else ""}
