"""The agent-facing tools. Each is a plain function over backend/services — no logic of
its own beyond checking what an agent may do — so they are testable without the MCP SDK;
server.py registers them.

Every tool takes project_id (there is no "current project"), checks that every id
belongs to it, and answers with the same envelope:

    {"ok": true,  "data": {...}, "next_cursor": null, "warnings": []}
    {"ok": false, "error": {"code": "…", "message": "…", "hint": "…"}}

No tool takes a filesystem path, deletes a project/image/class, or reorders classes.
"""
# Split by what a tool does: base.py (envelope, registry, lookups), read.py, labeling.py, edits.py. Importing the
# three tool modules registers every tool in TOOLS; their functions are also importable from here (tools.get_image).
from .base import AGENT, READ_ONLY, TOOLS, ToolError, tool  # noqa: F401
from .edits import *  # noqa: F401,F403
from .labeling import *  # noqa: F401,F403
from .read import *  # noqa: F401,F403
