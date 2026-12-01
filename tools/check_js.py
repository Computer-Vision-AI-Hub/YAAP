#!/usr/bin/env python3
"""Check the frontend scripts without npm.

The frontend has no bundler: `frontend/index.html` lists the scripts in load order, and that list is the only
dependency declaration. This fails (exit 1) when
  - a script listed in index.html does not exist,
  - a file under frontend/js/ is not listed (it would never load) — except member.js, which the members' app
    injects itself (backend/team_app.py), and
  - any file has a syntax error (`node --check`).
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JS = ROOT / "frontend" / "js"
INJECTED = {"member.js"}


def main() -> int:
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    listed = re.findall(r'<script src="/static/js/([^"]+)"', html)
    problems = []
    for name in listed:
        if not (JS / name).is_file():
            problems.append(f"listed in index.html but missing: js/{name}")
    on_disk = {p.relative_to(JS).as_posix() for p in JS.rglob("*.js")}
    for name in sorted(on_disk - set(listed) - INJECTED):
        problems.append(f"not listed in index.html (it would never load): js/{name}")
    for name in sorted(on_disk):
        r = subprocess.run(["node", "--check", str(JS / name)], capture_output=True, text=True)
        if r.returncode:
            problems.append(f"syntax error in js/{name}:\n{r.stderr.strip()}")
    for p in problems:
        print(p)
    if not problems:
        print(f"ok: {len(on_disk)} scripts, {len(listed)} listed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
