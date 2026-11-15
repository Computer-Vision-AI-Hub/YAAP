"""`python -m backend.mcp.stdio` — the same tools over stdio, for bare-Python installs.
Secondary to the HTTP endpoint: do NOT run it next to a live YAAP server on the same
data/ directory (two processes would share the database and the GPU)."""
from ..db import init_db
from .server import build


def main():
    init_db()
    build().run("stdio")


if __name__ == "__main__":
    main()
