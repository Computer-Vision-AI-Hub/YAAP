#!/usr/bin/env python3
"""Keep the numbers in the docs true.

Counts in the docs (how many tests, checks, agent tools) used to be typed by hand and went stale after every change.
Now each one is a marker, and this script fills it in from the source:

    <!-- count:backend-tests -->279<!-- /count -->

    python3 tools/doc_counts.py            rewrite every marker in README.md, USAGE.md, FUNCTIONS.md, TESTS.md
    python3 tools/doc_counts.py --check    change nothing; exit 1 and list the stale ones (used by CI and tools/check.sh)

Keys:
    backend-tests, backend-files         `def test_` functions in tests/test_*.py, and how many files
    frontend-checks, frontend-files      `t.check(` calls in tests/frontend/*.test.html, and how many files
    agent-tools                          `@tool(` decorators in backend/mcp/tools/*.py
    test:<file>                          the same count for one file, e.g. `test:test_bootstrap.py`, `test:annotate.test.html`

What is counted is *source*, not what runs: a parametrized pytest test counts once (pytest reports more cases),
and a `t.check(` inside a loop counts once (the frontend runner reports every pass). The numbers say how much
test code there is; `pytest` / `tests/frontend/run.py` say how many cases ran.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ["README.md", "USAGE.md", "FUNCTIONS.md", "TESTS.md"]
MARKER = re.compile(r"<!-- count:([^ >]+) -->(.*?)<!-- /count -->")


def backend_files():
    return sorted((ROOT / "tests").glob("test_*.py"))


def frontend_files():
    return sorted((ROOT / "tests" / "frontend").glob("*.test.html"))


def n_tests(path: Path) -> int:
    return len(re.findall(r"^\s*(?:async\s+)?def test_", path.read_text(encoding="utf-8"), re.M))


def n_checks(path: Path) -> int:
    return len(re.findall(r"\bt\.check\(", path.read_text(encoding="utf-8")))


def counts() -> dict[str, int]:
    out = {}
    for f in backend_files():
        out[f"test:{f.name}"] = n_tests(f)
    for f in frontend_files():
        out[f"test:{f.name}"] = n_checks(f)
    out["backend-files"] = len(backend_files())
    out["frontend-files"] = len(frontend_files())
    out["backend-tests"] = sum(n_tests(f) for f in backend_files())
    out["frontend-checks"] = sum(n_checks(f) for f in frontend_files())
    out["agent-tools"] = sum(len(re.findall(r"^@tool\(", f.read_text(encoding="utf-8"), re.M))
                             for f in (ROOT / "backend" / "mcp" / "tools").glob("*.py"))
    return out


def main(argv) -> int:
    check = "--check" in argv
    values = counts()
    stale, unknown = [], []
    for name in DOCS:
        path = ROOT / name
        if not path.exists():           # TESTS.md is local-only (git-ignored), so it's missing on CI
            continue
        text = path.read_text(encoding="utf-8")

        def fill(m):
            key = m.group(1)
            if key not in values:
                unknown.append(f"{name}: unknown count '{key}'")
                return m.group(0)
            if m.group(2) != str(values[key]):
                stale.append(f"{name}: {key} says {m.group(2) or '(empty)'}, is {values[key]}")
            return f"<!-- count:{key} -->{values[key]}<!-- /count -->"

        new = MARKER.sub(fill, text)
        if new != text and not check:
            path.write_text(new, encoding="utf-8")
    for line in unknown:
        print(line)
    if check and stale:
        print("The numbers in the docs are stale — run: python3 tools/doc_counts.py")
        for line in stale:
            print("  " + line)
    elif stale:
        print(f"updated {len(stale)} count(s)")
    return 1 if unknown or (check and stale) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
