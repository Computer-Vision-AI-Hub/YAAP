"""Guards for the image status machine (services/status.py), read from the source code:
only status.py writes an image's status, and every status string compared or written anywhere is a real one —
so a typo like "aproved" or a leftover old name ("needs_reannotation") fails here, not in front of a user."""
import ast
from pathlib import Path

from backend.services.status import STATUSES

BACKEND = Path(__file__).resolve().parent.parent / "backend"
IMAGE_NAMES = {"im", "image", "img", "ImageAsset", "cur", "row"}
# files allowed to write ImageAsset.status: the status machine itself, and the migrations that rename old values
WRITERS = {"services/status.py", "db.py"}


def _files():
    for f in sorted(BACKEND.rglob("*.py")):
        yield f.relative_to(BACKEND).as_posix(), ast.parse(f.read_text(encoding="utf-8"))


def _is_image_status(node) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "status"
            and isinstance(node.value, ast.Name) and node.value.id in IMAGE_NAMES)


def _strings(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        for e in node.elts:
            yield from _strings(e)


def test_only_the_status_machine_writes_an_images_status():
    found = []
    for rel, tree in _files():
        if rel in WRITERS:
            continue
        for n in ast.walk(tree):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AugAssign) else []
            for t in targets:
                for x in (t.elts if isinstance(t, ast.Tuple) else [t]):
                    if _is_image_status(x):
                        found.append(f"{rel}:{n.lineno}")
    assert not found, f"write the status through services/status.py instead: {found}"


def test_every_status_string_compared_with_an_image_status_is_a_real_one():
    bad = []
    for rel, tree in _files():
        if rel == "db.py":                       # the migrations name the old statuses on purpose
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Compare) and (_is_image_status(n.left) or any(_is_image_status(c) for c in n.comparators)):
                for side in [n.left, *n.comparators]:
                    bad += [f"{rel}:{n.lineno} {s!r}" for s in _strings(side) if s not in STATUSES]
            # ImageAsset.status.in_([...]) and .values(status="...")
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if n.func.attr == "in_" and _is_image_status(n.func.value):
                    bad += [f"{rel}:{n.lineno} {s!r}" for a in n.args for s in _strings(a) if s not in STATUSES]
                if n.func.attr in ("set_status", "check") and len(n.args) >= 2:   # set_status(im, "…", actor)
                    bad += [f"{rel}:{n.lineno} {s!r}" for s in _strings(n.args[1]) if s not in STATUSES]
                if n.func.attr == "values":
                    bad += [f"{rel}:{n.lineno} {s!r}" for k in n.keywords if k.arg == "status"
                            for s in _strings(k.value) if s not in STATUSES]
    assert not bad, f"not an image status: {bad}"
