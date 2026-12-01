"""The members' app: a second, small application served on the local network (port 8812, HTTPS) when
YAAP_TEAM=1 and hosting is on. It has its own short list of routes — nothing of main's /api/* is
reachable through it — and every route checks that the image belongs to the member who is asking."""
from __future__ import annotations

import hashlib
import hmac
import threading
import time
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import jsonsafe
from .db import Assignment, ImageAsset, Project, SessionLocal, TeamMember, TeamSettings, get_db, now
from .schemas import AnnotationIn, SamPrompt
from .serializers import serialize_ann, serialize_class
from .services import sam, storage
from .services import status as status_svc
from .services.team import hosting, locks, review
from .services.team import members as mem
from .web import save_checked

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
COOKIE = "yaap_team"
SESSION_HOURS = 12
MAX_BODY = 20 * 1024 * 1024
MAX_ANNOTATIONS = 5000
LOCK_AFTER, LOCK_SECONDS = 10, 60
MINE = ("assigned", "submitted", "rejected", "approved")       # what a member still sees
_fails: dict[str, list] = {}                                    # address → [failed attempts, locked until]

team_app = FastAPI(title="YAAP team", docs_url=None, redoc_url=None, openapi_url=None,
                   default_response_class=jsonsafe.SafeJSONResponse)
jsonsafe.install(team_app)


# ── gate: hosting switch, size limit, own-origin requests only ───────
@team_app.middleware("http")
async def gate(request: Request, call_next):
    with SessionLocal() as db:
        on = hosting.is_on(db)
    if not on:
        return JSONResponse({"detail": "The team session is not running right now."}, status_code=503)
    if int(request.headers.get("content-length") or 0) > MAX_BODY:
        return JSONResponse({"detail": "Request too large."}, status_code=413)
    if request.method not in ("GET", "HEAD") and request.headers.get("x-yaap-team") != "1":
        return JSONResponse({"detail": "Forbidden."}, status_code=403)      # a form on another site can't send this
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if request.url.path.startswith("/team/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


# ── sessions ─────────────────────────────────────────────────────────
def _sign(secret: str, payload: str) -> str:
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def make_session(db, m: TeamMember) -> str:
    s = hosting.settings(db)
    payload = f"{m.id}.{int(time.time()) + SESSION_HOURS * 3600}"
    return f"{payload}.{_sign(s.session_secret, payload)}"


def member(request: Request, db: Session = Depends(get_db)) -> TeamMember:
    """The signed-in member. The key's state is checked on every request, so revoking or expiry is immediate."""
    raw = request.cookies.get(COOKIE, "")
    s = db.get(TeamSettings, 1)
    try:
        mid, exp, sig = raw.split(".")
        ok = s is not None and s.session_secret and hmac.compare_digest(sig, _sign(s.session_secret, f"{mid}.{exp}")) \
            and int(exp) > time.time()
    except ValueError:
        ok = False
    m = db.get(TeamMember, int(mid)) if ok else None
    if m is None:
        raise HTTPException(401, "Sign in with your key.")
    if m.status == "revoked":
        raise HTTPException(401, "Your key was revoked. Ask the person running the session for a new one.")
    if m.expires_at is not None and m.expires_at <= now():
        raise HTTPException(401, "Your key has expired. Ask the person running the session to extend it.")
    if m.last_seen_at is None or (now() - m.last_seen_at).total_seconds() > 30:
        m.last_seen_at = now()
        db.commit()
    return m


class LoginIn(BaseModel):
    key: str = Field(..., max_length=80)


@team_app.post("/team/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    addr = request.client.host if request.client else "?"
    fails = _fails.setdefault(addr, [0, 0.0])
    if fails[1] > time.time():
        raise HTTPException(429, "Too many wrong keys — wait a minute and try again.")
    try:
        m = mem.verify(db, body.key)
    except mem.TeamError as e:
        fails[0] += 1
        if fails[0] >= LOCK_AFTER:
            fails[0], fails[1] = 0, time.time() + LOCK_SECONDS
        mem.event(db, "login.failed", f"Wrong or unusable key from {addr} ({e.code})")
        db.commit()
        raise HTTPException(401, str(e))
    _fails.pop(addr, None)
    m.last_seen_at = now()
    mem.event(db, "login", f"{m.name} signed in from {addr}", m.id)
    db.commit()
    resp = JSONResponse({"name": m.name, "color": m.color})
    resp.set_cookie(COOKIE, make_session(db, m), max_age=SESSION_HOURS * 3600, httponly=True, secure=True,
                    samesite="strict", path="/")
    return resp


@team_app.post("/team/logout")
def logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(COOKIE, path="/")
    return resp


# ── what a member can see ────────────────────────────────────────────
def _mine(db, m: TeamMember, iid: int, states=MINE) -> tuple[Assignment, ImageAsset]:
    """The member's assignment for this image, or 404 — the same answer as for an image that doesn't exist."""
    a = (db.query(Assignment).filter(Assignment.image_id == iid, Assignment.member_id == m.id,
                                     Assignment.state.in_(MINE)).order_by(Assignment.id.desc()).first())
    im = db.get(ImageAsset, iid) if a is not None else None
    if a is None or im is None:
        raise HTTPException(404, "Image not found")
    if a.state not in states:
        raise HTTPException(423, {"submitted": "You already sent this image — take it back first to change it.",
                                  "approved": "This image was accepted — it can't be changed any more."}
                            .get(a.state, "This image can't be changed right now."))
    return a, im


def _shown_status(a: Assignment, im: ImageAsset) -> str:
    """The status as the member's editor understands it: sent or accepted = done, sent back = needs a fix."""
    return {"submitted": "approved", "approved": "approved", "rejected": "fix"}.get(a.state, im.status)


def _project(db, m: TeamMember, pid: int) -> Project:
    p = db.get(Project, pid)
    has = p is not None and db.query(Assignment.id).filter(
        Assignment.project_id == pid, Assignment.member_id == m.id, Assignment.state.in_(MINE)).first()
    if not has:
        raise HTTPException(404, "Project not found")
    return p


def _counts(db, m: TeamMember) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for pid, state, n in (db.query(Assignment.project_id, Assignment.state, func.count(Assignment.id))
                          .filter(Assignment.member_id == m.id, Assignment.state.in_(MINE))
                          .group_by(Assignment.project_id, Assignment.state)):
        out.setdefault(pid, {s: 0 for s in MINE})[state] = n
    return out


def _serialize_project(p: Project, c: dict) -> dict:
    total = sum(c.values())
    return {"id": p.id, "name": p.name, "description": p.description, "task_type": p.task_type,
            "image_count": total, "annotated_count": c["submitted"] + c["approved"], "predicted_count": 0,
            "counts": c, "guidelines": p.guidelines or "",
            "classes": [{k: v for k, v in serialize_class(cl).items()
                         if k in ("id", "name", "color", "order_idx", "description")} for cl in p.classes]}


@team_app.get("/team/me")
def me(m: TeamMember = Depends(member)):
    return {"name": m.name, "color": m.color,
            "expires_at": m.expires_at.isoformat() if m.expires_at else None}


@team_app.get("/team/projects")
def my_projects(m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    counts = _counts(db, m)
    return [_serialize_project(p, counts[p.id])
            for p in db.query(Project).filter(Project.id.in_(list(counts))).order_by(Project.id)]


@team_app.get("/team/projects/{pid}")
def my_project(pid: int, m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    return _serialize_project(_project(db, m, pid), _counts(db, m)[pid])


@team_app.get("/team/projects/{pid}/images")
def my_images(pid: int, m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    _project(db, m, pid)
    rows = (db.query(Assignment, ImageAsset).join(ImageAsset, ImageAsset.id == Assignment.image_id)
            .filter(Assignment.project_id == pid, Assignment.member_id == m.id, Assignment.state.in_(MINE))
            .order_by(ImageAsset.id).all())
    from .db import Annotation
    n_ann = dict(db.query(Annotation.image_id, func.count(Annotation.id))
                 .filter(Annotation.image_id.in_([im.id for _, im in rows] or [0])).group_by(Annotation.image_id))
    return [{"id": im.id, "filename": im.filename, "width": im.width, "height": im.height,
             "status": _shown_status(a, im), "split": "", "annotation_count": n_ann.get(im.id, 0),
             "proposal_count": 0, "uncertainty": None, "min_conf": None, "review_flags": [], "review_note": "",
             "assigned": {"state": a.state, "round": a.round, "note": a.note or ""}} for a, im in rows]


@team_app.get("/team/images/{iid}/file")
def image_file(iid: int, m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    _, im = _mine(db, m, iid)
    path = storage.image_path(im.project_id, im.filename)
    if not path.exists():
        raise HTTPException(404, "File missing on disk")
    return FileResponse(path)


@team_app.get("/team/images/{iid}/thumb")
def image_thumb(iid: int, m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    _, im = _mine(db, m, iid)
    t = storage.thumb_path(im.project_id, im.filename)
    return FileResponse(t if t.exists() else storage.image_path(im.project_id, im.filename))


@team_app.get("/team/images/{iid}/annotations")
def get_annotations(iid: int, m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    _, im = _mine(db, m, iid)
    return [serialize_ann(a) for a in im.annotations]


# ── what a member can change ─────────────────────────────────────────
class SaveIn(BaseModel):
    annotations: list[AnnotationIn] = Field(..., max_length=MAX_ANNOTATIONS)
    expect_ids: list[int] | None = None


@team_app.put("/team/images/{iid}/annotations")
def save_annotations(iid: int, body: SaveIn, m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    """The editor's autosave, for an image the member is working on (not one already sent or accepted)."""
    a, im = _mine(db, m, iid, locks.LOCKED)
    out = save_checked(db, im, body, actor="member", annotator=m.name)
    return {**out, "status": _shown_status(a, im)}


@team_app.post("/team/images/{iid}/done")
def done(iid: int, m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    """Hand the image over to main's Review. With no boxes it means “nothing here”."""
    a, im = _mine(db, m, iid, locks.LOCKED)
    status_svc.set_status(im, "ready", "member")
    if a.state == "rejected":
        a.round += 1
    a.state, a.submitted_at = "submitted", now()
    im.review_note = ""
    review.note_event(db, im.project_id, "team.done", m, f"{m.name} finished {{n}} image(s)", "member")
    db.commit()
    return {"status": _shown_status(a, im), "assigned": {"state": a.state, "round": a.round, "note": a.note or ""}}


@team_app.post("/team/images/{iid}/undone")
def undone(iid: int, m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    """Take a sent image back to keep working on it — possible until main has decided on it."""
    a, im = _mine(db, m, iid, ("submitted",))
    a.state = "rejected" if a.note and a.round > 1 else "assigned"
    if a.state == "rejected":
        a.round -= 1
    status_svc.set_status(im, "labeled", "member")
    db.commit()
    return {"status": _shown_status(a, im), "assigned": {"state": a.state, "round": a.round, "note": a.note or ""}}


# ── SAM assist, on main's GPU ────────────────────────────────────────
_sam_busy: dict[int, threading.Lock] = {}       # one prompt at a time per member, so nobody starves the others


class SamIn(BaseModel):
    model_name: str = Field("sam3.pt", max_length=60)
    prompt: SamPrompt
    simplify: float = Field(0.01, ge=0, le=0.2)


@team_app.get("/team/sam/models")
def sam_models(m: TeamMember = Depends(member)):
    return sam.list_models()


@team_app.post("/team/sam/warmup")
def sam_warmup(m: TeamMember = Depends(member)):
    try:
        return sam.warmup("sam3.pt", "auto")
    except sam.SamError as e:
        raise HTTPException(422, str(e))


@team_app.post("/team/images/{iid}/sam")
def sam_predict(iid: int, body: SamIn, m: TeamMember = Depends(member), db: Session = Depends(get_db)):
    """A click or box prompt on one of the member's own images. The model and device are main's choice."""
    _, im = _mine(db, m, iid, locks.LOCKED)
    if body.prompt.type not in ("point", "box"):
        raise HTTPException(422, "Only click and box prompts are available in a team session.")
    path = storage.image_path(im.project_id, im.filename)
    if not path.exists():
        raise HTTPException(404, "Image file missing on disk")
    db.close()                                   # don't hold a database connection while waiting for the GPU
    lock = _sam_busy.setdefault(m.id, threading.Lock())
    if not lock.acquire(timeout=30):
        raise HTTPException(429, "Your previous SAM prompt is still running — try again in a moment.")
    try:
        results = sam.predict(str(path), "sam3.pt", body.prompt.model_dump(), "auto", body.simplify)
    except sam.SamError as e:
        raise HTTPException(422, str(e))
    finally:
        lock.release()
    return {"results": results[:20]}


# ── the page ─────────────────────────────────────────────────────────
class _Static(StaticFiles):
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


team_app.mount("/static", _Static(directory=FRONTEND), name="static")


@team_app.get("/", include_in_schema=False)
def index():
    """Main's own page, switched into member mode by one extra script (frontend/js/member.js)."""
    html = (FRONTEND / "index.html").read_text(encoding="utf-8")
    html = html.replace('<script src="/static/js/api.js"></script>',
                        '<script src="/static/js/api.js"></script>\n<script src="/static/js/member.js"></script>')
    return HTMLResponse(html, headers={"Cache-Control": "no-cache"})
