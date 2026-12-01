"""YAAP — Yet Another Annotation Platform. FastAPI application."""
import contextlib
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import jsonsafe
from .db import init_db
from .routers import activity, annotations, bootstrap, datasets, images, models, projects, quality, sam, training
from .routers import feedback as feedback_router
from .routers import jobs as jobs_router
from .routers import team as team_router
from .services import jobs

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"

try:                                    # the MCP SDK - if(YAAP_MCP=1)
    from .mcp import server as mcp_server
except ImportError:                     # pragma: no cover
    mcp_server = None


@contextlib.asynccontextmanager
async def lifespan(_app):
    from .services.team import hosting, members
    if members.enabled():               # the members' app on its own port (YAAP_TEAM=1)
        hosting.start_server()
    try:
        if mcp_server is None:
            yield
        else:
            async with mcp_server.lifespan():
                yield
    finally:
        hosting.stop_server()


class ListGzip(GZipMiddleware):
    """gzip only for what is big, text and sent often: the image list (about 4 MB for 12,000 images, a tenth of that
    compressed) and the UI's own files. Downloads (zips) and the agent endpoint are left alone."""
    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] == "http" and (path.startswith("/static/") or
                                        (path.startswith("/api/projects/") and path.endswith("/images"))):
            return await super().__call__(scope, receive, send)
        await self.app(scope, receive, send)


app = FastAPI(title="YAAP", version="1.0.0", lifespan=lifespan, default_response_class=jsonsafe.SafeJSONResponse,
              description="Yet Another Annotation Platform — local, open, ultralytics-ready.")
jsonsafe.install(app)                   # NaN / Infinity in a body is refused; a stored one never breaks a reply
app.add_middleware(ListGzip, minimum_size=1024)
if mcp_server is not None:
    app.add_middleware(mcp_server.McpGate)

init_db()
jobs.fail_interrupted_jobs()

for r in (projects.router, images.router, annotations.router,
          models.router, bootstrap.router, datasets.router, training.router, training.ssh_router,
          sam.router, jobs_router.router, activity.router, quality.router, feedback_router.router, team_router.router):
    app.include_router(r)

class NoCacheStatic(StaticFiles):
    """Browser revalidation of the UI files on every load."""
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/static", NoCacheStatic(directory=FRONTEND), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(FRONTEND / "index.html", headers={"Cache-Control": "no-cache"})
