"""NaN and Infinity are not JSON, but Python's parser accepts them — so one such number in a request body used to be
stored (a project's settings, an annotation's confidence) and then made every read of it fail with a 500, and the 422
answer for a body that failed validation crashed while echoing the number back. Three guards, shared by the main app
and the members' app:

* `RejectNonFinite` — a request body with NaN / Infinity is refused up front (422) and never reaches a route;
* `error_handler` — a validation answer that can always be written;
* `SafeJSONResponse` — a reply never fails because of a non-finite number already stored: it is written as null.
"""
from __future__ import annotations

import json
import math

from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

SKIP_PREFIXES = ("/mcp",)                     # JSON-RPC, parsed (and refused) by the MCP SDK itself


class _NonFinite(ValueError):
    pass


def _reject(token: str):
    raise _NonFinite(token)


def clean(x):
    """The same data with every non-finite float replaced by None."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


class SafeJSONResponse(JSONResponse):
    def render(self, content) -> bytes:
        try:
            return super().render(content)
        except ValueError:                    # "Out of range float values are not JSON compliant"
            return super().render(clean(content))


async def error_handler(request, exc: RequestValidationError):
    return SafeJSONResponse({"detail": clean(jsonable_encoder(exc.errors()))}, status_code=422)


class RejectNonFinite:
    """Pure ASGI middleware: reads a JSON body of a POST / PUT / PATCH once, refuses NaN / Infinity, and hands the same
    bytes on."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in ("POST", "PUT", "PATCH") \
                or scope.get("path", "").startswith(SKIP_PREFIXES):
            return await self.app(scope, receive, send)
        ctype = dict(scope.get("headers") or []).get(b"content-type", b"")
        if not ctype.lower().startswith(b"application/json"):
            return await self.app(scope, receive, send)
        body, more = b"", True
        while more:
            msg = await receive()
            if msg["type"] != "http.request":          # the client went away
                return
            body += msg.get("body", b"")
            more = msg.get("more_body", False)
        try:
            json.loads(body, parse_constant=_reject)
        except _NonFinite:
            resp = SafeJSONResponse({"detail": "Numbers must be finite — NaN and Infinity are not allowed."}, status_code=422)
            return await resp(scope, receive, send)
        except ValueError:                             # not JSON at all: the route's own 422 explains it
            pass
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()
        await self.app(scope, replay, send)


def install(app):
    """Wire all three into a FastAPI app."""
    app.add_middleware(RejectNonFinite)
    app.add_exception_handler(RequestValidationError, error_handler)
