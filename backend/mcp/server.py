"""The MCP server: registers backend/mcp/tools.py with the official SDK (mcp ≥ 2) and
serves it over streamable HTTP inside the running app, at /mcp. Always loaded; it answers only while agents are
switched on (Auto-label → Agent, or YAAP_MCP=1 — services/agents.py).

One process owns the GPU, the model cache and the database — so the agent and the
browser see the same state live, and no tool runs inference inline: it starts a job.
"""
from __future__ import annotations

import contextlib
import hmac
import inspect
import json
import os
import typing

import anyio
from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations

from . import prompts, tools

PATH = "/mcp"


def enabled() -> bool:
    """Is the endpoint switched on right now (checked on every request)."""
    from ..services import agents
    return agents.is_on()


def _client_name(ctx) -> str:
    """Who is calling: the MCP client's declared name, else the product token of its
    User-Agent ("claude-code/2.1 …" → "claude-code"), else a generic name."""
    try:
        name = ctx.session.client_params.client_info.name
        if name:
            return name[:64]
    except (AttributeError, TypeError):      # a client that declared no name
        pass
    try:
        agent = (ctx.headers or {}).get("user-agent", "").split("/")[0].split(" ")[0].strip()
        if agent and agent.lower() not in ("python-httpx", "curl", "node", "mozilla"):
            return agent[:64]
    except (AttributeError, TypeError):
        pass
    return tools.AGENT


def _register(server: MCPServer, name: str, fn):
    """Expose one tools.py function: same parameters (minus the DB session and `agent`,
    which is the connected client's name), run in a worker thread, answered as JSON text —
    plus the picture for the render_* tools."""
    hints = typing.get_type_hints(inspect.unwrap(fn))
    params = [p.replace(annotation=hints.get(p.name, typing.Any))
              for p in inspect.signature(inspect.unwrap(fn)).parameters.values() if p.name not in ("db", "agent")]
    takes_agent = "agent" in inspect.signature(inspect.unwrap(fn)).parameters

    async def call(ctx: Context, **kwargs):
        from ..services import jobs
        who = _client_name(ctx)
        jobs.agent_seen(who)
        if takes_agent:
            kwargs["agent"] = who
        out = await anyio.to_thread.run_sync(lambda: fn(**kwargs))
        picture = out.pop("_image", None) if isinstance(out, dict) else None
        text = json.dumps(out, ensure_ascii=False, default=str)
        return [Image(data=picture, format="jpeg"), text] if picture else text

    call.__name__ = name
    call.__doc__ = fn.__doc__
    call.__signature__ = inspect.Signature(
        [inspect.Parameter("ctx", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Context)]
        + [p.replace(kind=inspect.Parameter.KEYWORD_ONLY) for p in params])
    server.add_tool(call, name=name, description=inspect.cleandoc(fn.__doc__ or ""), structured_output=False,
                    annotations=ToolAnnotations(read_only_hint=name in tools.READ_ONLY,
                                                destructive_hint=name in ("rollback_job", "update_annotations"),
                                                open_world_hint=False))


def _unknown_arguments(server: MCPServer, name: str, arguments: dict) -> list[str]:
    """Argument names the tool does not have — silently dropped otherwise (an agent's sample=50 on a tool without
    `sample` ran on every image)."""
    tool = server._tool_manager.get_tool(name)
    props = (tool.parameters or {}).get("properties", {}) if tool else {}
    return [k for k in (arguments or {}) if tool and k not in props]


def _argument_error(server: MCPServer, name: str, arguments: dict, exc) -> str:
    """The answer to a call whose arguments don't fit the tool: which are missing or unknown (with the closest real
    name), and the tool's parameters — in the envelope every other YAAP error has."""
    import difflib
    tool = server._tool_manager.get_tool(name)
    props = (tool.parameters or {}).get("properties", {}) if tool else {}
    required = set((tool.parameters or {}).get("required", [])) if tool else set()
    problems = []
    for err in (exc.errors() if exc is not None else []):
        loc = ".".join(str(p) for p in err["loc"])
        problems.append(f"{loc} is required" if err["type"] == "missing" else f"{loc}: {err['msg']}")
    if exc is None:                      # refused before validation: still say what is missing
        problems += [f"{k} is required" for k in props if k in required and k not in arguments]
    for k in arguments:
        if k not in props:
            near = difflib.get_close_matches(k, list(props), n=1)
            problems.append(f"{k} is not a parameter" + (f" — did you mean {near[0]}?" if near else ""))
    listing = ", ".join(f"{k}{'*' if k in required else ''}" for k in props)
    return json.dumps({"ok": False, "error": {"code": "INVALID_INPUT", "message": f"{name}: " + "; ".join(problems),
                                                "hint": "Parameters (* = required): " + listing}})


def build() -> MCPServer:
    server = MCPServer("yaap", title="YAAP", version="1.0.0", instructions=prompts.INSTRUCTIONS,
                       description="Run annotation workflows on a local YAAP instance.")
    for name, fn in tools.TOOLS.items():
        _register(server, name, fn)

    from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
    from mcp_types import CallToolResult, TextContent
    from pydantic import ValidationError
    inner = server.call_tool

    async def call_tool(name, arguments, context=None):
        if _unknown_arguments(server, name, arguments):
            return CallToolResult(content=[TextContent(type="text", text=_argument_error(server, name, arguments, None))])
        try:
            return await inner(name, arguments, context)
        except ToolError as exc:
            if isinstance(exc, UnexpectedToolError) or not isinstance(exc.__cause__, ValidationError):
                raise
            return CallToolResult(content=[TextContent(type="text", text=_argument_error(server, name, arguments, exc.__cause__))])
    server.call_tool = call_tool

    def _text(name: str, *args) -> str:
        out = tools.TOOLS[name](*args)
        return json.dumps(out["data"] if out.get("ok") else out, ensure_ascii=False, default=str)

    @server.resource("yaap://projects", mime_type="application/json", description="All projects")
    def projects() -> str:
        return _text("list_projects")

    @server.resource("yaap://project/{project_id}/classes", mime_type="application/json",
                     description="A project's classes with their guidelines")
    def classes(project_id: int) -> str:
        out = tools.TOOLS["get_project"](project_id)
        return json.dumps(out["data"]["classes"] if out.get("ok") else out, ensure_ascii=False)

    @server.resource("yaap://project/{project_id}/guidelines", mime_type="text/plain",
                     description="A project's labeling guidelines")
    def guidelines(project_id: int) -> str:
        out = tools.TOOLS["get_project"](project_id)
        return out["data"]["guidelines"] if out.get("ok") else json.dumps(out)

    @server.resource("yaap://project/{project_id}/health", mime_type="application/json",
                     description="A project's dataset health report")
    def health(project_id: int) -> str:
        return _text("get_dataset_health", project_id)

    @server.resource("yaap://project/{project_id}/jobs/{job_id}", mime_type="application/json",
                     description="One job's status and result")
    def job(project_id: int, job_id: int) -> str:
        return _text("get_job", project_id, job_id)

    for pname, (desc, template) in prompts.PROMPTS.items():
        def make(template=template):
            def prompt(project_id: int) -> str:
                return template.format(project_id=project_id)
            return prompt
        server.prompt(name=pname, description=desc)(make())
    return server


def _security() -> TransportSecuritySettings:
    """Only requests addressed to this machine: blocks DNS rebinding and drive-by web pages."""
    extra = [h.strip() for h in os.environ.get("YAAP_MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]
    hosts = ["127.0.0.1", "localhost", "[::1]", "127.0.0.1:*", "localhost:*", "[::1]:*"] + extra
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True, allowed_hosts=hosts,
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"] + [f"http://{h}" for h in extra])


class McpGate:
    """ASGI middleware: hands /mcp to the MCP app (when enabled and its lifespan is
    running), everything else to YAAP. Checks the bearer token if YAAP_MCP_TOKEN is set."""
    inner = None                        # set by lifespan()

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or McpGate.inner is None or not (path == PATH or path.startswith(PATH + "/")):
            return await self.app(scope, receive, send)
        if not enabled():
            await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"application/json")]})
            return await send({"type": "http.response.body", "body": json.dumps(
                {"error": "Agents are switched off in YAAP. Turn them on in the app: Auto-label → Agent."}).encode()})
        token = os.environ.get("YAAP_MCP_TOKEN", "")
        if token:
            got = dict(scope.get("headers") or []).get(b"authorization", b"").decode("latin-1")
            if not hmac.compare_digest(got, f"Bearer {token}"):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"www-authenticate", b"Bearer")]})
                return await send({"type": "http.response.body", "body": b'{"error":"missing or wrong bearer token"}'})
        if path != PATH:
            scope = {**scope, "path": PATH, "raw_path": PATH.encode()}
        await McpGate.inner(scope, receive, send)


@contextlib.asynccontextmanager
async def lifespan():
    """Run the MCP session manager for as long as the app runs. A manager can't be
    restarted, so each start builds a fresh server."""
    server = build()
    McpGate.inner = server.streamable_http_app(streamable_http_path=PATH, json_response=True, stateless_http=True,
                                               transport_security=_security())
    try:
        async with server.session_manager.run():
            yield
    finally:
        McpGate.inner = None
