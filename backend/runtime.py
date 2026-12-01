"""Everything YAAP keeps in memory between requests, in one list. YAAP runs as one server process, so this is
safe; it is listed here so it is not invisible, and so tests (and anything else) can reset it in one call.

  services/jobs.py        _tabs             open browser tabs and their last heartbeat (idle shutdown)
                          _agent_seen       when an agent last called a tool (idle shutdown waits for it)
                          LEAVE_PENDING / LEAVE_MARKER   files, not memory: the shutdown request
  services/sam.py         _loaded           SAM models loaded on the GPU (a cache: reloaded on demand)
                          _encoded          the image SAM encoded last (a cache)
                          _gpu_lock         one SAM call on the GPU at a time
  team_app.py             _fails            wrong-key attempts per address (login lockout)
                          _sam_busy         one running SAM prompt per team member
  services/team/hosting.py  _server         the members' app server thread

Caches (SAM) are left alone by reset(): emptying them only costs a reload."""


def reset():
    """Forget the per-process state that changes behaviour: open tabs, the last agent call, a pending shutdown,
    login failures and team members' SAM locks."""
    from . import team_app
    from .services import jobs
    jobs.cancel_leave()
    jobs._tabs.clear()
    jobs._agent_seen = 0.0
    team_app._fails.clear()
    team_app._sam_busy.clear()
