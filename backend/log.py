"""YAAP's logger. Failures that are handled (a skipped image, a job that failed and says so) still go here with
their traceback, so they can be found in `docker compose logs yaap` instead of disappearing."""
import logging

log = logging.getLogger("yaap")
if not logging.getLogger().handlers and not log.handlers:      # uvicorn configures its own loggers, not ours
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s yaap: %(message)s"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
