"""Per-project policy: what review means here and what an agent may do. Stored as JSON
overrides in Project.settings; anything not overridden comes from DEFAULTS."""
from __future__ import annotations

import json
import math

DEFAULTS = {
    # model_only: structural checks only · agent_review: an agent triages · full_review: + only a person approves
    "review_mode": "full_review",
    "agent_can_approve": False,
    "agent_can_create_classes": False,
    # what an agent may look at — with a hosted agent, rendered pictures leave this machine
    "agent_visual_access": "full",            # off | crops_only | full
    "max_images_per_agent_job": 5000,
    "visual_review_budget_images": 300,
    # Bootstrap also learns from images an agent marked "ready" (it labeled or fixed them and
    # sample-checked the result). Off: it learns only from what a person labeled or approved.
    "bootstrap_uses_reviewed": False,
    # writes touching more images than this need confirm_scope = the exact count
    "confirm_scope_above": 100,
    "auto_accept": {"enabled": False, "min_precision": 0.98, "min_samples_per_class": 200, "audit_rate": 0.05},
}
_RANGES = {"max_images_per_agent_job": (1, 100000), "visual_review_budget_images": (0, 100000),
           "confirm_scope_above": (0, 1000000), "auto_accept.min_precision": (0, 1),
           "auto_accept.min_samples_per_class": (1, 1000000), "auto_accept.audit_rate": (0, 1)}
_CHOICES = {"review_mode": ("model_only", "agent_review", "full_review"),
            "agent_visual_access": ("off", "crops_only", "full")}


class SettingsError(ValueError):
    pass


def get(project) -> dict:
    try:
        stored = json.loads(project.settings or "{}")
    except ValueError:
        stored = {}
    out = json.loads(json.dumps(DEFAULTS))
    finite = lambda v: not (isinstance(v, float) and not math.isfinite(v))            # noqa: E731  (an old NaN → default)
    for k, v in stored.items():
        if k not in out or not finite(v):
            continue
        if isinstance(out[k], dict) and isinstance(v, dict):
            out[k].update({kk: vv for kk, vv in v.items() if kk in out[k] and finite(vv)})
        else:
            out[k] = v
    return out


def _check(key: str, value, default):
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise SettingsError(f"{key} must be true or false")
    elif isinstance(default, (int, float)):
        lo, hi = _RANGES.get(key, (0, 1e12))
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                or not lo <= value <= hi:
            raise SettingsError(f"{key} must be a number from {lo} to {hi}")
        if isinstance(default, int) and value != int(value):
            raise SettingsError(f"{key} must be a whole number")
    elif key in _CHOICES and value not in _CHOICES[key]:
        raise SettingsError(f"{key} must be one of: {', '.join(_CHOICES[key])}")


def update(project, patch: dict) -> dict:
    """Merge `patch` into the project's settings; unknown keys and wrong types are refused."""
    cur = get(project)
    for k, v in patch.items():
        if k not in DEFAULTS:
            raise SettingsError(f"Unknown setting: {k}")
        if isinstance(DEFAULTS[k], dict):
            if not isinstance(v, dict):
                raise SettingsError(f"{k} must be an object")
            for kk, vv in v.items():
                if kk not in DEFAULTS[k]:
                    raise SettingsError(f"Unknown setting: {k}.{kk}")
                _check(f"{k}.{kk}", vv, DEFAULTS[k][kk])
                cur[k][kk] = vv
        else:
            _check(k, v, DEFAULTS[k])
            cur[k] = v
    project.settings = json.dumps(cur)
    return cur
