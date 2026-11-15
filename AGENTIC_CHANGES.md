# Agentic changes

What was added to YAAP so that AI agents can run annotation workflows on it, following
`YAAP-Agent-SETUP.md` (v2). Branch `agentic_annotator`, on top of commit `0017bd6`.

Status: plan steps 1–9 (the guide's Phases 0 and 1) are implemented. Nothing is committed yet.
Tests: 261 backend and 208 frontend checks pass. After the agent work the project got a navigation redesign: six image statuses
(`new`, `auto`, `labeled`, `ready`, `fix`, `approved`), an Overview page, a Review queue, tabs on Auto-label / Dataset / Train,
50-per-page grids and gzip for the image list — see USAGE.md and FUNCTIONS.md §6.3. The MCP endpoint was also run
live against a real YOLO11n model on two images.

## How to use it

```bash
YAAP_MCP=1 docker compose up --build        # the image must be rebuilt once: requirements.txt gained `mcp`
claude mcp add --transport http yaap http://127.0.0.1:8811/mcp
```

Or load the plugin in `integrations/claude-code/` (it bundles the server entry, a skill and
six commands). With `YAAP_MCP` unset, `/mcp` does not exist and the GUI behaves as before.
Optional: `YAAP_MCP_TOKEN` (bearer token), `YAAP_MCP_ALLOWED_HOSTS` (extra Host values).

## New files

| File | What it is |
|---|---|
| `backend/services/annotations.py` | Every annotation write: stable uids, a revision per change, diff-save, restore, job rollback |
| `backend/services/status.py` | The image status machine, enforced by actor (human / agent / job / policy) |
| `backend/services/settings.py` | Per-project policy with safe defaults (review mode, what an agent may do and see) |
| `backend/services/autolabel.py` | Auto-label, uncertainty ranking and test-model loops, moved out of `routers/models.py` |
| `backend/services/quality.py` | Review flags, priority, validation, review queue, dataset health report |
| `backend/services/rules.py`, `checks.py`, `coverage.py` | Learned label rules, the rule check that routes images, and the coverage / next-step report (see below) |
| `backend/services/preview.py` | Pictures for agents: image with overlays, contact sheet, numbered class crops |
| `backend/routers/jobs.py` | `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `POST /jobs/{id}/rollback` |
| `backend/routers/activity.py` | `GET /activity` — the event feed |
| `backend/routers/quality.py` | `GET /quality/health`, `POST /quality/validate`, `GET /quality/queue` |
| `backend/mcp/tools.py` | The 33 agent tools, as plain functions over the services (no MCP SDK needed) |
| `backend/mcp/server.py` | Registers the tools with the MCP SDK (v2, `MCPServer`), serves `/mcp`, Host/Origin and token checks |
| `backend/mcp/prompts.py` | Server instructions and seven workflow prompts |
| `backend/mcp/stdio.py` | `python -m backend.mcp.stdio` for bare-Python installs |
| `integrations/claude-code/` | Claude Code plugin: `plugin.json`, `.mcp.json`, skill, `/yaap-annotate`, `/yaap-review`, `/yaap-health`, `/yaap-bootstrap`, `/yaap-tune`, `/yaap-auto` |
| `integrations/AGENTS.md` | The same workflow and rules for other agents |
| `tests/test_agent_foundations.py` | 35 tests: uids, revisions, provenance, status rules, settings, jobs, rollback, migration |
| `tests/test_mcp.py` | 27 tests: tool contract, permissions, scope confirmation, pictures, real MCP over HTTP |

## The few-labels loop (added after the first version)

For a project with a handful of hand-labeled images and no trained model, the agent spends
its picture budget on a few examples, not on the dataset; YAAP's models do the labeling locally.

1. `score_prompts` — the agent proposes short noun phrases per class; YAAP runs each on up to 12
   person-labeled images with SAM 3 and scores it against the labels (precision / recall / F1).
   Classes no phrase works for are reported `uncovered`, classes without a labeled example
   `no_reference_examples`.
2. `set_class_guidelines(prompts=…)` saves the winners; `start_find_all` labels images that have
   no annotations with them (never touches annotated images).
3. The agent sample-checks with `render_class_crops`, removes wrong objects, then
   `set_image_review(job_id=…, status="review", note="sample-checked …")`.
4. `start_bootstrap` trains on the person's labels — and on agent-"review" images only if the
   project setting `bootstrap_uses_reviewed` is on (a person switches it, in Classes → Agents).
5. `get_feedback` returns, per class, what people did to machine output (kept / adjusted /
   other class / deleted / rejected with the image / missed) from annotation history, plus typed
   remarks from the new "Tell the agent what's wrong" box on the Activity page.

New: `services/prompts.py`, `services/findall.py` (moved out of `routers/sam.py`),
`services/feedback.py`, `routers/feedback.py`, `tests/test_agent_loop.py` (13 tests), prompts
`bootstrap_from_few_labels` and `tune_from_feedback`, plugin commands `/yaap-bootstrap` and
`/yaap-tune`. Not verified: SAM 3 itself (tests replace it; no SAM weights here).

## The automatic workflow (a few labels, the agent does the rest)

The target: the person labels 5–10 images → the agent finds SAM 3 prompts and labels what SAM 3 can find and
reports which classes it could not → the person labels ~10 more images with the missing classes → the agent
trains on the people's labels, fills in only the missing classes, removes strays, and routes every image to
`review` or `fix` with the reason → the person reviews.

| Step | What was built |
|---|---|
| Fill mode | `start_bootstrap(mode="fill_missing")` (`services/bootstrap.py`): trains on person-labeled images **only** (machine-labeled ones lack the classes being filled in and would teach the model they are background), then **adds** boxes of the chosen classes (default: classes with no saved prompts) to every image that is not a person's. Nothing is replaced or removed, statuses stay, duplicates of existing boxes are skipped. Rollback undoes it and puts agent-routed statuses back. |
| Held-out scoring | With ≥10 labeled images, ~20 % (at least 2) are kept out of training; the new model is scored on them per class (precision/recall/F1 at IoU 0.5). A class is added only at F1 ≥ `min_f1` (0.5); otherwise it is reported "not added … label more images". Below 10 images nothing can be held out: classes are added and reported as "not scored". The per-class scores are in the job result. |
| Learned rules | `services/rules.py`, `learn_class_rules`, `label_classes.rules`: per class how many boxes an image has (`count`), whether every image has it (`required`, ≥90 % of labeled images) and whether it always sits inside another class (`inside`). Editable (`set_class_guidelines(rules=…)`, `PATCH …/classes/{id}`). Needs ≥5 labeled images. |
| Rule check + routing | `services/checks.py`, `check_images`, `POST …/quality/check`: model/agent boxes outside the class they always sit in are removed (`stray_removed`); a missing required class → `missing_class`, too many boxes → `extra_boxes`; clean images → `review`, problem images → `fix` with the reason in the note. A person's boxes, approved/person-labeled images and empty images are never touched. A fill run does this by itself at the end (`auto_check`). The note says "Not visually checked". |
| Coverage | `services/coverage.py`, `get_coverage`, `GET …/quality/coverage`, card on the Activity page: per class who labeled it (you only / SAM 3 prompt / trained model), images missing it, and `stage` / `next_step` / `who`, derived from the project's state (so it survives a new session): `label_examples → score_prompts → find_all → label_missing → fill → check → review`. |
| One command | `/yaap-auto` (plugin) and the `auto_annotate` prompt: run what `get_coverage` says, or tell the person exactly what to label. |

Also: `quality.py` has three new flags (`missing_class`, `extra_boxes`, `stray_removed`); `db.py` has
`label_classes.rules` and `bootstrap_runs.report`; Bootstrap's "nothing left to label" error now points to
`mode=fill_missing`. New tests: `tests/test_auto_workflow.py` (10). Not verified: a real fill run on the GPU with
SAM 3 labels (the tests replace training and inference); the thresholds (F1 0.5, ≥90 %, 10 images) are untuned.

## Changed files

| File | Change |
|---|---|
| `backend/db.py` | New tables `annotation_revisions`, `jobs`, `events`. New columns on `annotations` (`uid`, `source_model`, `source_agent`, `job_id`, `revision`, `updated_at`), `images` (`review_priority`, `review_flags`, `review_note`, `reviewed_by`), `label_classes` (`description`, `prompts`, `min_size_px`, `exemplars`), `projects` (`guidelines`, `settings`), `autolabel_jobs` and `bootstrap_runs` (`job_id`). Migration 2 gives old annotations a uid. |
| `backend/routers/annotations.py` | `PUT` diffs by uid instead of delete-all + insert; ids stay stable. New `GET …/history`, `POST …/restore`. |
| `backend/routers/images.py` | Status changes go through the status rules (unknown status → 422). Images report review flags, note, priority. |
| `backend/routers/projects.py` | New `PATCH /projects/{pid}` (guidelines, settings). Classes accept and return guideline fields. Class deletion keeps history. |
| `backend/routers/models.py` | Now a thin layer over `services/autolabel.py`. |
| `backend/routers/sam.py`, `backend/services/bootstrap.py`, `backend/services/trainer.py` | Find-all, Bootstrap and training register in the unified job list; their annotation writes carry provenance and revisions. |
| `backend/services/jobs.py` | Unified jobs: open/close, progress, cancel, rollback, events. Idle shutdown also waits while an agent is connected. |
| `backend/services/exporter.py`, `routers/datasets.py` | Version build moved into the service so MCP can start it. |
| `backend/services/cleanup.py`, `importer.py` | Project deletion removes jobs and events; merge keeps provenance. |
| `backend/schemas.py` | `uid` on annotations; auto-label gains `class_map`, `class_conf`, `statuses`, `sample`, `replace_manual`; project/class update bodies. |
| `backend/app.py` | Mounts `/mcp` (when enabled) and the three new routers. |
| `frontend/` | New **Activity** view (jobs with Cancel / Roll back, event feed). Review grid: flag chips, agent note, "Most doubtful first", "Check labels". Classes page: class descriptions, project guidelines, agent policy. Editor sends uids and shows an agent chip. |
| `requirements.txt`, `docker-compose.yml` | `mcp>=2.3,<3`; `YAAP_MCP`, `YAAP_MCP_TOKEN`. |

## Behaviour changes for existing users

- A person editing a model prediction now takes it over: `source` becomes `manual` (the model
  stays recorded in `source_model`). Before, it stayed `model`.
- The request body can no longer set `source` freely: the browser may only mark a shape as a
  model's (SAM); anything else is stored as `manual`.
- `PATCH /images/{id}` refuses statuses that don't exist.
- Annotation ids no longer change on every save.

## What an agent can and cannot do

- Can: read projects, health, images, history, jobs; render pictures; start auto-label
  (sample or full, with class mapping); edit annotations; set `review` / `fix`
  / `empty` with flags and a note; write class guidelines; validate; cancel and roll back its
  own jobs; create a version.
- Cannot: approve (unless the project allows it), touch an approved image, change a person's
  annotation without `confirm_manual`, create or delete classes, delete images or projects,
  pass a file path, run a large write without `confirm_scope`, roll back a person's job.

## Deviations from the guide

- **Migrations:** kept the existing `db.MIGRATIONS` system instead of adding Alembic.
- **MCP SDK:** the current SDK is v2, where `FastMCP` is now `MCPServer`; the guide's sketch
  was written for v1. The endpoint runs stateless with JSON responses.
- **Jobs:** `AutolabelJob`, `BootstrapRun` and `TrainJob` are wrapped by the new `jobs` table,
  not migrated into it.
- **Auto-label defaults:** the GUI's "Replace existing" still replaces a person's annotations
  (now recoverable from history); agent runs never do unless confirmed.

## Not done yet

- Guide item 0.9 (root-causing the local-training banner) — not looked at.
- Per-annotation history panel in the editor (the API exists; no UI).
- Agents have no `start_segment` / `start_pipeline` tool; there is no UI to edit a class's learned rules (REST and MCP only).
- Phase 2+: calibration, gold set, tiling / TTA / consensus, detector → SAM refinement, model
  adapters, duplicate hashing, group-aware splits, inbox ingest, CLI, measured auto-accept.
- (Done 2026-11-14) The documentation was reorganized into `README.md`, `USAGE.md`, `FUNCTIONS.md` (and `TESTS.md`),
  including the agent interface and the privacy note about hosted agents.
- If an agent goes idle after a browser tab closed, the deferred idle shutdown is not re-armed
  (YAAP stays up).
