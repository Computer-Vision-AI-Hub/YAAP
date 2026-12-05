# YAAP — Functions & Reference

What every part of YAAP does, in one place to look things up: architecture, the backend (routers, services, database),
the frontend, image statuses, the agent (MCP) interface, REST endpoints, limits and gotchas.
For *how to use* YAAP see [USAGE.md](USAGE.md); to install and run it see [README.md](README.md).

YAAP (Yet Another Annotation Platform) is a local, self-hosted image annotation tool by ComputerVisionAIHub: one
FastAPI process, one SQLite file, static HTML/CSS/vanilla-JS frontend, and Ultralytics for every model-backed feature.
Everything — images, labels, model weights, training runs — is stored in `./data` on the host, bind-mounted into the
container.

**Contents** — 1 Architecture · 2 Directory layout · 3 Backend (config, schema, routers, services) · 4 Frontend ·
5 Docker · 6 Data model (on-disk layout, annotation shapes, image statuses, class matching) · 7 Quirks and gotchas ·
8 Where to extend · 9 Agent interface (MCP) · 10 REST endpoints added for agents and checks · 11 Notes and limits ·
12 Testing

---

## 1. High-level architecture

```
┌─────────────────────────────┐        ┌──────────────────────────────────────┐
│   Browser (vanilla JS)      │  HTTP  │           FastAPI (uvicorn)           │
│                             │◄──────►│                                        │
│  index.html                 │  JSON  │  app.py — mounts routers + /static     │
│  ├─ api.js   (fetch client) │        │                                        │
│  ├─ editor.js (canvas)      │        │  routers/  — one file per resource     │
│  └─ app.js   (hash router,  │        │  services/ — business logic, no HTTP   │
│      all views)             │        │  models.py — the tables (db.py: engine)│
│  yaap.css (design tokens)   │        │  schemas.py — Pydantic I/O contracts   │
└─────────────────────────────┘        └──────────────┬─────────────────────────┘
                                                        │
                                          ┌─────────────┴─────────────┐
                                          │     ./data  (bind mount)   │
                                          │  yaap.db          (SQLite) │
                                          │  projects/<id>/…   images  │
                                          │  models/…         weights  │
                                          │  runs/…      training logs │
                                          └────────────────────────────┘
                                          ┌────────────────────────────┐
                                          │  ./seg_models (bind mount) │
                                          │  SAM weights, checked      │
                                          │  before data/models/       │
                                          └────────────────────────────┘
```

There is no build step anywhere. The frontend is served as static files by FastAPI's
`StaticFiles` (`/static/...`); editing a `.js`/`.css` file and refreshing the browser is
the entire dev loop. Schema changes need no manual step either: on every startup
`init_db()` creates missing tables, adds columns the models have gained, and runs any
pending one-off migrations (§3.3).

---

## 2. Directory layout

```
YAAP/
├─ backend/
│  ├─ app.py               FastAPI app: router registration, /mcp (answers while agents are on), static mount, "/"
│  ├─ config.py            All paths (DATA_DIR, PROJECTS_DIR, MODELS_DIR, SEG_MODELS_DIR)
│  ├─ db.py                SQLAlchemy engine/session, init_db(); re-exports the tables
│  ├─ models.py            every table (one class each)
│  ├─ migrations.py        upgrades of older databases: add_missing_columns + MIGRATIONS
│  ├─ web.py / serializers.py  shared HTTP helpers and answer shapes (see §3.5)
│  ├─ log.py / runtime.py  the "yaap" logger; the list of in-memory state, with reset()
│  ├─ schemas.py           Pydantic request bodies (validation only, no ORM coupling)
│  ├─ routers/             One FastAPI router per resource — thin HTTP glue
│  │  ├─ projects.py       projects + classes CRUD (+ PATCH project: guidelines, settings; class guidelines, rules)
│  │  ├─ images.py         image upload/list/file/thumb/patch/delete (status changes go through services/status.py)
│  │  ├─ annotations.py    per-image get / save (diff by uid) / history / restore
│  │  ├─ models.py         model + weight listing, .pt upload, autolabel, active-learning ranking, Test model,
│  │  │                    idle-shutdown signals (/system/leaving|here) — loops live in services/autolabel.py
│  │  ├─ sam.py            SAM prompt/exemplar endpoint, warm-up, dataset "find all" (loops in services/findall.py)
│  │  ├─ datasets.py       augment preview, raw export, import, merge, versions, version health
│  │  ├─ training.py       training job start/list/log/stop/delete + SSH settings/test
│  │  ├─ bootstrap.py      Bootstrap rounds: state, start (relabel / fill_missing), progress, stop
│  │  ├─ jobs.py           the unified job list: list, get, cancel, roll back
│  │  ├─ activity.py       the event feed
│  │  ├─ quality.py        dataset health, validation, review queue, coverage, rule check, learn rules
│  │  └─ feedback.py       what people corrected + their typed remarks
│  ├─ services/            Business logic — no FastAPI/HTTP imports
│  │  ├─ storage.py        Project folder layout, upload dedup, thumbnailing
│  │  ├─ sam.py            SAM 3 loading + GPU sharing, point/box/exemplar/text prediction → polygons
│  │  ├─ inference.py      YOLO/RT-DETR/RF-DETR loading + prediction → annotation dicts, uncertainty
│  │  ├─ autolabel.py      auto-label, uncertainty ranking, test-model loops
│  │  ├─ findall.py        SAM 3 find-all loops (classes mode with saved prompts, generic mode)
│  │  ├─ prompts.py        scoring SAM 3 text prompts against a person's labels
│  │  ├─ annotations.py    every annotation write: uids, revisions, diff-save, restore, job rollback
│  │  ├─ status.py         the image status machine, enforced by actor
│  │  ├─ settings.py       per-project policy (review mode, what an agent may do and see)
│  │  ├─ rules.py          class rules learned from people's labels (count / required / inside)
│  │  ├─ checks.py         the rule check: strays removed, images routed to review / fix
│  │  ├─ coverage.py       who labeled what, per class, and the next step of the workflow
│  │  ├─ quality.py        review flags, priority, validation, review queue, health report
│  │  ├─ feedback.py       corrections people made to machine output, remarks
│  │  ├─ preview.py        pictures for agents: image with overlays, contact sheet, class crops
│  │  ├─ augmenter.py  exporter.py  importer.py  health.py       (dataset versions, import/merge, health)
│  │  ├─ trainer.py  train_worker.py  ssh_runner.py  remote_train.py   (training, locally or over SSH)
│  │  ├─ bootstrap.py      Bootstrap: train on human-checked images, label the rest (or fill missing classes)
│  │  ├─ jobs.py           unified jobs + events, cancel, rollback, safe writes, idle shutdown
│  │  └─ cleanup.py        Deleting images, and a project with everything it owns
│  └─ mcp/                 The agent interface
│     ├─ tools/            the <!-- count:agent-tools -->33<!-- /count --> tools, as plain functions over the services (no MCP SDK needed to test them):
│     │                    base.py (envelope, @tool, id checks) · read.py · labeling.py · edits.py
│     ├─ server.py         registers them with the MCP SDK (v2 `MCPServer`), serves /mcp, Host/Origin/token checks
│     ├─ prompts.py        server instructions + the 7 workflow prompts
│     └─ stdio.py          `python -m backend.mcp.stdio` for bare-Python installs
│
├─ frontend/
│  ├─ index.html           Shell: topbar, rail nav, <main id="stage">, toast host, <dialog>, watermark
│  ├─ css/yaap.css          Design tokens (CSS custom properties) + all component styles
│  ├─ img/                  yaap-logo.png (256²) + favicon.png (64²), generated from YAAP_logo.png
│  └─ js/
│     ├─ api.js            Thin fetch wrappers, one function per endpoint
│     ├─ editor.js          Editor class: canvas drawing, tools, pan/zoom, SAM prompt state
│     ├─ app.js             Shell: helpers ($, esc, toast), state S, hand-offs, router, projects page, dialogs
│     ├─ shared/            paging.js (50-per-page pager) · shapes.js (box geometry, SVG drawing of annotations)
│     ├─ views/             one file per page: overview, images, review, classes, activity, annotate, autolabel,
│     │                     generate, versions, train, testmodel. The two big ones are split into parts:
│     │                     annotate-{save,side,decisions,walk,sam,nav}.js and review-{viewer,decide}.js
│     ├─ team.js            Team mode, main's pages (Members, Distribute)
│     └─ member.js          Team mode, a member's browser (loaded only by the members' app)
│
├─ integrations/            Claude Code plugin (plugin.json, .mcp.json, skill, commands) + AGENTS.md
├─ tests/                   pytest backend tests + tests/frontend/ headless-Chrome UI tests
├─ data/                    Bind-mounted; DB + per-project images/thumbs/versions
├─ seg_models/               Bind-mounted; dedicated SAM weights directory
├─ README.md  USAGE.md  FUNCTIONS.md  CONTRIBUTING.md   (notes/: internal working notes)
├─ Dockerfile               cpu + gpu build targets, non-root "yaap" user; torch in its own cached layer
├─ docker-compose.yml       yaap (gpu) + yaap-cpu services, volumes, PRELOAD_MODELS, YAAP_MCP, YAAP_MCP_TOKEN
├─ entrypoint.sh            Runs as root: chown bind mounts, then drops to "yaap" user
├─ start.sh                 Runs as "yaap": optional weight preload, then uvicorn
├─ requirements.txt         Deps, exact versions (torch is installed separately, before this file, for the CPU/GPU wheel)
├─ requirements-dev.txt     pytest, httpx, ruff — to test and lint (CI and tools/check.sh)
├─ ruff.toml                lint rules (E9, F, I); no formatter
├─ tools/                   check.sh (everything), check_js.py (every frontend script exists, is listed, parses),
│                           doc_counts.py (fills the test / tool counts in the docs)
└─ run.py                   Bare-metal entry point: `python run.py` → 127.0.0.1:8811
```

---

## 3. Backend

### 3.1 `app.py` — composition root

Creates the `FastAPI()` instance, calls `init_db()` (creates/upgrades the schema, §3.3) and
`jobs.fail_interrupted_jobs()` (marks auto-label/find-all/ranking jobs the previous server
was running as failed — they ran in-process and died with it), registers every router
(including `training.ssh_router` and `bootstrap.router`), mounts `frontend/` at `/static`
through `NoCacheStatic` (sends `Cache-Control: no-cache`, so browsers revalidate UI files
after an update), and serves `frontend/index.html` at `/`.
It gzips only the image list (`GET /api/projects/{id}/images`, about 4 MB for 12,000 images, a tenth of that compressed) and the UI's own files (`ListGzip`) — downloads and the agent endpoint are left alone. It also serves the agent endpoint at `/mcp` behind the `McpGate` middleware (refusing calls while agents are off) (Host / Origin / token
checks, §9) and runs the MCP session manager in the app's lifespan. That's all there is — no user accounts, no
CORS (this is a single-user, localhost-only tool by design; `docker-compose.yml` binds `127.0.0.1:8811` specifically
to keep it off the network).

### 3.2 `config.py` — paths, single source of truth

```python
BASE_DIR = .../YAAP
DATA_DIR = BASE_DIR/data
PROJECTS_DIR = DATA_DIR/projects
MODELS_DIR = DATA_DIR/models          # uploaded .pt + ultralytics' own download cache
RUNS_DIR = DATA_DIR/runs              # training logs + ultralytics run folders
DB_PATH = DATA_DIR/yaap.db
SEG_MODELS_DIR = env SEG_MODELS_DIR or BASE_DIR/seg_models   # dedicated SAM weights dir
```
All five directories are created eagerly at import time (`mkdir(parents=True,
exist_ok=True)`). `PRETRAINED_MODELS` is a dict of task → list of Ultralytics aliases shown
in the Auto-label/Train dropdowns; `RFDETR_VARIANTS` lists the two optional RF-DETR sizes
(needs the separate `rfdetr` pip package); `RTDETR_VARIANTS` lists the two RT-DETR sizes,
which need nothing extra — `ultralytics.RTDETR` ships inside the `ultralytics` package
already required for YOLO, and is always available.

### 3.3 `models.py` / `db.py` — the schema

SQLite via SQLAlchemy 2.0, one global `engine`/`SessionLocal`. `get_db()` is the FastAPI
dependency every router uses (`Depends(get_db)`), a generator yielding a `Session` and
closing it after the request. Every connection runs in **WAL** mode with a 30 s busy timeout
(`_sqlite_pragmas`): readers (job polling, image lists) never block a writer's commit, and a
writer waits for another instead of failing with "database is locked" after sqlite3's default
5 s — background jobs, the editor and Review write at the same time. The find-all jobs also
skip (and log) a single image whose write still fails, instead of ending the whole job.

| Table | Purpose | Notable columns |
|---|---|---|
| `Project` | one dataset/task | `task_type`: `detect`\|`segment`\|`classify` — fixed at creation, drives every downstream tool choice |
| `LabelClass` | a class within a project | `order_idx` (becomes the YOLO class index on export — **keep stable once training starts**), `color` |
| `ImageAsset` | one uploaded image | `status`: `new`\|`auto`\|`labeled`\|`ready`\|`fix`\|`approved` (see §6.3); `split`: `""`\|`train`\|`val`\|`test` — a **manual pin** that `_split_images()` respects before randomizing the rest |
| `Annotation` | one shape on one image | `kind`: `bbox`\|`polygon`\|`classification`; `data` is a JSON string (`{x,y,w,h}` for bbox, `{points:[[x,y]…]}` for polygon, `{}` for classification); `source`: `manual`\|`model`; `confidence`; `origin`: which tool made a model annotation (`sam`\|`autolabel`\|`bootstrap`, `""` = a person or older rows) |
| `DatasetVersion` | a frozen, generated snapshot | `config` (the full `VersionCreate` body, JSON), `stats` (output of `exporter.generate()`), `status`: `building`\|`ready`\|`failed` |
| `ModelWeight` | an uploaded or trained `.pt` | `project_id` nullable = global weight available to all projects; `source`: `uploaded`\|`trained` |
| `Job` and its kinds | every run is **one row** in `jobs` (single-table inheritance on `kind`): `TrainJob` (version_id, model_arch, `pid`, `log_path`, `weights_path`, `run_key` — its folder under `data/runs`), `AutolabelJob` (auto-label, find-all, ranking: `model_name`, counters, `skipped`, `labeled_image_ids`, `log`), `BootstrapRun` (`round`, `phase` training/labeling, `config`, epochs, step ids, `report`). One `status` for all: queued · running · done · partial · failed · cancelled · interrupted · rolled_back. A Bootstrap round's training and labeling steps are rows with `parent_id` = the round, kept off the job list. Pages that used other words get them from their serializer (Train: cancelled → "stopped"; Bootstrap: the phase while running) |
| `ImageScore` | active-learning uncertainty of one image | `image_id` (unique), `uncertainty` 0 (sure) … 1 (torn), `model_name`; deleted with its image |
| `Proposal` | a class-less object outline from generic "find all", waiting for a class | `data` = `{"polygon": [...], "bbox": {...}}`, `score`; becomes a normal `Annotation` once labeled in the editor; deleted with its image |

`Annotation.data_obj` is a convenience property that lazily `json.loads`es `data`.

**Added for agents and history** (all columns are added to old databases automatically; migration 2 gives old
annotations a uid):

| Table / columns | Purpose |
|---|---|
| `AnnotationRevision` *(new)* | one row per change to an annotation: `uid`, `revision`, `op` (create/update/delete/restore), the geometry and class at that time, `source`/`source_model`/`source_agent`, `actor` (human/agent/job), `job_id`. History survives deletion of the annotation |
| `Job` *(new)* | the one job list people and agents see: `type` (autolabel, find_all, bootstrap, train, score_prompts, score, validate…), `status` (queued/running/done/partial/failed/cancelled/interrupted/rolled_back), `total`/`processed`, `params`, `result`, `actor`/`agent`, `request_key` (idempotent starts), `cancel_requested`, `image_states` (each touched image's status before the job — what rollback restores), `ref_table`/`ref_id` (points to the autolabel / bootstrap / train row that keeps its log) |
| `Event` *(new)* | the activity feed: `kind` (job.started, job.done, check.done, class.guidelines, review.set, remark …), `actor`, `message`, `data` |
| `Annotation` + `uid`, `source_model`, `source_agent`, `job_id`, `revision`, `updated_at` | stable identity and provenance; `source` is `manual`\|`model`\|`agent` and is decided by the server from the channel, never trusted from the request body |
| `ImageAsset` + `review_priority`, `review_flags`, `review_note`, `reviewed_by` | what the checks and agents say about an image |
| `LabelClass` + `description`, `prompts`, `min_size_px`, `exemplars`, `rules` | class guidelines; `prompts` are the SAM 3 phrases find-all uses; `rules` is JSON `{count:[min,max], required, inside, learned_from, images_with, present_rate}` (§3.6 `rules.py`) |
| `Project` + `guidelines`, `settings` | project guidelines text; policy overrides as JSON (§3.6 `settings.py`) |
| (migration 4) | `train_jobs`, `autolabel_jobs` and `bootstrap_runs` were merged into `jobs`; the old tables stay in old databases, unused, as a backup |

**Schema upgrades.** `init_db()` (run by the server at startup and by every training
worker) brings any existing `yaap.db` up to date in one transaction:
1. `create_all()` creates tables that don't exist yet;
2. `_add_missing_columns()` compares each model with the table on disk and runs
   `ALTER TABLE … ADD COLUMN` for every column a model has gained — rows that already
   exist get the column's plain default (`""`, `0`, …; computed defaults such as `now()`
   can't be expressed, those rows get `NULL`). A new primary-key or unique column can't be
   added this way; that raises a clear error asking for a migration;
3. missing indexes are created (`create_all` only indexes brand-new tables);
4. `MIGRATIONS` — an ordered list of functions for everything ALTER TABLE can't say (data
   fixes, renames, constraints) — runs the entries this database hasn't seen. SQLite's
   `PRAGMA user_version` stores how many have run; a brand-new database skips them all
   (it is already in the final shape). Append new entries, never edit or reorder old ones.
   `_m1_reset_empty_predictions` is the first: it resets images that an old auto-label
   bug left `auto` with no annotations.

### 3.4 `schemas.py` — request bodies only

Pure Pydantic models used for **input validation**, never returned directly (every router
hand-rolls its own `serialize_*()` dict instead — see below). Notable ones:
- `VersionCreate.approved_only` defaults to `True` — Generate refuses to run unless
  images are QC-approved (or you explicitly uncheck the box in the UI).
- `MergeRequest` — just `source_project_id` + optional `default_split`.
- `TrainRequest.extra` — an escape hatch dict merged straight into `model.train(**extra)`
  in `train_worker.py`, for any Ultralytics kwarg not exposed in the UI.
  `TrainRequest.mode` is `local` or `ssh`; `SshSettings` is the SSH form (no password
  field — key auth only).
- `InferenceRequest.create_missing_classes` defaults to `False`: a model's classes that the
  project doesn't have are dropped instead of being added to the class list.
- `ImagePatch.expect_annotations` — optional list of annotation ids; the PATCH answers
  409 if the image's annotations aren't exactly those (Quick Review's Accept sends it).
- `BootstrapRequest` — base model (empty = `yolo11n` for the task), `epochs` (0 = auto),
  `imgsz`, `conf`, `iou`, `device`, `refresh_unreviewed`.
- `BootstrapRequest.mode` — `relabel` (default) or `fill_missing`, with `fill_classes`, `min_f1` (0.5), `holdout` (true),
  `auto_check` (true), `max_overlap`, `pick_route` (true: per class, SAM 3 vs the model on the same held-out images).
- `AnnotationIn.uid` — the editor sends each annotation's uid, so a save is a diff, not delete-all.
- `ClassUpdate` carries the guideline fields (`description`, `prompts`, `min_size_px`, `exemplars`) and `rules`;
  `ProjectUpdate` carries `guidelines` and `settings`; `ScoreRequest`, `RestoreRequest`, `FindAllRequest`/`FindTarget`
  live here too.

### 3.5 Routers — thin HTTP layer

Every router parses path params, loads the row (`project_or_404` / `image_or_404`), delegates to a service, turns the
service's domain exception (`RuntimeError`, `ValueError`, `SamError`, `InferenceError`, …) into an `HTTPException` with a
readable message, and returns a plain dict. They never talk to the ORM beyond lookups, and **never import from each
other**. What several share lives one level up:

- **`backend/web.py`** — HTTP helpers for main's routers and the members' app: `project_or_404`, `image_or_404`,
  `refuse_if_assigned` (the team lock as a 423) and `save_checked` (the editor's checked save).
- **`backend/serializers.py`** — how rows look in answers: `serialize_ann`, `serialize_image` + `review_fields`,
  `serialize_class`, `serialize_projects` + `project_counts`, `serialize_autolabel_job`.
- `PALETTE` (class colours) is in `config.py`; the status groups (`LABELED_STATUSES`, `PREDICTED_STATUSES`, …) in
  `services/status.py`.

Per router, only what is not obvious:

- **`projects.py`** — counts are computed in a fixed number of SQL queries: `annotated_count` = `labeled` + `approved`
  (an approved image with no boxes is a checked-empty one), `predicted_count` = `auto` + `ready`; `fix` counts as neither.
  Deleting a project goes through `cleanup.delete_project()`, not a bare ORM delete.
- **`images.py`** — the list counts annotations, lowest model confidence, proposals and uncertainty in grouped queries for the
  whole project (0.2 s for 5 000 images; per-image loads took 6 s). Upload, zip import and weight upload are plain `def`
  endpoints so FastAPI runs them in worker threads (as `async def` their synchronous work froze every other request); the
  import reads the zip from the upload's temporary file (5 000 images: 391 MiB instead of 1.4 GB). `PATCH` with
  `expect_annotations` first takes SQLite's write lock (a no-op UPDATE), then compares annotation ids, so a background job
  can't swap predictions between the check and the status change. `DELETE /{iid}` and `POST /delete` (`{"ids": […]}`)
  go through `cleanup.delete_images()`.
- **`annotations.py`** — autosave is one `PUT` with the image's **full annotation set**, diffed by uid
  (`services/annotations.save_set`): unchanged annotations keep their ids, only real changes create revisions, and rapid
  autosaves of one annotation are coalesced (600 s window). It sets the image to `labeled` (`new` if the set is empty).
  Geometry is validated (`AnnotationIn` → 422) and the kind must fit the task. With `expect_ids` the PUT answers **409** if
  the image now holds other annotations — the editor merges instead of silently deleting them; **423** if a team member has
  the image. Boxes of a class deleted meanwhile are dropped (`dropped_unknown_class`). `GET …/history`, `POST …/restore`.
- **`models.py`** — `/api/models` merges DB weights (project + global), `PRETRAINED_MODELS` aliases and RF-DETR variants.
  `/autolabel` and the ranking run as background `AutolabelJob`s polled by the UI. Three safety rules (in
  `services/autolabel.py`): new boxes go through `jobs.drop_duplicates()`; an image is written only if its status is
  unchanged since the job saw it (`jobs.claim_image()`); and "replace existing" deletes old boxes only when there are new
  ones to put in their place. `/autolabel/{jid}/preview` returns the images a job touched; approving there is an ordinary
  `PATCH` of the status. `/system/leaving` and `/system/here` are the idle-shutdown handshake (`jobs.py`).
- **`sam.py`** — `/api/sam/models`, `/api/sam/warmup`, and `POST …/images/{iid}/sam`: a `point` / `box` prompt, or an
  `exemplar` box (the editor's `E`). Stateless: the frontend resends the full point/box set. `POST …/sam/find-all` runs
  over the dataset as an `AutolabelJob` (classes mode → `auto` annotations; generic mode → class-less `Proposal` rows).
- **`datasets.py`** — augmentation preview, raw export, import, merge, and versions: `POST /versions` returns at once with
  `status="building"` (a `BackgroundTasks` job) and the frontend polls. `…/health` computes statistics from the exported
  files and caches them in the version's `stats`.
- **`training.py`** — `trainer.start()` spawns a **separate OS process**, so a crash or `SIGTERM` can't take the web server
  down and `stop()` can kill its process group; `ssh_router` holds the SSH settings and connection test.
- **`bootstrap.py`** — state, start (400 with a reason, 409 while a round runs), progress, stop. **`jobs.py`**,
  **`activity.py`**, **`quality.py`**, **`feedback.py`**, **`team.py`** — the job list (cancel / rollback), the event feed,
  health / validate / queue / coverage / check / rules, corrections and remarks, and team mode (§11b). Endpoint lists: §10.

### 3.6 Services — the actual logic

- **`storage.py`** — the on-disk layout and the one function every upload goes through, `save_upload()`: it checks the bytes
  are a readable image (nothing is written for a corrupt file), de-duplicates names (`_1`, `_2`), stores an EXIF-rotated
  photo **upright** (re-encoded once, so rotation never has to be handled downstream — RF-DETR's loader included), stores
  formats a browser can't show (TIFF, 16-bit) as 8-bit PNG, and builds a 320 px thumbnail. Import and upload share it, so
  behaviour is the same everywhere.
- **`sam.py`** — SAM 3 in two forms: `SAM` for click/box prompts (`predict()`) and `SAM3SemanticPredictor` for find-all
  (`predict_all()` with a box exemplar, `predict_phrases()` with text, which needs ultralytics' CLIP fork, §5). Only names in
  `SAM_MODELS` are ever loaded (a `.pt` is a pickle). **GPU sharing:** each copy is ~2 GB, so one lives on the GPU and the
  other is parked in CPU RAM (`_use()` / `_park()`, ~1 s to swap vs ~8 s cold) under one `_gpu_lock`. Click/box prompts reuse
  the image's encoding (`_prompt_cached()`: first prompt ~2.2 s, later ones ~0.03 s); it is dropped when the image changes.
  Find-all decodes a copy downscaled to 1280 px and runs at SAM 3's native **1008 px** (`FIND_ALL_IMGSZ`; ultralytics'
  default 640 → 644 lost small objects: on VisDrone F1 .71 → .75, tiny-object recall .32 → .73), retrying once at 644 on
  CUDA out-of-memory. Masks become polygons in `mask_to_polygons()` (anything under `min_area=60` is dropped).
- **`inference.py`** — the auto-label counterpart: cached YOLO / RT-DETR / RF-DETR loading; `resolve_weights()` turns
  `"weight:<id>"` into a path. `predict()` branches on task and always returns `{class_name, kind, data, confidence}` — the
  same shape as hand-drawn annotations, so predictions go straight into the `Annotation` table. `is_rtdetr_arch()` only picks
  the loader. **Why trained RT-DETR weights are tagged:** after `resolve_weights()` a fine-tuned path no longer contains
  "rtdetr", so the family travels as `params["is_rtdetr"]` through training and the new `ModelWeight.arch` is stored as
  `"rtdetr:<file>"`; YOLO weights keep their plain value. `uncertainty()` scores one image for active learning: detection
  uses `1 − mean confidence of detections ≥ 0.25` (nothing found = 0.5; "the most ambiguous detection decides" saturated on
  busy images and did not track model errors), classification the normalized entropy. Segment output is simplified
  (`simplify_polygon()`, Douglas-Peucker 0.008 × perimeter, like SAM's) so a mask becomes an editable polygon of ~10 points.
- **`augmenter.py`** — wraps `albumentations`: `build_preprocess()` (resize stretch/letterbox, grayscale), `build_augment()`
  (every UI control → a transform), and `apply()`. **Polygons go through `KeypointParams`**, each vertex tagged
  `ann_idx * 100000 + point_idx` and regrouped afterwards — albumentations has only bboxes and keypoints, so this is what keeps
  masks valid under rotation/shear/flip. Polygons that degenerate after cropping are dropped.
- **`exporter.py`** — `generate(db, project, version)`: filter images, split into train/val/test (`_split_images()` **respects
  `ImageAsset.split` pins first**, then shuffles with a fixed seed), preprocess every image once, and for the train split only
  add `multiplier − 1` augmented copies (**val/test never get augmentation**). detect/segment always get `images/` + `labels/`
  per split plus `data.yaml` (so every version is trainable in-platform); classify uses class folders and refuses `coco`.
  `config["format"] == "coco"` additionally writes one flat copy of the images plus `_annotations.coco.json` per split
  (`_write_coco_json()`, Roboflow layout; the validation folder is `valid/`; category ids are 1-based; a polygon gets a
  single-ring `segmentation` and its enclosing `bbox`) — strictly additive, so images end up on disk twice. The stats it returns
  include `source_images` per split (the Versions view's real percentages), `split_ids` (Test model reads its images from
  here, not by re-splitting), `skipped` (what could not be written, with the reason), `bad_annotations` and `tiny_dropped`
  (labels under 4 px² after resize). `data.yaml` has no `path:` key, so a downloaded zip trains as-is elsewhere.
  `export_raw()` is the quick path: no version row, no split or augmentation, YOLO only; a second image with the same stem
  becomes `x_<id>`; it writes `classes.txt` (so a re-import keeps the order), each request in its own temporary folder
  (two downloads at once used to delete each other's files), removed after the response (`remove_export`).
- **`jsonsafe.py`** — `RejectNonFinite` (ASGI middleware: a JSON body with NaN / Infinity → 422 before any route), `SafeJSONResponse`
  (the app's default response: a non-finite number already stored is written as null) and the validation-error handler; installed
  on the main app and the members' app. `inference.announce_download()` / `alias_present()` / `_load_failure()` tell a person when a
  pretrained model is fetched on first use and what to do offline; `/api/models` lists `downloaded`.
- **Request checks** (`schemas.py`, `settings.py`, `inference.check_task`, `idfloor.py`): `VersionCreate` / `TrainRequest` /
  `InferenceRequest` validate ratios, sizes, epochs, batch, confidence; `inference.model_task()` / `check_task()` refuse a model of
  another task in Auto-label and Train (Bootstrap had its own check); `settings.py` has numeric ranges (and refuses non-finite
  numbers); `idfloor.py` keeps the highest project id ever used in `data/project_id_floor`, so SQLite cannot hand a deleted
  project's id to a new one. `mcp/server.py` turns argument errors into the YAAP error envelope (`_argument_error`).
- **Rollback and the rule check:** `checks.check_images(on_route=…)` reports each status it changes; the fill passes
  `tracker.touched`, so `jobs.rollback` restores those statuses too and clears the check's note and flags.
- **`boxes2masks.py`** — Boxes → outlines (segment projects): a SAM box prompt per box, the mask whose box overlaps the given one
  by ≥ 0.5 replaces the box (class kept, `origin=sam`), others stay boxes; images → `auto`; an `AutolabelJob` of type
  `boxes_to_outlines` (cancel, rollback, `back_to_review`); `POST /api/projects/{pid}/sam/boxes-to-outlines`.
  `rules.py` learns `area` (a share of the image) and `checks.py` routes outlines outside it (`size_outlier`);
  `quality._stats` computes `edge_ok` (classes whose person-made shapes often touch the border).
  `bootstrap.auto_epochs(n, imgsz)` aims for `STEP_BUDGET` optimizer steps. The Auto-label status endpoint keeps `cancelled`.
  `augmenter.compose_staged()` shifts polygon points by half a pixel around the augmentation (flips are exact); the COCO export
  writes the polygon's area; deleting a class resets images left without annotations to `new`.
- **`geometry.py`** — one rule for every stored shape, whoever draws it: `normalize(kind, data, width, height, task)` clips a box
  to the image (entirely outside → refused), drops duplicate / closing vertices and clips an outline, refuses an outline with
  fewer than 3 points, no area (its points on a line) or that crosses itself (`crosses()`, vectorised, skipped above 20 000
  vertices), and gives the project's kind — a detect project keeps boxes (an outline becomes its bounding box), a segment
  project keeps outlines (a box becomes a 4-point rectangle). Used by the editor's save (`web.save_checked`, so the members'
  app too — an untouched old shape never blocks a save), the importer and the agent's `update_annotations`; the frontend has the
  same crossing test (`polyCrosses`, `shared/shapes.js`) and takes a vertex edit that would cross back before it is sent.
- **`importer.py`** — the inverse. `import_zip()` reads class names from `data.yaml` / `classes.txt`, treats **any** image
  in the zip as an entry and matches its label file by path (`…/images/x.jpg` → `…/labels/x.txt`, then next to the image, then
  the `x.txt` sharing the most folders — so `train/x.jpg` never gets `valid/x.txt`), pins `split` from a `train`/`val`/`test`
  path part, and reports malformed label lines (`label_lines_skipped`) instead of aborting. Classes match **by name** (same
  `_get_or_create_class` as auto-label). `merge_project()` copies images through `save_upload`, maps classes by name, and
  refuses mismatched `task_type`s.
- **`trainer.py`** / **`train_worker.py`** — `start()` resolves the weights, opens a `TrainJob` and `Popen`s
  `python -m backend.services.train_worker --job <id>` with `start_new_session=True`, so `stop()` can `os.killpg()` the tree
  including DataLoader workers. The worker opens its own session, trains, and registers `best.pt` as a global `ModelWeight`
  (the annotate → train → auto-label loop). `refresh_status()` flips a `running` job whose worker is gone to `failed`
  (container restarted mid-training); "gone" is `worker_alive()`: reap a finished child, then accept a pid only if
  `/proc/<pid>/cmdline` really is `train_worker --job <this id>` — after a restart pids start over and a stored one can belong
  to any process. `kill_worker()` makes the same check. `launch()` is shared with Bootstrap. SSH jobs go through `run_ssh()` →
  `ssh_runner.run_job()`.
- **`ssh_runner.py`** / **`remote_train.py`** — training on another machine, key auth only (`BatchMode=yes`,
  `StrictHostKeyChecking=accept-new` with YAAP's own `data/ssh_known_hosts`); settings in `data/ssh.json`; host/user are checked
  against option injection (`-oProxyCommand=…`). A job: copy the version and `remote_train.py` (rsync, falling back to scp),
  start `nohup setsid sh -c '…'` remotely (it writes `pid` / `exitcode` files), stream `train.log` with `tail -F` (resuming from
  the byte offset after a drop, giving up after 15 minutes), copy the run folder back and register `best.pt`. Stop kills the
  remote process group; delete can remove the remote `run_<n>` / `job_<n>` folder (never any other path). `remote_train.py` is
  standalone (it cannot import `backend`).
- **`health.py`** — `compute(vdir, task)` reads an exported version: images per split, empty images, labels per class and split,
  imbalance, objects-per-image, size/aspect statistics, duplicates by MD5 (within a split, and across splits = leakage),
  warnings and a 0–100 score.
- **`bootstrap.py`** — one round = train a small YOLO on every person-checked image (`PERSON` statuses; approved-empty images
  train as background), then label the targets → `auto`. A round is **one `BootstrapRun` job** with a training step and a
  labeling step as child rows (§3.3). `_plan_round()` validates (≥ 5 labeled images; classify needs two classes) and `start()`
  copies the training set into the training step's run folder — **copies, never links**, because ultralytics re-saves JPEGs it
  thinks are corrupt in place — validation = the training images, `auto_epochs` (300 for ≤ 15 images down to 50 for 90+; the old
  100–150 under-trained small objects: F1 .38 vs .51) and `auto_batch`. Models record their tool in `Annotation.origin`; a round
  replaces only its own earlier guesses and keeps SAM / auto-label predictions unless `relabel_other_tools`. In the worker
  `track_epochs()` mirrors progress and `label_phase()` writes image by image through `_save()`, only if the image's status is
  unchanged (`jobs.claim_image`); one failing image is skipped, all failing fails the round. `refresh()` fails a round whose
  worker died silently (with a grace period while launching).
  **`fill_missing` mode** adds classes to images that already have labels: it trains on **person-labeled images only** (machine
  labels lack the very classes being filled and would teach background), holds ~20 % (≥ 2) out when there are ≥ 10
  (`pick_holdout`), scores the model per class on them (classes to fill: `fill_classes`, default the classes with no saved prompts, or
every class when all have prompts — `default_fill_classes`), adds boxes only for classes at F1 ≥ `min_f1` to every image that is not a
  person's (`FILL_STATUSES`) through `drop_duplicates` — **nothing is replaced or removed, statuses stay** — then runs
  `checks.check_images`. The result is in `BootstrapRun.report`; rollback removes the added boxes.
  **`pick_route`** (default on): `_sam_holdout` runs SAM 3 with each class's saved prompts on the same held-out images (phrases
  pooled, near-copies dropped as find-all does); per class `route` = `sam` (SAM ≥ model, a tie, or nothing to compare on —
  nothing added), `model` (added; for a class with prompts SAM's unreviewed objects of it are removed first in `_fill_save`,
  recorded with the round's job id so rollback brings them back) or `none`. `report.replaced_classes`; the round's message lists
  the routes.
- **`jobs.py`** — everything shared by background jobs: `open_job`, `Tracker` (progress + each image's status before the job
  wrote it), `close_job` (stopped early but wrote something = `partial`), `cancel`, `rollback`, `emit` (an event), idempotent
  starts by `request_key`. `drop_duplicates(new, existing, max_overlap)` keeps one box per object for every model-based path:
  best score first; dropped if it overlaps a kept or existing box by IoU ≥ 0.5 with the same class (`SAME_CLASS_IOU`) or ≥
  `max_overlap` (0.7) with any class; existing annotations win; polygons compare by area (`poly_iou`, a 256 px raster — two
  triangles splitting a square share a box, not an object). `claim_image(db, iid, seen)` is a no-op `UPDATE … WHERE status =
  seen` that takes SQLite's write lock and tells whether a person changed the image since the job picked it, so check and writes
  are one atomic step (and it refuses images a team member has). **Idle shutdown:** `/system/here?tab=<id>` every 20 s and
  `/system/leaving` on close; while another tab was seen in the last 60 s nothing arms. `request_leave()` writes `data/.leave_at`
  when idle or `data/.leave_pending` while a job runs; `job_finished()` turns pending into `.leave_at`; `cancel_leave()` removes
  both; `fail_interrupted_jobs()` runs at startup and drops a `.leave_pending` left by a dead job. `busy_reason()` refreshes
  training jobs first so a dead worker doesn't hold a shutdown forever.
- **`annotations.py`** — the one place annotations are written (`add` / `change` / `remove` / `save_set` / `restore_*` /
  `rollback_job`), each recording an `AnnotationRevision`. The caller names the actor (`human` → `manual`, `job` → `model`,
  `agent` → `agent`, `member` → `manual` + `annotator`); the server decides provenance. `rollback_job` removes what the job
  added, restores what it replaced, and **keeps annotations edited since** (`kept_later_edits`). `guard()` refuses writes to an
  image a team member has.
- **`status.py`** — the image status machine by actor (§6.3): `set_status(im, new, actor, settings=…)` raises `StatusError`
  with a code; `restore()` and `after_machine_edit()` are the two writes that are not an actor's transition.
- **`settings.py`** — per-project policy (JSON over `DEFAULTS`): `review_mode`, `agent_can_approve`, `agent_can_create_classes`,
  `agent_visual_access`, `max_images_per_agent_job`, `visual_review_budget_images`, `bootstrap_uses_reviewed`,
  `confirm_scope_above`, `auto_accept`. `update()` refuses unknown keys and wrong types; agents can read, not change.
- **`autolabel.py`** / **`findall.py`** — the loops behind the auto-label, ranking and SAM find-all endpoints (`start` validates and
  registers, `run` loops). Classes-mode find-all uses each class's saved prompts and touches only images with no annotations.
- **`prompts.py`** — scores candidate SAM 3 phrases against up to 12 person-labeled images (greedy IoU ≥ 0.5 matching → precision /
  recall / F1 per phrase); F1 ≥ 0.5 = "covered". Writes nothing.
- **`rules.py`** — learns per-class rules from ≥ 5 person-labeled images: `count` = [min, max] where present, `required` = on ≥
  90 % of images, `inside` = the outermost class holding ≥ 90 % of its boxes. **Caveat:** "labeled" includes approved images, so a
  biased approved subset can make a class look "required" — correct it with `set_class_guidelines(rules=…)`.
- **`checks.py`** — `check_images()` rule-checks `MACHINE` statuses only (never a person's boxes, never approved/empty images,
  never an image a team member has): removes boxes outside the class they always sit in, flags `missing_class` / `extra_boxes`,
  writes a "Rule check …" note and routes the image to `ready` or `fix`. Structural, not visual — the note says so.
- **`coverage.py`** — per class: who labeled it, images missing it, a `state`; plus `stage` / `next_step` / `who`, derived from
  the project's state so it survives a new session (`label_examples → score_prompts → find_all → label_missing → fill → check →
  label_rest → review → done`). A failed scoring run does not count as scored.
- **`quality.py`**, **`feedback.py`**, **`preview.py`** — review flags and priority / validation / the review queue; per-class
  correction statistics from revision history plus typed remarks; JPEG pictures for agents (≤ 1024 px: overlays, contact sheets,
  class crops).
- **`cleanup.py`** — `delete_images()`: removes the files and thumbnails, the ORM cascade takes annotations, revisions,
  proposals, scores and team assignments; one `images.deleted` event. Refused (409) while a labeling run (`jobs.busy_with`) or
  a version build is going on in the project; an image with an open team assignment is skipped (`skipped` with a reason;
  423 for the single `DELETE`). Built versions keep their own copies. Not an agent tool: a person decides what to delete.
  `delete_project()`: the ORM cascade covers images, classes and versions; this also stops and deletes training
  jobs and Bootstrap rounds (run folders, logs, registered weights), uploaded weights (the file only if YAAP stored it and no other
  row uses it), and the project folder. Remote SSH folders are left alone.
- **Team mode** (`services/team/`, `team_app.py`) — §11b.

---

## 4. Frontend

No framework, no bundler. Plain script tags load in the order `index.html` lists them: `api.js` → `editor.js` →
`shared/*.js` → `views/*.js` → `team.js` → `app.js` (last: it starts the app on `DOMContentLoaded`; every file
before it only defines functions). Their top-level functions are globals. The frontend tests read the same list
from `index.html`, so a new file only has to be added there.

### 4.1 `index.html` — the shell

Fixed chrome that never gets replaced: a `.topbar` (brand — logo image + name +
subtitle — current-project breadcrumb + task badge injected by `app.js`, and a device
chip showing CPU/CUDA status), a `.rail` (the left nav — hidden until a project is
open), a `<main id="stage">` that every view function overwrites wholesale via
`innerHTML`, a toast host, and a single reusable `<dialog id="modal">` (used today only
for "new project").

A `.watermark` div (fixed, centered, `pointer-events:none`, `z-index:0`) sits behind
everything as the first element in `<body>` — two faint lowercase lines, "yet another
annotation platform" / "powered by ComputerVisionAIHub" (the second brighter than the
first). It only shows through empty space: `.topbar`/`.shell` were given
`position:relative;z-index:1` specifically so their own opaque backgrounds paint over
it rather than the watermark bleeding through solid panels. The brand logo
(`frontend/img/yaap-logo.png`, 256×256) and favicon (`frontend/img/favicon.png`, 64×64)
are both generated from `YAAP_logo.png` at the repo root via Pillow — regenerate them
with a one-off resize script any time that source file changes, there's no build step
wired up to do it automatically.

### 4.2 `api.js` — API client

One object, `API`, with one method per endpoint. `API._j()` is the shared JSON
fetch-and-throw helper — every other method is a one-liner calling it, except the ones
that need `FormData` (`upload`, `importDataset`, `uploadWeight`) or a raw blob
(`augPreview` returns an object URL). `API.request()` is the one place a request is made, retried and failed (the members'
browser calls it too, with its own header — `member.js`). **Errors:** every failure is an `Error` with `.status` (0 = no
answer), `.offline` (the server could not be reached; the message says so) and the server's `detail`, so a page can react to a
specific code (the editor merges on 409 and turns read-only on 423; a member's browser goes to the key page on 401) — those
reach the page untouched. **Retries:** a `GET` with no answer or a 502 / 503 / 504 is retried twice (0.5 s, 1.5 s;
`API.retryDelays`); a write is **never** retried — the editor's save protocol decides itself when to send again, and a blind
second `POST` could start a second job. `tests/frontend/api.test.html` covers it.

### 4.3 `app.js` and `views/` — router + one file per page

A tiny hash router in `app.js`: `#/` → `viewHome()` (project grid), `#/p/<id>/<view>` → a view function from the dispatch
table in `route()`, each defined in `views/<page>.js`. Global mutable state is one object, `S` (current project, image list,
current image index, the live `Editor`, poll handles, remembered filters). A view sets `$("#stage").innerHTML`, wires its
handlers and fetches its own data; there is no component model, every navigation re-renders. `toast(msg, kind, ms)` is the
shared notification. How each page is used: [USAGE.md](USAGE.md) A1–A5.

**Hand-offs.** A page that opens another on a particular image or subset calls `openView(view, hints)` (or `setHandoff` when it
renders the page itself); the opened page reads them once with `takeHandoff(view)`. `route()` drops a hand-off meant for any
other page, so a stale hint can't open the wrong image later. Keys: `annotate` `{ imageId, scope, warnIfAnnotated }`, `review`
`{ mode, imageId, only, member }` (the Review rail item and the review screen share `review`).

**Rail and tabs.** The rail has one item each for Dataset (`viewGenerate` + `viewVersions`) and Train (`viewTrain` +
`viewTestModel`); they stay separate routes, `groupTabs()` draws a tab bar of links above each, and `RAIL_OF` maps `versions`,
`testmodel`, `quickreview`, `distribute` to the item that stays lit.

Views, in rail order:

- **`viewOverview`** — built from three light calls, not the image list: `/quality/health`, `/quality/coverage` (next step and
  who does it) and `/activity`. A **What's next** card with buttons that fit the stage, a bar of images by status, the class
  table, recent activity, and (team mode) a per-member table.
- **`viewImages`** — filter chips with live counts (`QC_FILTERS` / `qcMatch()`; **To review** = `REVIEWABLE`), tiles with
  open / approve / send-back / erase, **Size** and **Most doubtful first**, **Check labels**. Also the drop bar and the
  **⋯ Dataset** dialog (`uploadFiles`, `dropZoneHtml`, `wireDropZone`, `datasetDialog`; `#/upload` still opens this page).
  **Paging:** every long list shows 50 at a time (`pageCount`, `pageSlice`, `pagerHtml`, `mountPager` in `shared/paging.js`;
  `S.qcPage` resets on a filter or sort change); the image list is gzipped (§3.1) but still fetched whole.
- **`viewReviewQueue` / `viewQuickReview`** — the review screen: one image filling the window, `review` mode (Accept `A` /
  Reject `R`, drains the queue) or `approved` mode (browse, revert). One SVG whose `viewBox` is zoomed and panned; labels and
  outlines are sized in *screen* pixels (`annotationShapesSvg(…, { fontSize, strokePx })`, redrawn when the zoom changes).
  Overlay prefs persist in `localStorage` (`yaap.reviewView`). Removing a box uses `PUT …/annotations` with `expect_ids`;
  Accept sends `expect_annotations` and on a 409 re-renders. *Parts* over one session object `R` (`review.js` owns the data and
  HTML): `createReviewViewer(R)` (`review-viewer.js`: zoom / pan / selection / prefs / chips) and `createReviewDecisions(R)`
  (`review-decide.js`: accept / reject / send back / remove box / approve all). Keys and their clean-up stay in the entry.
- **`viewClasses`**, **`viewActivity`** — classes with guidelines and agent policy; the job list (cancel / roll back) and event
  feed.
- **`viewAnnotate`** — the canvas editor (§4.4–§4.5). It loads the images — without the approved ones (`MODE.editor.hideApproved`;
  kept when the hand-off asks for that image or for the `approved` scope; a member's editor uses its own `filterImages`) —
  builds the HTML and a session object `A`, then
  creates its parts, each a `createXxx(A)` factory that owns some state and returns what the others may call (`A.saver`,
  `A.side`, `A.decisions`, `A.walk`, `A.sam`, `A.nav`; `A.editor` is the canvas `Editor`): `annotate-save.js` — dirty state,
  save / merge / read-only, leaving the page (`dirty`, `editingImage`, `editGen`, `saving`, `serverIds`, `baseline`);
  `annotate-side.js` — class list, annotation list, classification tag; `annotate-decisions.js` — Approve / Done, Reject, Mark
  empty; `annotate-walk.js` — the class picker and the find-all / proposals walkthrough (`walk`); `annotate-sam.js` — the SAM
  strip and prompts; `annotate-nav.js` — Prev / Next and loading an image. Parts call each other only through `A`, when a user
  acts. **Most uncertain first** (shown once images are ranked) walks by `uncertainty`.
- **`viewAutolabel`** — six tabs (`setAlTab`, remembered in `S.alTab`): Bootstrap · Run a model · SAM 3 · Active learning ·
  Weights · **Agent** (red: `.tab-red`, `.tab-red-card` — pictures an agent looks at can leave the machine). All panes are in the
  DOM, toggled with `hidden`; each is wired by its own function (`wireRunModel`, `wireFindAll`, `wireRanking`, `wireWeights`,
  `mountBootstrap`). Bootstrap's card is built once per run+status and updated in place by `pollBootstrap()` (1.5 s) so the log
  stays scrollable and Stop clickable. A running job polls `watchAutolabelJob()` (progress bar + `.logbox`), then
  `renderAlPreviewGrid()` shows the touched images (same `annotationShapesSvg()` as the review screen) with per-card and bulk
  "Approve → To review".
- **`viewGenerate`** — the split / preprocess / augmentation form; every op renders from one `AUG_DEFS` array, so a new op is a
  one-line addition. The export-format select is hidden for classify projects (COCO has no classification convention).
- **`viewVersions`** — polls every 3 s while a version is `building`; per-split percentages from `source_images`; **♥ Health**
  (`healthHtml()`).
- **`viewTrain`** — three tabs over panes rendered up front (`wireTrainTabs`), one shared job list (`mountTrainJobs`, polled every
  3.5 s; SSH jobs carry a 🔌 badge). *Local* and *SSH* (`wireLocalTrain`, `wireSshTrain`) expose every Ultralytics `train()`
  hyperparameter from `TRAIN_HYPERPARAMS` / `TRAIN_AUG_DEFS` (`renderHpRow()`); **every row is opt-in** (`collectTrainExtra()`
  sends only ticked rows, a `bool3` row is a tri-state select), so nothing silently overrides an Ultralytics default. *Colab*
  (`wireColab`) is a `.train-colab` card with a red border — the one deliberate "leaves your machine" path. The `AUG_OVERLAP` map
  (op key → ultralytics kwarg) is shared with Generate's snippet, so the two can't drift apart.
- **`viewTestModel`** — runs weights over a version's test images, paged through the server.

### 4.4 `editor.js` — the `Editor` class

One class wrapping one `<canvas>`. All annotation coordinates are in **image pixel space**; a `{s, tx, ty}` view transform is
applied only at draw time (`toScr()` / `toImg()`), so zoom and pan need no re-normalizing. `Editor` never touches the DOM
outside its own canvas: it talks to the page through callbacks (`opts.onChange`, `onSelect`, `onToolKey`, `onClassKey`,
`onSamPrompt`, `onSamAccept`, `onSamFindAll`, `onSamState`, `onPendingShape`, `onHistory`).

- **Tools:** `select` (8 handles for a bbox; for a polygon drag a vertex, click an edge to insert one, click a vertex *without
  dragging* to delete it, never below 3), `bbox`, `polygon` (close by clicking near the first vertex, double-click or Enter),
  `pan`, `sam`. Click-vs-drag for vertex delete is a 4 px movement threshold (`d.moved`), so a genuine drag always moves.
- **SAM state** (`samPts`, `samBox`, `samPending`) lives on the instance because it shares the draw loop and hit-testing
  with real annotations; `_drawSam()` also draws the "find all" walkthrough (current result with a glow, labeled ones in
  their class colour, the rest dimmed).
- **Keys** are handled centrally in `_key()`: `V/B/P/H/S` tools, `1–9` / `0` pick a class (and label a freshly drawn box that
  waits for one), `Enter` closes a polygon / accepts a SAM mask / labels a waiting box, `Esc` clears SAM state or the draft,
  `Delete` removes the selection, `E` (SAM tool) = find all like the boxed one. Ctrl-click toggles a pending SAM result.
- **Picking and limits:** a click selects the **smallest** shape under the cursor (Alt-click cycles a stack) — on dense images
  "the last drawn" left a third of the boxes unselectable. A drag reports its change once, on mouseup. Boxes are clipped to the
  image; a drag over 4 *screen* px makes a box (1–4 px objects at high zoom); inside a box under 24 screen px a drag moves it
  instead of grabbing a handle. A resize keeps zoom and pan; only a new image fits.
- **Undo / redo:** `checkpoint()` snapshots `anns` (JSON) just before a change — the editor's own gestures call it, and so does
  the page before every edit it makes; a gesture that changed nothing removes its step (`_dropIfUnchanged`). `undo()` / `redo()`
  go through `onChange`, so the result is autosaved; mid-polygon, `undo()` removes the last point. History is kept per image key
  (≤ 100 steps) for the life of the editor. `Ctrl/Cmd+Z`, `+Shift+Z`, `+Y`.

**Autosave** (`annotate-save.js`) — edits are saved 700 ms after the last change, one save at a time; an edit made during a
save is sent right after it (`editGen`) and only a save that covered every edit shows "saved". `go()` / Exit / the rail save
first and **stay** if the server didn't take it (it keeps retrying every 5 s); closing the tab with unsaved changes asks and
sends them with a `keepalive` request. Saves carry `expect_ids`; on a 409 the editor merges (keeps the user's edits, adds what
appeared elsewhere, accepts remote deletions only of annotations the user didn't touch) and saves again; on a 423 the image
turns read-only. A SAM answer arriving after the user moved to another image is dropped.

### 4.5 SAM-assist flow (frontend half, `annotate-sam.js` and `annotate-walk.js`)

1. Selecting the `sam` tool lazy-loads `/api/sam/models` once (`init()`), remembers the model variant in `localStorage`, and calls
   `POST /api/sam/warmup` in the background so the first click doesn't pay the model load. Once SAM is loaded the warm-up
   returns at once (`sam.is_warm`) — it used to move both copies to RAM and back (5 s) and drop the cached image on every
   editor open, so the first click after it took 2.6 s instead of 0.2 s.
2. Every click, shift-click or box drag fires `onSamPrompt` → `run()` → `callSam()`, which POSTs the accumulated point/box set
   and stores the masks on `editor.samPending`. Clicks made while SAM is busy are re-sent once it answers.
3. `updateStrip()` toggles Accept/Discard and `renderLabelPick()` shows a chip per class next to the first mask: **clicking a chip
   labels and accepts in one step** (`accept(clsId)`); the Accept button / Enter still uses the sidebar's active class.
   `accept()` turns each mask into an annotation — the bbox for a `detect` project, the polygon for `segment` — saved with
   `source: "model"` and the mask's score, even though a person placed it.
4. The `#samSimplify` range (0.001–0.03, default 0.008, the backend's own default) updates its label on `input`; on `change` (one
   request per intentional change) it is stored and, if a prompt is active, re-runs it to re-segment at the new level.
5. **Find all like this** (`E`): with a box drawn, `findAllLikeThis()` sends it as an `exemplar` prompt and `A.walk.start()` walks
   the matches (`focusWalk` / `revealBox` glide each one to the middle of the area left of the class panel, zooming in on a
   tiny one — up to 6× the fitted view — and out for one bigger than the view): pick a class (click or `1–9`) → next; `Del` / `X`
   erases a wrong match; `←` / `→` skip; `Enter` keeps the labeled ones (`finish`); `Esc` / ✕ do the same (they used to
   discard). Leaving mid-walk never loses labeled ones: `walk.commit()` runs from `labelPendingShape()` (next image, Exit,
   rail), `S.flushSave` (closing the tab) and the editor's `onSamClear` hook (another tool, `Esc` — `clearSam()` calls it unless
   `load()` clears for a new image). The same walkthrough labels generic find-all proposals (`startProposalWalk()`).
   Both `S` and `E` results go through `alreadyLabeled()`: left out when IoU ≥ 0.7 with an existing shape (outlines as
   outlines), or when ≥ 90 % of the result lies inside one and fills ≥ 40 % of it — nested smaller objects are kept.

### 4.6 `yaap.css` — design tokens

Everything themeable is a CSS custom property on `:root`: background / panel / line / text colours, the primary accent
(`--amber`, currently yellow `#FFC531` — the name is kept for compatibility), `--radius` / `--radius-pill` and the two font
stacks. Swapping the look is a matter of editing the ~20 variables at the top (see §7 for a caveat). Each selector's look
is stated once, next to its component; the last section of the file holds new components plus the few rules that must come
after rules above them with the same specificity (e.g. `.btn` padding after `.qr-btn`). Spacing that page templates used to
write inline is a **layout helper** class (`mt-16` = `margin-top:16px`, `flex-1`, `w-80`, …; `!important`, as the inline style
they replace beat every component rule); only values computed from data (a class colour, a width in %, a CSS variable) stay
inline, and so do properties a script sets at run time on an element it finds by id.

---

## 5. Docker packaging

`Dockerfile` has two build targets sharing one final shape:
- **`cpu`** — `python:3.11-slim` + CPU-only torch wheel.
- **`gpu`** *(default — the last stage)* — `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` +
  CUDA 12.4 torch wheel + `python3.11` from apt.
The images contain no tests and no test tools; `.dockerignore` keeps tests, tools, notes, docs (except the portable launcher) and `seg_models/` out of the
  build context.

Both create a non-root `yaap` user (`ARG UID/GID`, default 1000/1000 — override at build
time to match your host user via `docker-compose.yml`'s `UID`/`GID` env vars) and
`chown -R yaap:yaap /app` at the end of the build. The container still starts **as
root** (no `USER` directive), because `entrypoint.sh` needs root just long enough to
`chown` the two bind-mounted volumes (`/app/data`, `/app/seg_models`) — fixing ownership
on host directories that may have been created by an earlier root-owned run — before it
execs `su -s /bin/sh yaap -c /app/start.sh` to drop privileges for everything else,
including the actual `uvicorn` process and the optional weight preload.

`docker-compose.yml` defines `yaap` (GPU, default profile) and `yaap-cpu` (opt-in via
`--profile cpu`), both binding `127.0.0.1:8811` only (not reachable from the LAN unless
you deliberately change that), both mounting `./data` and `./seg_models`.
`PRELOAD_MODELS` is a space-separated list of Ultralytics asset names downloaded once at
first boot (`start.sh` → `attempt_download_asset`, default `sam3.pt yolo11n.pt yolo26n.pt yolo11n-seg.pt yolo11n-cls.pt` —
`yolo26n.pt` is what ultralytics' AMP check loads before GPU training, the `-seg` / `-cls` ones are Bootstrap's defaults for
outlines and classification; a training run that cannot download its base model offline says which file is missing); `start.sh` also fetches
the `Arial.ttf` font every training's dataset check wants. Pretrained aliases always resolve to
`data/models/<alias>` (`inference.alias_path()`), so preloaded files are used offline and missing
ones download there — not into the container layer. Set `PRELOAD_MODELS` to `""` to stay fully
air-gapped and upload `.pt` files through the UI instead.
Run commands inside the container as the app user — `docker compose exec -u yaap yaap …` — a root
`exec` creates root-owned files in the bind-mounted `data/` (training then falls back to a private
config folder, `trainer.worker_env()`, and says so in its log).

Additions for the newer features:
- Both images install `openssh-client`, `rsync` and `git` (SSH training; `git` because
  `requirements.txt` installs ultralytics' CLIP fork from GitHub, which SAM 3's text and
  exemplar prompts need, together with `ftfy` and `regex`).
- The GPU stage upgrades pip first: Ubuntu 22.04's apt pip (22.x) can't build
  pyproject-only packages and would install the CLIP fork as `UNKNOWN 0.0.0` with no
  `clip` module.
- `docker-compose.yml` mounts `~/.ssh` read-only at `/home/yaap/.ssh` (key auth for SSH
  training; the host user's UID must match the container's) and sets
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (less GPU memory fragmentation).
- `start.sh` calls `python`, not `python3`: in the GPU image `python3` is the system 3.10
  without the packages, `python` is the 3.11 that has them.

---

## 6. Data model details worth knowing

### 6.1 On-disk layout

```
data/
├─ yaap.db
├─ ssh.json            SSH training settings (no passwords)
├─ ssh_known_hosts     host keys YAAP has accepted (StrictHostKeyChecking=accept-new)
├─ .leave_at           idle shutdown armed: watch-idle.sh stops the stack 60 s after this time
├─ .leave_pending      tab closed while a job ran: becomes .leave_at when the job ends
├─ models/            global + uploaded .pt cache (also YOLO_CONFIG_DIR)
├─ runs/               job_<id>.log + raw ultralytics run folders
│                      (job_<id>/dataset/ = Bootstrap's temporary training set, deleted after training)
└─ projects/<pid>/
   ├─ images/          originals, exif-transposed once at upload
   ├─ thumbs/          320px JPEG previews
   └─ versions/v<id>/  generated dataset (train/val/test + data.yaml) + v<id>.zip
seg_models/             SAM .pt weights (sam3.pt — the only SAM backend now)
```

### 6.2 Annotation `data` shapes

| `kind` | `data` |
|---|---|
| `bbox` | `{"x": float, "y": float, "w": float, "h": float}` — top-left + size, image pixels |
| `polygon` | `{"points": [[x, y], ...]}` — image pixels, in order |
| `classification` | `{}` — the class_id itself is the label; at most one per image |

### 6.3 `ImageAsset.status` state machine

Six values, enforced in one place — `services/status.py` — **by actor** (human, agent, job, policy). `PATCH
/images/{iid}` with an unknown status answers 422. A database from before the six-status scheme is migrated on start
(`db._m3_six_statuses`): unannotated → `new`, auto-annotated → `auto`, annotated → `labeled`, review → `ready`,
needs_reannotation → `fix`, empty → `approved`; a job's saved "status before" map (used by rollback) is renamed too.

| Status | Meaning | Who sets it |
|---|---|---|
| `new` | nothing on it yet | default; a save with no annotations; a job that wrote nothing |
| `auto` | a model wrote boxes, nobody has looked | auto-label, find-all, Bootstrap — **jobs may only set this** |
| `labeled` | a person labeled or edited it, not yet approved | every editor save with ≥ 1 shape (so editing an `approved`, `ready` or `fix` image drops it here — approval is a snapshot) |
| `ready` | looks right to the rule check or an agent — waiting for a person | an agent (`set_image_review`, `check_images`) or *Approve → To review* on an auto-label batch |
| `fix` | something is wrong; the note and flags say what | the ✕ / **R** (a person), an agent, the rule check |
| `approved` | a person approved it — training data | Accept / ✓ (a person). An agent only if `agent_can_approve`; `policy` (auto-accept, off). **An approved image with no boxes means "checked, nothing here"** — the editor's *Mark empty* (it clears the boxes and approves) |

Why `auto` and `labeled` are separate: a job decides whether *you* touched an image meanwhile by checking that its status
is unchanged (`jobs.claim_image`), and boxes made with SAM in the editor are stored as model-made — so "machine wrote it"
cannot be derived from the boxes. Keeping the two statuses keeps that guard.

Rules by actor: a **person** may set any status. A **job** only marks its own output `auto`, and only writes an image
whose status is unchanged since it picked it, so a label, approval or rejection made meanwhile always wins. An **agent**
triages (`ready`, `fix`), can't touch an `approved` image, can't approve unless the project allows it, and can't hand
over (`ready`) an image with no boxes. Counts: `annotated_count` = `labeled` + `approved`; `predicted_count` = `auto` +
`ready`; `fix` counts as neither. Bootstrap (relabel mode) trains on `labeled` / `approved` (and agent-`ready` images only
if `bootstrap_uses_reviewed`); `fill_missing` trains on `labeled` / `approved` only. Version generation defaults to
`approved_only`.

The Images grid's chips (`QC_FILTERS` / `qcMatch()`): **To review** = `auto ∪ labeled ∪ ready` (still needs a decision — a
pseudo-filter); **New**, **Auto**, **Labeled**, **Ready**, **Needs fix** and **Approved** are exact matches. `fix` is
deliberately *not* in "To review": a sent-back image stays out of the queue until someone fixes and saves it.

### 6.4 Class matching convention

Three independent code paths — autolabel (`models.py`), zip import, and project merge
(both in `importer.py`) — all resolve model/foreign class names against the target
project **by exact name string**, creating a new `LabelClass` (next `PALETTE` color, next
`order_idx`) only when no existing class matches. This is what lets you e.g. auto-label
with one model, then import a Roboflow export, then merge in another project, and have
them all converge onto the same class list instead of duplicating it three ways —
as long as the names match exactly (case-sensitive, no fuzzy matching).

---

## 7. Known quirks / gotchas (learned the hard way this session)

- **`[hidden]` vs `display:` in the same CSS file.** Several components
  (`.btn`, `.rail`, `.sam-strip`, `.sam-label-pick`, …) declare an explicit `display:`
  value. Per the CSS cascade, an author stylesheet's `display` **always beats** the
  browser's built-in `[hidden]{display:none}` rule at equal specificity — meaning
  `element.hidden = true` silently does nothing on any element that also matches one of
  those classes. Fixed once, globally, with `[hidden]{display:none!important}` near the
  top of `yaap.css` — if you add a new component with its own unconditional `display:`
  rule and also toggle it via `.hidden`, this is already covered; don't remove that rule.
- **Static file caching.** Plain `StaticFiles` sends no `Cache-Control` header, so
  browsers heuristic-cache `yaap.css`/`app.js`/`editor.js` across edits. `app.py` now
  mounts `NoCacheStatic` (`Cache-Control: no-cache`, cheap 304s); if a change still
  doesn't show up, hard-refresh (Ctrl/Cmd+Shift+R).
- **Text prompts are back, but only for "find all".** The editor's click/box prompts are
  still `point`/`box` only. Text phrases and box exemplars go through ultralytics'
  `SAM3SemanticPredictor`, used by the `exemplar` prompt type and the find-all job —
  and need ultralytics' CLIP fork installed (§5); without it the error message says how
  to install it.
- **Declare state before the code that reads it.** `viewAnnotate` once declared
  `let walk` after `new Editor(...)`, whose first draw already read it — a temporal-dead-
  zone `ReferenceError` that left every image blank in every project. The parts are now created (each with its
  state declared at its top) *before* the `Editor`, and `A.editor` is set right after it is built.
- **Training data must be copies.** ultralytics re-saves a JPEG it considers corrupt
  (bytes after the end marker — common on phone photos) *in place* while checking a
  dataset. Hard links would let it rewrite the user's originals; Bootstrap copies.
- **Background jobs vs. a person.** A job that read an image's state and writes it later
  must re-check under the write lock (`jobs.claim_image`) — inference takes long enough
  for the user to save, approve or reject the same image in between.
- **A CUDA error that never clears** ("CUDA device busy", "expected str … NoneType" from
  SAM) means the server process' CUDA context died; restart the container.
- **`ultralytics` needs `timm` for SAM 3.** Without it pinned in `requirements.txt`,
  Ultralytics auto-installs `timm` into the running container at request time — which
  then requires a restart to actually take effect (the running Python process already
  cached the failed import). It's pinned now specifically to avoid this on fresh builds.
- **A container that lost the GPU.** After a host suspend or a Docker/driver reload, `docker exec yaap nvidia-smi`
  says "Failed to initialize NVML" and jobs fail with "CUDA device busy or unavailable" although the host GPU is fine.
  `docker restart yaap` fixes it; reconnect any agent with `/mcp` afterwards.
- **An agent's tool list is cached by the client.** After the server is rebuilt, a client such as Claude Code may still
  hold the old tool schema (a new parameter looks missing). `/mcp` reloads it.
- **Learned rules follow the data they were learned from.** See `rules.py` in §3.6: approved images that are a biased
  subset make a class "required". Check `get_project`'s rules before a fill on a project whose labels came from SAM 3.
- **SVG strokes and text must be set in screen pixels in zoomed views.** `annotationShapesSvg` takes `strokePx` /
  `fontSize` from the review screen so that a `viewBox` zoom doesn't scale them; other callers keep the old
  image-width-based sizes.
- **Root-owned bind mounts.** Before the non-root user was added, any file the container
  created under `./data` ended up owned by `root` on the host, which then blocked the
  host user from touching it directly (and caused a `sqlite3.OperationalError: attempt to
  write a readonly database` if the DB file itself lost write access). `entrypoint.sh`'s
  one-time `chown` on container start is what heals this on old volumes.

---

## 8. Where to extend things

- **New augmentation op** → add one entry to `AUG_DEFS` in `views/generate.js` (name, label, control
  type, range) and handle the same key in `augmenter.build_augment()`. No other file
  needs to change.
- **New task type** (beyond detect/segment/classify) → touches `ProjectCreate.task_type`
  pattern, `exporter.generate()`'s per-task branches, `_write_label_txt()`,
  `inference.predict()`'s per-task branches, and `viewAnnotate`'s tool visibility logic.
  It's the single most invasive change in the codebase — every export/import/inference
  path branches on `task_type` explicitly rather than through a task-type abstraction.
- **New model backend for auto-label** → if it shares ultralytics' `Results` shape (like
  `RTDETR` does), just add a loader function and a family-detection check (follow
  `_load_rtdetr`/`is_rtdetr_arch`) — `predict()`'s task branching needs no changes. If it
  has its own separate API (like `rfdetr`), follow the `_load_rfdetr`/`_predict_rfdetr`
  pattern instead. Either way, surface it in `models.py`'s `/api/models` response and add
  it to the `viewAutolabel`/`viewTrain` dropdowns.
- **New export format** → follow the `fmt == "coco"` branch in `exporter.generate()`: it
  only needs to change how labels get written per image (and whether/what manifest file
  gets written after the loop) — the preprocessing/augmentation pipeline before it is
  format-agnostic and needs no changes.
- **New SAM backend** → add an entry to `SAM_MODELS` in `services/sam.py`; the frontend's
  `#samModel` dropdown picks up whatever `/api/sam/models` returns automatically.
- **New database column** → just add the `Column` to the model in `models.py`; `init_db()`
  adds it to existing databases on the next start. Give it a plain `default=` so existing
  rows get a value. Anything else (rename, data fix, unique/primary-key column) → append
  a function to `MIGRATIONS` in `migrations.py` and test it on an old database
  (`tests/test_migrations.py` shows how).
- **New background job** → if it writes model output to images, snapshot each image's
  status when the job starts and write through `jobs.claim_image()`; call
  `jobs.job_finished()` in its `finally`, so a shutdown deferred while it ran can go
  ahead; and remember that in-process jobs die with the server
  (`fail_interrupted_jobs()` marks them failed at the next start).
- **New agent tool** → a plain function in the fitting file of `backend/mcp/tools/` decorated with `@tool()` (or `@tool(read_only=True)`):
  it gets a DB session first, checks every id against the project (`_project`, `_image`, `_images`, `_class`,
  `_job`), returns `_ok(...)` / raises `ToolError(code, message, hint)`, and never takes a path. `server.py` registers it
  from the function signature; the docstring becomes the tool description the agent reads. Add it to the table in §9.
- **New review flag** → add it to `FLAGS` (and to `KEPT` if validation must not clear it) in `services/quality.py`,
  and to `FLAG_HELP` in `views/activity.js` so the chip has a tooltip.
- **New table that points at a project** → also delete its rows (and any files) in
  `cleanup.delete_project()`.

---

## 9. Agent interface (MCP)

An optional MCP server lets an AI agent drive YAAP. The split: **the agent plans and reviews, YAAP executes and
records, a person approves.** The endpoint at `/mcp` is always loaded but answers only while agents are switched on —
in the app (Auto-label → Agent; `services/agents.py`, a `data/.agents_on` file, `GET`/`PUT /api/system/agents`, no restart)
or with `YAAP_MCP=1` in the environment (then it can't be switched off in the app). Switched off, every call gets 403 with
a message saying where to switch it on; the GUI is unchanged either way. `GET /api/system/agents` also reports when an
agent last called a tool and its client name (`jobs.agent_last_seen`).

**Transport and security.** MCP SDK v2 (`MCPServer`), streamable HTTP, stateless, JSON responses; the session manager
runs in the app's lifespan. Requests must carry a Host / Origin of this machine (DNS-rebinding protection;
`YAAP_MCP_ALLOWED_HOSTS` adds more); an optional bearer token (`YAAP_MCP_TOKEN`). `python -m backend.mcp.stdio` serves
the same tools over stdio for bare-Python installs. Connected clients are remembered (`jobs.agent_seen`) so the idle
shutdown doesn't stop YAAP under a running agent.

**Contract.** Every tool takes `project_id` (there is no "current project") and refuses ids from another project.
Answers use one envelope: `{"ok": true, "data": …, "next_cursor": …, "warnings": […]}` or `{"ok": false, "error":
{"code", "message", "hint"}}`. Lists return ids and summaries, never geometry. No tool takes a filesystem path or
deletes a project, image or class. Writes touching more images than `confirm_scope_above` (100) need `confirm_scope`
equal to the exact count; `max_images_per_agent_job` caps a job. Long operations are jobs: poll `get_job`, `cancel_job`
to stop, `rollback_job` to undo. `request_key` makes a start idempotent (a retry returns the same job).

**What is enforced for agents** (details §3.6, §6.3): provenance is decided by the server (an agent's boxes are
`agent`, a job's are `model`); an agent cannot approve unless the project allows it, cannot touch an `approved` image,
cannot change a box a person made without `confirm_manual` (for that specific change), cannot create or delete
classes, and cannot change project settings. Pictures: `agent_visual_access` limits them (full / crops only / none);
with a hosted agent they leave the machine.

### 9.1 The <!-- count:agent-tools -->33<!-- /count --> tools

**Read** — change nothing

| Tool | Returns |
|---|---|
| `list_projects` | every project: id, name, task, image and class counts |
| `get_project` | classes (description, prompts, size floor, examples, **rules**), guidelines, settings, counts by status |
| `get_dataset_health` | size, statuses, class balance, objects per image, object sizes, label sources, flags, warnings |
| `list_images` | one-line summaries (id, status, annotation count, flags, priority); filter status / flag / split; cursor |
| `get_image` | one image: size, status, flags, note, annotations with geometry and provenance |
| `get_annotations` | geometry and provenance for up to 50 images |
| `get_annotation_history` | revisions of an image's annotations (or one uid), newest first |
| `list_models` | pretrained aliases and the project's own weights (`weight:<id>`), with capabilities |
| `get_job`, `list_jobs` | a job's status, scope, progress and result; the project's jobs |
| `get_review_queue` | images waiting for a verdict, most doubtful first |
| `get_activity` | the event feed |
| `get_coverage` | who labeled each class, what's missing, `stage` / `next_step` / `who` |
| `get_feedback` | per-class corrections people made to machine output, plus their remarks |
| `select_next_batch` | the least-certain unchecked images (after `rank_uncertainty`) |
| `list_versions` | dataset versions and whether each is ready |
| `render_image` | one image with numbered overlays; optional `region` zoom (a picture) |
| `render_contact_sheet` | up to 36 images with annotations in one picture |
| `render_class_crops` | up to 64 numbered crops of one class, filter by status / source / confidence (a picture) |

**Label and check** — these write

| Tool | Does |
|---|---|
| `start_autolabel` | auto-label with a model: `class_map`, `class_conf`, `sample`, `statuses`, `image_ids`, replace options (agent runs never replace a person's boxes unless confirmed) |
| `score_prompts` | test candidate SAM 3 phrases per class on the people's labeled images; writes nothing |
| `start_find_all` | label images that have no annotations with each class's saved prompts; `sample=N` tries them on N images first |
| `start_bootstrap` | train a small model and label the rest; `mode="fill_missing"`, `fill_class_ids`, `min_f1`, `holdout` for the fill (§3.6); `replace_other_tools` lets a relabel round replace SAM / Run-a-model predictions (a warning says how many images keep them); `pick_route` (default true) compares SAM 3 and the model per class in a fill |
| `rank_uncertainty` | score how unsure a model is about each image (writes no boxes) |
| `update_annotations` | add / move / set_class / delete boxes on one image (people's boxes need `confirm_manual`; approved images can't be edited) |
| `learn_class_rules` | learn each class's count / required / inside rules from the people's labels |
| `check_images` | the rule check: remove strays, route to `ready` / `fix` with the reason; by `image_ids`, `job_id` or `statuses` |
| `run_validation` | recompute review flags and priority |
| `set_image_review` | give images a verdict (`ready` / `fix`) with flags and a note; `job_id` mode needs status `ready` plus a note saying how the sample was checked |
| `set_class_guidelines` | a class's description, SAM prompts, size floor, examples, rules (never renames, reorders or deletes) |

**Control**

| Tool | Does |
|---|---|
| `cancel_job` | stop a running job; what it wrote stays |
| `rollback_job` | undo a finished job (removes what it added, restores what it replaced, keeps later edits) |
| `create_version` | build a YOLO or COCO version; approved images only by default |

### 9.2 Resources and prompts

Resources (read-only): `yaap://projects`, `yaap://project/{id}/classes`, `…/guidelines`, `…/health`,
`yaap://project/{id}/jobs/{job_id}`. Prompts (shown by Claude Code as `/mcp__yaap__<name> <project_id>`):
`annotate_dataset`, `review_flagged`, `bootstrap_from_few_labels`, `auto_annotate`, `tune_from_feedback`,
`find_label_errors`, `prepare_training_set`. The server's instructions (rules every agent reads) are in
`backend/mcp/prompts.py`; the same text for non-MCP agents is `integrations/AGENTS.md`; the Claude Code plugin is in
`integrations/claude-code/` (a skill and the commands `/yaap-annotate`, `/yaap-review`, `/yaap-health`,
`/yaap-bootstrap`, `/yaap-tune`, `/yaap-auto`).

---

## 10. REST endpoints added for agents and checks

All under `/api/projects/{pid}/…`; the GUI uses them too.

| Endpoint | Purpose |
|---|---|
| `PATCH /` | project `guidelines` and `settings` (policy) |
| `POST /images/delete` | delete many images `{"ids": […]}` → `{deleted, skipped: [{id, reason}]}` |
| `PATCH /classes/{cid}` | class guidelines (`description`, `prompts`, `min_size_px`, `exemplars`) and `rules` |
| `GET /images/{iid}/annotations/history`, `POST …/restore` | an annotation's revisions; restore one or a whole image state |
| `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `POST /jobs/{id}/rollback` | the unified job list |
| `GET /activity` | the event feed |
| `GET /quality/health`, `POST /quality/validate`, `GET /quality/queue` | dataset health, flags, review queue |
| `GET /quality/coverage` | who labeled each class, stage / next step |
| `POST /quality/check` | the rule check (`image_ids` or `statuses`, `route`, `remove_stray`) |
| `POST /quality/rules/learn` | learn the class rules |
| `GET /feedback`, `POST /feedback` | corrections per class; add a typed remark |
| `POST /bootstrap` with `{"mode": "fill_missing", …}` | the fill (§3.6); acts as a person, not as an agent |

Note: calls made over REST are recorded as the **person** (`actor = human`), so a status the rule check sets that way
shows as reviewed by a person. Prefer the agent tools for agent work.

---

## 11. Notes and limits

- Annotations are stored in pixel coordinates in SQLite and normalized only at export time, so re-exporting at
  different resolutions is lossless.
- SAM masks are simplified to polygons with a configurable tolerance (`simplify` in the API request); only the largest
  connected region per mask is kept, which is the right behavior for instance labels.
- Augmentation transforms polygons through keypoints, so only polygon-safe geometric ops are exposed (no
  elastic/perspective warps).
- In a detection project, polygons are converted to enclosing boxes at export; in a segmentation project, boxes become
  4-point polygons — so mixed labeling still exports cleanly.
- `docker-compose.yml` publishes the port on `127.0.0.1` only; change the mapping if you deliberately want LAN access,
  and put a reverse proxy with auth in front if you do. There are no user accounts.
- Boxes and polygons and image classes only: no keypoints, oriented boxes, video, or per-object attributes. Export
  formats: YOLO and COCO.
- The image list is fetched whole (paging is in the browser); very large projects are comfortable up to a few
  thousand images per page load of the list.
- The rule checks, held-out scores and class rules are structural aids tuned on small datasets (see
  `services/rules.py` and `services/bootstrap.py` for the thresholds); they never replace a person's review.

---

## 11b. Team mode (members annotate on main through the browser)

Off unless `YAAP_TEAM=1` (`./yaap-team.sh`). One process, two apps:

| App | Where | Listens | Serves |
|---|---|---|---|
| main | `backend/app.py` | `127.0.0.1:8811` (unchanged) | everything, plus `routers/team.py` (`/api/team/*`, `/api/projects/{pid}/team/*`) |
| members | `backend/team_app.py` | `0.0.0.0:8812`, HTTPS, started as a thread from main's lifespan (`services/team/hosting.start_server`) | only `/team/*`, `/static/*` and `/` |

**Tables** (`models.py`): `team_settings` (one row: hosting on/off, certificate, addresses, session secret) · `team_members`
(name, colour, key hash + last 4 characters, `expires_at`, active/revoked, `last_seen_at`) · `assignments` (image ↔
member, `state` assigned → submitted → approved, or rejected ↔ submitted, or reclaimed; `round`, `note`, `batch_no`) ·
`team_events` (the team log) · `annotations.annotator` / `annotation_revisions.annotator` (the member's name).

**Services** (`backend/services/team/`): `locks.py` (who an image is locked for; `LOCKED = assigned, rejected`) ·
`members.py` (keys: `YAAP-XXXX-…`, 100 random bits, sha256 stored; add / extend / revoke / verify) · `distribute.py`
(plan → preview / distribute, largest-remainder shares, seeded shuffle, reclaim, progress, `assigned_map` for the image
list) · `review.py` (`after_status`: approve accepts, fix sends back with the note; coalesced activity lines;
`approve_all`) · `hosting.py` (switch, addresses, server thread) · `tls.py` (self-signed ECDSA P-256 certificate,
fingerprint as browsers show it).

**The lock** is enforced in the services, not the UI: `services/annotations.guard()` (every add / change / remove /
save / restore), `services/status.check_lock()` (every status change), `jobs.claim_image()` (jobs skip assigned images),
`checks.check_images()` and `rollback_job()` (skip them). Main's routes answer **423** (not 409 — the editor answers 409
by merging and retrying). The `member` actor (`status.py`) may only set `labeled` and `ready`, including `ready` with no
boxes ("nothing here").

**The members' app** has its own short list of routes (it does not mount main's routers): login / logout, `me`, the
member's projects, images, file / thumb, annotations get / put, `done` / `undone`, SAM models / warmup / prompt. Every
image route goes through `_mine()`: the member's own assignment or **404**. Gate middleware: 503 while hosting is off,
413 over 20 MB, 403 for a non-GET without the `X-YAAP-Team` header. Session: an HttpOnly + Secure + SameSite=Strict
cookie signed with the session secret, 12 h; the key's state is re-checked on every request. Login: 10 failures from one
address → locked 60 s. SAM: click and box prompts only, main's model and device, one running prompt per member.

**Frontend:** `frontend/js/team.js` (main: `viewTeam`, `viewDistribute`) and `frontend/js/member.js`, which the members' app
injects after `api.js` and which is **the one place that says what is different for a member**: it replaces every `API.*`
function (unlisted ones reject) so the same editor runs against `/team/*` (same retry and error shape as main's, via
`API.request`), adds the key page, *Your work* and *My images*, and sets `window.YAAP_MODE`, which `app.js` merges into its
`MODE` object: `boot`, `home`, `topbar`, `activeRail`, `view`, and `editor` — the annotate page's differences (`filterImages`,
`showReject`, `approveText` / `approveLabel` / `doneToast`, `teamNote`, `beforeDone`). Main's behaviour is each field's default.

**Not built:** overlap and agreement scores, offline work on a member's own machine, file-based hand-over.

---

## 12. Testing

Two suites, neither needs a GPU, weights, an SSH host or your real `data/`: backend `tests/test_*.py` (pytest, <!-- count:backend-tests -->324<!-- /count --> test
functions) and frontend `tests/frontend/*.test.html` (headless Chrome, <!-- count:frontend-checks -->393<!-- /count --> checks). **`tools/check.sh` runs everything**
(lint, frontend scripts, doc counts, both suites; also run by CI).
