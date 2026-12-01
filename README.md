# YAAP — Yet Another Annotation Platform

**by ComputerVisionAIHub**

A fully **local, open-source** computer-vision annotation platform: upload
datasets, segment objects interactively with **SAM 3** (point or box
prompts), refine labels by hand, auto-label at scale with YOLOv8 / YOLO11 /
YOLO26, RT-DETR, augment, version, and export as
either **YOLO** (ultralytics-ready) or **COCO** JSON — then train models on
your own GPU. Nothing ever leaves your machine.


## Why local?

YAAP is built for small teams/ individual annotators (medical imaging, industrial inspection, research…)
that cannot send data to third-party services:

- **No accounts, no telemetry, no cloud.** Storage is a SQLite DB + plain
  folders under `data/` - Delete the folder, and the data is gone.
- **The web UI binds to `127.0.0.1` by default** — local host - not reachable from the network.
- The only optional outbound traffic is ultralytics downloading model weights
  (e.g. `sam3.pt`, `yolo26n.pt`) the first time you use them.
- **AI agents are optional and off by default** — switch them on in the app (Auto-label → Agent), no restart. With a *hosted* agent
  such as Claude Code, the pictures it asks to look at are sent to its model provider. Each project's
  *What the agent may see* setting (Classes → Agents) limits that to object crops only, or to nothing.

## SAM-assisted annotation

The `✦` tool in the editor is the heart of YAAP, backed by **SAM 3** only
(point and box prompts):

| Prompt | How |
|---|---|
| **Point** | Click on the object (shift-click adds a *negative* point to carve away background). Every extra click refines the mask. |
| **Box** | Drag a rough rectangle around the object. |

The predicted mask appears as a dashed preview. Refine it with more
clicks, then either pick a class that pops up right
next to the mask, or hit **Accept (↵)** to use
whichever class is active in the sidebar — YAAP converts it to the format your
project actually trains on:

- **Detection project** → the mask's enclosing box, stored as a bounding box.
- **Segmentation project** → a simplified polygon (editable vertex-by-vertex).

So one interaction model produces correctly-formatted labels for both
architectures. 

## Features

| Area | What you get |
|---|---|
| Tasks | Object detection (boxes), instance segmentation (polygons), classification |
| Editor | Canvas with SAM assist, box + polygon tools, vertex editing, class hotkeys `1-9`, `0`, autosave, crosshair guides |
| SAM | SAM 3 point / box prompts, mask→polygon simplification, task-aware conversion, per-mask class picker. **Find all like this** (`E`): every similar object in the image, labeled one by one in a walkthrough. **Find all by concept**: text phrases per class over the whole dataset, or a generic "outline everything, label later" mode |
| Bootstrap | Label ~10 images, click once: YAAP trains a small YOLO model on them (~1 min on a GPU) and pre-labels the rest; review, then run the next round |
| Active learning | Rank unlabeled images by model uncertainty and annotate the most informative first |
| Auto-label | Batch inference with any ultralytics model — YOLOv8 / YOLO11 / YOLO26, `-seg`, `-cls`, RT-DETR, your uploaded or YAAP-trained `.pt`. Predictions land as editable annotations flagged *for review* |
| Augmentation | albumentations pipeline: flips, rotate, shear, brightness/contrast, hue/sat, blur, noise, CLAHE, cutout, grayscale — with live preview, applied to the train split only |
| Versions | Frozen dataset snapshots: split ratios, preprocessing (resize / stretch / letterbox / grayscale), augmentation multiplier, choice of export format, zip download, and a **health report** (labels per class and split, imbalance, object sizes, duplicates and train/val leakage) |
| Export | **YOLO** — detect txt, YOLO-seg polygon txt, or classification folders, with `data.yaml`, directly consumable by `yolo train` / the ultralytics Python API. **COCO** — `_annotations.coco.json` per split (Roboflow-style layout) / HuggingFace `transformers` / detectron2 / pycocotools. Detect and segment projects can pick either; classify is YOLO-folder only |
| Training | Launch ultralytics training jobs from the UI (subprocess, live log, stop button) for YOLO or RT-DETR — locally or **on another GPU machine over SSH** (key auth, same live log and stop). Best weights feed back into auto-labeling. A separate Google Colab tab gives a copyable notebook template for training elsewhere |
| Project pages | **Overview** (what's next, images by state, classes, recent activity), **Images** browser, a **Review** queue, tabs for Auto-label (the red *Agent* tab marks that pictures may leave the machine), Dataset (Generate + Versions) and Train (+ Test model) |
| Review | One image filling the window with zoom and pan, switchable overlays (boxes, name tags, a class at a time, or the bare image), remove a wrong box in place, accept / reject with `A` / `R`; grids show 50 images per page |
| Agents | An optional [MCP](https://modelcontextprotocol.io) server lets an AI agent (Claude Code, …) run annotation work: it plans and checks, YAAP executes and records every change, **a person approves**. Includes SAM 3 prompt scoring, a trained-model fill for the classes SAM 3 can't find, learned class rules, an automatic rule check, history and rollback of every job |
| Team mode | Optional (`./yaap-team.sh`): people on your network annotate on your computer from their browser — expiring keys, images handed out per person, their work lands in your Review, reject with a note sends it back. No accounts, no cloud; your own YAAP stays on localhost |
| GPU | PyTorch with CUDA — device is auto-detected and shown in the top bar; SAM, auto-label and training all use it |

## Quick start — Docker (recommended)

```bash
git clone https://github.com/ComputerVisionAIHub/YAAP && cd YAAP

# GPU is the default (needs NVIDIA driver + nvidia-container-toolkit)
docker compose up --build

# CPU fallback (no GPU on this machine)
docker compose --profile cpu up --build yaap-cpu
```
Then open **http://127.0.0.1:8811** — or start it with `./launch.sh`, which also opens the browser and stops YAAP when you
close the last tab (see *Everyday commands* below). All state persists in `./data` on the host.

On first start the container pre-downloads the weights listed in the
`PRELOAD_MODELS` env (default: `sam3.pt yolo11n.pt yolo26n.pt yolo11n-seg.pt yolo11n-cls.pt`) into
`./data/models` — after that it runs fully offline. Set `PRELOAD_MODELS: ""`
in `docker-compose.yml` to forbid all downloads and supply `.pt` files yourself.

GPU prerequisites on the host:
1. NVIDIA driver
2. [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
   (`sudo apt install nvidia-container-toolkit && sudo systemctl restart docker`)
3. Verify: `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi`

### Everyday commands (run in the repo folder)

| What | Command |
|---|---|
| Start and open the browser; **stops itself ~60 s after you close the last YAAP tab** (waits for running jobs and agents) | `./launch.sh` — or the **YAAP** icon in the app menu (`~/.local/share/applications/yaap.desktop` runs this script) |
| Start and keep running in the background (no auto-stop) | `docker compose up -d` |
| Start with team mode (members on your network) | `./yaap-team.sh` (no auto-stop) |
| Let AI agents connect (MCP at `http://127.0.0.1:8811/mcp`) | switch them on in the app: **Auto-label → Agent** (or start with `YAAP_MCP=1 ./launch.sh` to keep them on) |
| Stop (keep the container) / stop and remove it | `docker compose stop` / `docker compose down` — your data stays in `./data` |
| Rebuild after a code change | back up first: `cp -a data ~/yaap-backups/data-$(date +%Y%m%d)`, then `docker compose build && ./launch.sh` |
| Status, logs | `docker compose ps` · `docker compose logs -f yaap` |
| CPU-only machine | `docker compose --profile cpu up -d yaap-cpu` |

Database upgrades run on start and can't be undone, which is why the backup comes before a rebuild. The container has
`restart: unless-stopped`: after a reboot Docker starts it again without the auto-stop watcher — start it with `./launch.sh`
(or the icon) to get the auto-stop back.

### No repo checkout? Use the pre-built image + portable launcher

If you just want to run YAAP on a device without cloning the source, grab
the single file
[`docs/yaap-portable-launch.sh`](docs/yaap-portable-launch.sh) and run
it once. Two ways to get it — pick whichever you'd rather depend on:

```bash
# Docker Hub only, no GitHub involved — the script ships inside the image
docker run --rm computervisionaihub/yaap:cpu cat /opt/yaap-portable-launch.sh > yaap-portable-launch.sh

# or via GitHub Pages
curl -O https://computer-vision-ai-hub.github.io/YAAP/yaap-portable-launch.sh
```

```bash
bash yaap-portable-launch.sh
```

On first run it auto-detects GPU vs CPU (`nvidia-smi` present or not), pulls `computervisionaihub/yaap:gpu` or `:cpu`,
writes a `docker-compose.yml` + data folders under `~/YAAP`, installs a YAAP icon (app launcher + Desktop; right-click →
**Stop YAAP**), starts the container and opens the browser. From then on, just click the icon. YAAP stops itself about
2 minutes after the last YAAP tab closes (`YAAP_IDLE_SHUTDOWN=0` keeps it running); `YAAP_MCP=1` keeps agents switched on (otherwise switch them on in the app),
`YAAP_TEAM=1` turns on team mode — all options are listed at the top of the script. Re-running it is idempotent and keeps
hand edits to the compose file until a new launcher version changes its template (the old file is kept as `.bak`).

To choose GPU or CPU yourself: `bash yaap-docker-install.sh gpu` (or `cpu`) — it checks Docker and the NVIDIA toolkit,
pulls the image and runs the same launcher.

## Quick start — bare Python

```bash
cd YAAP
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 1. torch first — pick the wheel matching your CUDA (https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # GPU
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU-only

# 2. everything else (includes ultralytics, which provides SAM 3, and timm,
#    which SAM 3's backbone needs)
pip install -r requirements.txt            # add -r requirements-dev.txt to run the tests

# 3. optional: RF-DETR support
pip install rfdetr

python run.py          # → http://127.0.0.1:8811
```

> **SAM 3 note.** SAM 3 support ships with recent `ultralytics` releases —
> keep it updated (`pip install -U ultralytics`). `sam3.pt` downloads once on
> first use and is cached under `data/models/` (or `seg_models/`, a dedicated
> bind-mounted directory checked first — handy if you'd rather keep SAM
> weights separate from everything else under `data/`). If it fails to load,
> check your `ultralytics` version first.

## Quick tour

New project → classes → upload → label a few images (or let SAM 3 help) → **auto-label** (Bootstrap, a model, or
SAM 3 by name) → **review** → generate a version → train. Step by step, with shortcuts: [USAGE.md](USAGE.md).

## Documentation

| Read | When you want to |
|---|---|
| **README.md** (this file) | know what YAAP is and get it running |
| [**USAGE.md**](USAGE.md) | do things: the annotation workflow, reviewing, auto-labeling, working with an AI agent, troubleshooting, and a guide to each feature |
| [**FUNCTIONS.md**](FUNCTIONS.md) | look things up: architecture, every backend router and service, the database, the frontend, image statuses, the <!-- count:agent-tools -->33<!-- /count --> agent (MCP) tools, REST endpoints, limits and gotchas |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | contribute |

## Repository layout

```
YAAP/
├─ run.py                     # python run.py → uvicorn on 127.0.0.1:8811
├─ requirements.txt  requirements-dev.txt  ruff.toml  Dockerfile  docker-compose.yml
├─ backend/                   # FastAPI + SQLAlchemy + SQLite
│  ├─ app.py  config.py  db.py  schemas.py
│  ├─ routers/                # thin HTTP layer, one file per resource
│  ├─ services/               # the logic: SAM, inference, bootstrap, jobs, annotations, quality, checks …
│  ├─ mcp/                    # the agent interface (tools, server, prompts)
│  └─ team_app.py             # team mode: the members' app on port 8812 (services/team/)
├─ frontend/                  # zero-build vanilla JS: index.html, css/yaap.css, js/{api,editor,app}.js
├─ integrations/              # Claude Code plugin + AGENTS.md for other agents
├─ tests/                     # backend pytest; tests/frontend/*.test.html in headless Chrome
├─ tools/                     # check.sh (lint + all tests), check_js.py, doc_counts.py; CI: .github/workflows/check.yml
├─ launch.sh  yaap-team.sh    # start the app / start it with team mode
├─ docs/                      # launcher scripts and the project web page
└─ data/                      # created at runtime — ALL of your data lives here
   ├─ yaap.db                 # SQLite
   ├─ projects/<id>/{images,thumbs,versions}
   ├─ models/                 # uploaded + cached weights
   └─ runs/                   # training runs + logs
```

The full tree, with what every file does, is in [FUNCTIONS.md](FUNCTIONS.md#2-directory-layout).

## License

MIT © ComputerVisionAIHub.

YAAP's own code is MIT. 
Its ML backbone (`ultralytics`, powering YOLO,
RT-DETR, and SAM) is **AGPL-3.0**, 
and Meta's SAM weights carry their own
separate license — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
before using this commercially. 
See [CONTRIBUTING.md](CONTRIBUTING.md) if you'd like to submit a fix or feature.
