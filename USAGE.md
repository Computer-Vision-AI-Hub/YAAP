# Using YAAP as PRO

How to do things in YAAP - Part A is the everyday workflow; Part B is a guide to each feature, with a quick test for
each one.

***
After pulling changes: rebuild (`docker compose up --build`) and hard-refresh the browser (Ctrl+Shift+R).
Automated backend tests: `pytest tests -q` (models are mocked; the UI, real SAM 3 and SSH need the manual checks in Part B).

---

# Part A — Everyday use

## A1. Get started

**The left rail** (once a project is open): **Overview** (where the project stands and what to do next) ·
**Images** (add images, filter, page through, open; ⋯ Dataset = download / import / merge) · **Annotate** · **Review** (the queue of images waiting for your
decision) · **Classes** (classes, guidelines, agent settings) · **Auto-label** (tabs: Bootstrap, Run a model, SAM 3,
Active learning, Weights, Agent) · **Dataset** (tabs: Generate, Versions & export) · **Train** (tabs: Train, Test model) ·
**Activity** (jobs and events). Start on **Overview** — its *What's next* card tells you the next step.

1. **New project** — pick the task type. It decides the tools you see and the export format, so the dataset always
   matches the target architecture (`yolo11n.pt` ↔ detect, `yolo11n-seg.pt` ↔ segment, `yolo11n-cls.pt` ↔ classify).
2. **Classes** — define them before labeling; their order becomes the YOLO class index, so keep it stable. A one-line
   *description* per class (what counts, what doesn't) helps people and agents; there is a project-wide
   *guidelines* box too (Classes page).
3. **Add images** (Images page) — drag & drop onto the bar at the top. Originals are stored untouched; thumbnails are generated.
4. **Label a few images by hand** — 8–10 is enough to start; every class should appear on some of them.
5. **Let a model do the rest** (A5), **review** (A4), then **Generate** a version (splits, preprocessing,
   augmentation), **Versions** to download it, **Train** to fit a model — its `best.pt` shows up in your model list
   (★) for the next auto-label round.

Training outside YAAP works too — every version is standard ultralytics:

```bash
yolo detect train data=data/projects/1/versions/v3/data.yaml model=yolo26s.pt epochs=200 imgsz=640 device=0
```

## A2. Annotate

Annotate walks the images that are **not approved yet** — an approved image is finished. To change one, open it from
**Images** (filter *Approved*) or **Review → Approved**: it opens with the note "✓ Approved — any change sends it back to
Review", and saving a change does exactly that. When every image is approved, Annotate says so.

Keys in the editor: `S` SAM assist · `B` box · `P` polygon · `V` select · `H` / Space pan · `F` fit · `1`–`9` / `0`
class · `←` / `→` image · `↵` accept the SAM mask · `Del` remove · `Esc` discard · `E` find all like this ·
`Ctrl+Z` / `Ctrl+Shift+Z` undo / redo. Saving is automatic. Details: Part B §6, §12, §13.
The **⌨ Shortcuts** card (bottom left of the editor, on hover) lists the keys of the project's task. A number key labels the shape
waiting for a class, a SAM result, or — when none waits — the selected shape (the same as clicking the class). `P` exists only in
segmentation projects.

**Numbers are checked when a request is made**: version split ratios (not negative, not all 0), resize (0 keeps the size, up to 4096)
and augmentation multiplier (1–10); training epochs ≥ 1, batch −1 (automatic) or ≥ 1, image size 32–4096; auto-label confidence and
overlap 0–1; project settings within their ranges. Auto-label and Training refuse a model of another task than the project's
(a detect model in a segment project, …). Class prompts are kept without duplicates, and a deleted project's id is never given to
a new project. An agent that passes a wrong, unknown or missing argument gets the usual `{ok:false, error:{code:"INVALID_INPUT", message, hint}}`
with the parameters of the tool — an unknown one is refused, not silently dropped.

**NaN and Infinity** in a request are refused (422); one already stored never breaks a page (it reads as empty / the default).
**Pretrained models** (the names without a ★) are downloaded the first time you use one, once — the dropdowns say "downloads on
first use", the project's Activity notes it, and offline the error says to upload the weights (Auto-label → Weights) or copy
them into `data/models`.

**SAM outlines (segmentation):** the *simplify* slider stops at 0.015 (above ~0.015 outlines lose their shape) and shows the number
of points the outline has; while SAM loads (first use, 10–20 s) a click says "loading SAM…" and is answered when it is ready; a box
that gives no mask is tried once more with 10 % room; messages say *outline* instead of *box*. **Boxes → outlines**
(Auto-label → SAM 3, segmentation projects): every box (and every rectangle a box became on import) becomes the outline SAM draws for it (a box prompt per box); boxes SAM cannot
match stay boxes, the images go to *auto*, the run can be rolled back and the boxes return.

**Shapes are checked on save** (editor, team members, imports, agents): a box or outline is clipped to the image (one entirely
outside is refused), an outline needs ≥ 3 different points, an area and must not cross itself (a vertex edit that would make it
cross is taken back), a detect project keeps boxes (an outline is stored as its bounding box) and a segment project keeps
outlines (a box becomes a rectangle). Splits are `train` / `val` / `test` or empty; a confidence is 0–1. On the Images page ✓ on
a *Needs fix* tile asks before approving it unchanged.

## A3. Image states

| State | Means | Set by |
|---|---|---|
| `new` | nothing on it yet | default; an image whose labels were all removed |
| `auto` | a model or SAM wrote boxes, nobody has looked | auto-label, find-all, Bootstrap |
| `labeled` | you labeled or edited it, not yet approved | saving in the editor |
| `ready` | passed the rule check or an agent — waiting for your decision | an agent or the rule check (or *Approve → To review* on an auto-label batch) |
| `fix` | sent back, the note says why | **Reject** (`R` / ✕), an agent, or the rule check |
| `approved` | you approved it — training data. With no boxes it means "checked, nothing here" | **Accept** (`A` / ✓), or *Mark empty* in the editor (an agent can't approve unless the project allows it) |

Saving an image in the editor sets it back to `labeled` (approval is a snapshot). The **To review** filter is
`auto + labeled + ready` — everything that still needs a decision; `fix` is never in it.

## A4. Review

**Overview** shows the picture at a glance: a bar of images by state, the next step, the class table and recent activity.

**Images** is the browser: chips filter by state with live counts (**To review**, New, Auto, Labeled, Ready, Needs fix,
Approved). Every list is shown **50 images per page**: use « ‹ › », or type a page number; changing a filter or the sort
starts again at page 1. The **Size** slider changes the tile size; **Most doubtful first** sorts by the flags the
checks and agents set; **Check labels** recomputes those flags. Tiles show flags and a ✎ note chip (hover for the note).
Per tile: ✎ editor, ✕ send back, ✓ approve, 🗑 erase labels. Clicking a tile opens the review screen at that image (or
the editor for a `new` / `fix` image).

**Deleting unusable images** (blurry, wrong subject, duplicates): press **☐ Select**, tick tiles (shift-click ticks a run;
**Select this page** / **Select all** take the whole page or filter), then **🗑 Delete N images…**. In the editor,
**🗑 Delete image** deletes the one on screen and moves to the next. Deleting is permanent: the file, its thumbnail, its
annotations and their history go. Dataset versions you already built keep their own copies. It is refused while an
auto-label, find-all or Bootstrap run or a version build is going on in the project; an image a team member has is kept
(take it back first). Team members can't delete images.

**Review** (its own rail item) is the queue: it opens the review screen on the first image waiting for a decision and
walks through `auto`, `labeled` and `ready` images; it is empty-safe (nothing waiting → back to Overview).

**The review screen**: one image filling the window.

| Key / control | Does |
|---|---|
| `A` / `R` | Accept (approve) / Reject (send back for a fix) — then the next image |
| `←` / `→` | previous / next image **without deciding** (go back and change your mind) |
| wheel / drag / `F` / double-click | zoom at the cursor / pan / fit the image |
| `B` | boxes and outlines on / off |
| `L` | name tags on / off (hover a box to see its tag meanwhile) |
| hold `H` | show the bare image while held |
| **Fill** slider | 0 leaves only outlines, so you can see what is under a box |
| **Label size** slider | tag size on screen — the same at any zoom or image size |
| class chips | hide / show one class on every image (the count is on the chip) |
| click a box, `Del` | remove that one box right here (review queue only — it keeps the image's other labels) |
| `E` | open this image in the editor |
| `Esc` | clear the selection, then leave (to the Overview) |

Flags and the agent's note for the image show in a box at its bottom-left. The display settings are remembered.

## A5. Auto-label

Choose by how much you have labeled:

| You have | Use |
|---|---|
| a few images, classes a pretrained model knows | **Run a model** (YOLO / RT-DETR / your weights) with a class map |
| ~10 labeled images, any classes | **⚡ Bootstrap** — trains a small model on them (~1–3 min on a GPU) and pre-labels the rest |
| objects you can name in words | **Find all by concept (SAM 3)** — text phrases per class |
| a project half-labeled by SAM 3 that lacks some classes | an agent's **fill** (A6): a trained model adds only the missing classes |
| lots of unlabeled images | **Active learning** — label the most informative ones first |

Everything a model writes is `auto` until a person looks; a job never overwrites an image you changed meanwhile.
Part B §6–§8, §11 explain each tool.

## A6. Work with an AI agent

YAAP can be driven by an agent over MCP (Claude Code or any MCP client). The split: **the agent plans and checks,
YAAP executes and records every change, a person approves.** It is off until you turn it on.

**Set up** — everything is on the **Auto-label → 🤖 Agent** tab (red: pictures may leave your machine), in three steps:

1. **Allow agents on this computer** — a switch, off by default. It takes effect at once, no restart; off again makes YAAP
   refuse every agent call. (`YAAP_MCP=1` in the environment keeps agents on, for scripts.)
2. **Connect Claude Code — once**, in a terminal on this computer (the tab has a Copy button):
   `claude mcp add --transport http yaap http://127.0.0.1:8811/mcp`. Below it the tab shows when an agent last used YAAP
   ("claude-code used YAAP 2 min ago"), so you can see the connection works.
3. **Give it a task** — start `claude` in a terminal and paste one of the commands the tab lists for this project (each has
   a Copy button; "Do the next step" is the one to start with). Claude Code asks before each YAAP action: answer
   *“Yes, and don't ask again”* for the yaap tools to let it work through a task. It never approves images — you do, in
   Review — never changes your own labels, and every job it starts can be rolled back in Activity.

Optional: `YAAP_MCP_TOKEN` (bearer token — the tab then shows the connect command with the header),
`YAAP_MCP_ALLOWED_HOSTS` (extra Host values). After a restart of YAAP, run `/mcp` in Claude Code to reconnect. The Claude Code plugin in `integrations/claude-code/` bundles the server entry,
a skill and the commands below; `integrations/AGENTS.md` has the same rules for other agents.

**Commands in Claude Code** (`<id>` = the project's number):

| Command | Does |
|---|---|
| `/mcp__yaap__auto_annotate <id>` | runs the next step of the automatic workflow (below) |
| `/mcp__yaap__annotate_dataset <id>` | auto-label a project and triage the result |
| `/mcp__yaap__bootstrap_from_few_labels <id>` | grow a few hand labels into a labeled set, cheaply |
| `/mcp__yaap__review_flagged <id>` | go through the flagged images |
| `/mcp__yaap__tune_from_feedback <id>` | improve prompts / next round from what you corrected |
| `/mcp__yaap__find_label_errors <id>` | flag suspected mistakes in approved images |
| `/mcp__yaap__prepare_training_set <id>` | check readiness and (if you say so) create a version |

Or just ask in words ("label 200 images of project 1 with find-all, then check them"). Every tool is explained in
[FUNCTIONS.md §9](FUNCTIONS.md#9-agent-interface-mcp).

**The automatic workflow — you label a few images, the agent does the rest.** Run `auto_annotate` whenever you want
the next step; it reads `get_coverage`, which derives where the project stands from its current state:

| Stage | Who | What happens |
|---|---|---|
| `label_examples` | you | label ≥5 images (8–10 is better) that show every class |
| `score_prompts` | agent | looks at a few of your examples, tries SAM 3 phrases per class, scores each against your labels |
| `find_all` | agent | SAM 3 labels the images with the phrases that scored well; the agent checks a sample and removes obvious mistakes |
| `label_missing` | you | classes SAM 3 couldn't find need ~10 more labeled images that contain them — the agent says which |
| `fill` | agent | learns each class's rules, trains a small model on **your** labels only, scores it on images it didn't train on, adds the classes that score well, rule-checks and routes every image |
| `check` | agent | rule-checks any images not yet routed |
| `review` | you | `ready` images for a final look; `fix` images carry the reason in a note |

What to know:

- **Rules are learned from your labeled images**: how many boxes of a class an image has, whether a class is on every
  image (*required*), whether it always sits inside another (a USB port inside the board). The rule check removes a
  model's box outside its container, and sends an image to `fix` if a required class is missing or
  there are too many boxes. *Check the learned rules* (`get_project` shows them; the agent can correct one): if your
  labeled images are only a biased subset, a class can come out "required" when it isn't.
- **The check is structural, not visual.** The note on a passing image says "Not visually checked". The agent looks at
  a sample and tells you how many pictures it used.
- **The fill trains on your labels only.** Machine-labeled images lack the very classes being filled in; training on
  them would teach the model that those classes are background.
- **Which source per class:** every class is compared — SAM 3's saved prompts and the model on the same held-out images —
  and keeps the better one; where the model wins, SAM's unreviewed objects of that class are replaced (`pick_route`, on by
  default). With `pick_route=false` only the classes without prompts are added, next to what is there.
- **Held-out score.** With ≥10 labeled images, ~20 % are kept out of training to score on; a class is added only at
  F1 ≥ 0.5. With very few examples of a class in the held-out set the score means little: below 5 held-out objects the class is still
  added but marked *unverified* (in the job result and its message) — check it in Review.
- **Big jobs ask first**: a write above 100 images needs the exact count confirmed; the agent tells you its plan
  first. A job can be cancelled (`cancel_job`) or undone (`rollback_job`; your later edits are kept).
- **What an agent can't do**: create / rename / delete classes, images or projects; change settings; approve (unless
  *Agent may approve images* is on); edit an approved image; change a box you made without your approval for that
  box; pass file paths.
- **The rule check also learns a size** per class (the labeled outlines' min / max as a share of the image, widened 0.4× / 2.5×): a
  machine outline far outside it (a background mask, a speck) sends the image to `fix` — with one class that is all the check can
  see, and the note says so. The *edge-truncated* flag is not raised for a class whose own labeled shapes often (≥ 20 %) touch the
  image border.
- **Rolling back a fill** also puts back the statuses its rule check set (and removes the check's notes) on images the fill added
  nothing to; a box the fill added and its own rule check then removed as a stray is not counted as a later edit, so those images are
  reset too.
- **Policy** is under *Classes → Agents*: how review works, what the agent may see (full images, crops only, nothing),
  whether it may approve, and whether Bootstrap may also learn from agent-checked images.
- **Privacy**: with a hosted agent, pictures it looks at are sent to its model provider — see *What the agent may see*.
- **Activity** (rail) lists every job and event, with Cancel and Roll back, the **coverage card** (who labeled each
  class, what is missing, the next step), and a box to **tell the agent what's wrong** — short remarks it reads
  next time, together with your corrections.

## A7. Team mode — others annotate on your computer

One computer is **main**. Other people on the same network open main's address in a browser, sign in with a key and
annotate the images you hand them. Nothing is installed on their side and nothing is copied: their work is saved
straight into main's project, with their name on it. Your own YAAP (port 8811) stays reachable from your computer only.

**Main**

1. Start with team mode: `./yaap-team.sh` (or `./yaap-team.sh cpu`). It opens port **8812** to your local network.
   If a firewall is running: `sudo ufw allow 8812/tcp`.
2. Rail → **Team → Members**. Check *This computer's address*, then **Start hosting** (the card turns red while
   the port accepts sign-ins). Add each person with a name and how many days their key is valid (1–90, default 7).
   The key is shown **once** — copy it and send it together with the address, e.g. `https://192.168.1.20:8812`.
3. Prepare the project as usual (classes, guidelines, images; auto-label first if you like).
4. **Team → Distribute**: tick which images (by state), who gets them and how big a share each (2 = twice as many
   as 1), and whether you keep a share. **Preview** shows the count per person; **Distribute** hands them out.
5. While an image is with a member, it is read-only for you, and jobs and agents skip it. **Take back** (Distribute
   page) returns a member's unfinished images to you.
6. What members finish arrives in **Review** as *Ready*. The top of the Review screen has a button per member;
   choose one to see only their images, or **Approve all from …**. **Accept** approves; **Reject** asks what to fix
   and sends the image back to that member with your note.
7. **Overview** shows a table per member: working, to review, approved, sent back, last seen.
8. When you are finished: **Stop hosting**. To cut one person off, **Revoke** their key — it stops working at once
   and their unfinished images come back to you. **+7 days** extends a key.

**Member**

1. Join the same Wi-Fi and open the address you were sent. The browser warns about the certificate (it is main's
   own); compare the fingerprint with the one on main's Team page, then continue.
2. Paste your key. **Your work** lists the projects with images for you.
3. **My images** has four filters: *To do*, *Needs fix* (sent back, with main's note), *Sent*, *Accepted*.
4. Open an image, annotate (SAM click and box prompts run on main's GPU), press **Done**. For an image with nothing
   on it: *Mark empty*. **Sent — take back** undoes Done until main has decided.
5. Accepted images are read-only. Closing the browser loses nothing — sign in again with the same key.

**Good to know**

- Main must stay on and on the network; if it sleeps, members can't work.
- Guest and company Wi-Fi often block computer-to-computer traffic — use a phone hotspot.
- Ten wrong keys from one computer block it for a minute. Sign-ins, failed attempts, added and revoked keys are in
  the **Team log**; handing out, taking back, finishing, approving and sending back are in the project's **Activity**.
- A key gives access only to that person's images in the editor — not to other images, projects, models or settings.

## A8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| A job fails with "CUDA device busy or unavailable"; `docker exec yaap nvidia-smi` says "Failed to initialize NVML" | The container lost the GPU (often after suspend or a Docker/driver reload). `docker restart yaap`, then reconnect the agent with `/mcp` |
| Claude Code says the `yaap` server failed (ECONNREFUSED) | YAAP isn't running or was just restarted: `docker compose up -d`, then `/mcp` |
| An agent tool lacks a newer parameter, or a tool is "missing" | The session holds an old tool list: run `/mcp` to reload it. After pulling updates, rebuild first |
| A slash command like `/mcp__yaap__auto_annotate` says "no command with that name" | The MCP server isn't connected in this session — `/mcp` |
| The agent says a project doesn't exist | Another data folder is mounted: the container must mount your usual `./data` |
| Everything slow with thousands of images | Lists are paged 50 at a time; the image list itself is still loaded in full — keep the browser tab on one project |
| `docker compose up --build` reinstalls torch every time | It shouldn't: torch has its own Docker layer before `requirements.txt`. The first build after a Dockerfile change downloads it once |
| A member can't open main's address | Hosting is off (Team → Members), the firewall blocks port 8812, the address is wrong, or the Wi-Fi isolates devices (try a phone hotspot) |
| A member is told to sign in again | Their key expired or was revoked — extend it (**+7 days**) or add them again |
| "This image is assigned to …" when you edit or run a job | A member has it — wait for Done, or **Take back** on Team → Distribute |
| "No images to annotate" | The chosen section is empty — go back to Images and pick another filter |
| A class shows "needs your labels" though a model labeled it | The class has no boxes from a prompt or a trained model — label ~10 images that contain it, then run the fill |
| Labels look shifted after importing a dataset | Check the export: some Roboflow exports have labels that don't match their images (found in two Jetson Nano exports) — view a few images with labels before training |

Back up `data/` before big updates.

---

# Part B — Feature guides

Each section says how the feature works for you and how to check it by hand.

## 1. SSH training (Train → 🔌 SSH)

Train on a remote GPU machine over SSH; log, Stop and results stay in YAAP.

**Setup** — key-based auth only (no passwords). The same steps are in the SSH tab under *First-time setup*.

*1. On the remote (GPU) computer* — install and start the SSH server, create the Python environment YAAP runs, and
note its IP address:

```bash
sudo apt update
sudo apt install -y openssh-server rsync python3-venv
sudo systemctl enable --now ssh
# (only if the firewall is on:  sudo ufw allow ssh)

python3 -m venv ~/yaap-env
~/yaap-env/bin/pip install -U pip
~/yaap-env/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
~/yaap-env/bin/pip install ultralytics
~/yaap-env/bin/python -c "import torch; print(torch.cuda.is_available())"   # must print True (needs the NVIDIA driver: nvidia-smi)
hostname -I                                                                 # the IP to use as Host
```

On a Jetson, install PyTorch from NVIDIA's JetPack wheels instead of the `pip install torch` line.

*2. On your computer* (the one running YAAP) — create an SSH key if you don't have one, **without a passphrase**
(YAAP runs ssh in the background and can't type it), and copy it to the remote once:

```bash
ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519   # creates it only if missing
ssh-copy-id -i ~/.ssh/id_ed25519.pub janko@192.168.42.115                     # asks the remote password one last time
ssh -o BatchMode=yes janko@192.168.42.115 true && echo OK                       # must print OK without any prompt
```

(If your existing key has a passphrase, make a separate one for YAAP: `ssh-keygen -t ed25519 -N "" -f ~/.ssh/yaap_ed25519`,
copy that one, and put `~/.ssh/yaap_ed25519` in *Identity file*.)

*3. In YAAP* — Train → SSH: *Host* = the IP, *User* = the remote user, *Identity file* empty (uses `~/.ssh/id_ed25519`),
*Remote python* `~/yaap-env/bin/python` → **Test connection**. The container reads your `~/.ssh` read-only
(`docker-compose.yml` mounts it) and keeps the remote's host key in `data/ssh_known_hosts` — no "are you sure" question.

**If Test connection fails**
- *Permission denied (publickey)* — the key wasn't copied (step 2), it has a passphrase, or the container can't read it:
  the container runs as user id 1000, so your `id -u` must be 1000 or set `UID`/`GID` in `docker-compose.yml` and rebuild.
- *Connection refused / timed out* — the SSH server isn't running on the remote (`sudo systemctl status ssh`), wrong IP,
  or a firewall.
- *CUDA not available* — the remote torch is a CPU build or the NVIDIA driver is missing.

The remote needs `rsync` for copying (YAAP falls back to `scp` without it).

**Try it**
1. Train → SSH tab. Fill host, user, port, (identity file), remote python, remote work dir.
2. **Test connection** → shows torch / ultralytics versions and the GPU. "CUDA not available" means the remote torch has no CUDA.
3. Pick a version, model, epochs/imgsz/batch/patience/device, optionally open *Optional hyperparameters*, then **Start training on SSH host**.
4. The job appears under Jobs with a 🔌 host badge. **log** streams the remote output live. **stop** kills the remote process too.
5. On success the run folder is downloaded to `data/runs/job_<id>/` and `best.pt` is registered as a model (use it in Auto-label).
6. Delete the job → you are asked whether to also remove the remote folder.

Quick smoke test: `yolo11n.pt`, 1 epoch, imgsz 320, batch 4.
Remote files live in `<work dir>/job_<id>/` (`train.log`, `pid`, `exitcode`, `runs/`).

---

## 2. Import / upload confirmation

Upload images or import a dataset zip → a green **✓ Uploaded / Imported N image(s)** toast stays ~8 s. The Import button shows "Importing…" while working.

## 3. Annotate tool: empty state

Open the annotator from an Images filter that has no images → "No images to annotate." with a **Return to Overview** button.

---

## 4. Version health statistics (Versions → ♥ Health)

1. Generate a version, wait until it is `ready`, click **♥ Health**.
2. Check: score /100, warnings (empty split, class with few labels, class missing in val/test, imbalance, leakage — identical files, and Roboflow-named copies/augmentations of one photo in several splits), images per split, labels per class (train/val/test), objects-per-image histogram, object size/shape, duplicates.
3. Results are cached in the version; works for old versions too (computed from the exported files).

Good test: a version with a class that has only a few labels, or the same image in train and val → expect warnings.

---

## 5. Review mode (Review → To review)

One image at a time, filling the window: **Accept** (`A`) or **Reject** (`R`), `←` / `→` to step without deciding,
overlays that can be switched off, remove a single wrong box. Everything about it is in **A4** above.

---

## 6. "Find all like this" and "Find all by concept" (SAM 3)

Needs SAM 3 weights (`sam3.pt`) and a recent ultralytics.
When you pick the SAM tool, SAM 3 is warmed up in the background (~20 s once; the hint bar says "warming up SAM…"). Both SAM copies stay loaded — one on the GPU, the other parked in RAM — so switching between clicks/box and `E` takes ~1–3 s and the GPU holds only ~2 GB.

**Click and box prompts:** only the first click on an image waits for SAM to read it (~2 s on a phone photo); further
clicks and boxes on the same image answer in ~0.2 s. A box around the part gives a much better outline than one
click in its middle (UP_board: mean outline IoU .79 vs .47) — drag a box, then refine with clicks. After a mask
appears, a class key (`1`–`9`, `0`) labels and accepts it.

**In the editor (one image):** SAM tool (`S`) → drag a box around one example → the **E** button (find all like this, shortcut `E`). Adjust *min score* (default 40 %; on UP_board 25 % gave ~21 wrong boxes per image, 70 % precision .64).
YAAP then walks through the matches one by one: the current box is highlighted in yellow and a panel asks for its class.
- Pick a class (click or `1`–`9`) → it moves to the next box. Matches you've labeled turn into that class's colour.
- **🗑 Erase box** (`Del` / `X`) removes a wrong match. `←` / `→` (or Skip) move between boxes without labeling.
- Each object you label next glides to the middle of the screen (a small one is zoomed in), so you always see which one it is.
- **✓ Done** (`Enter`) adds the labeled boxes and leaves out the unlabeled ones. `Esc` / ✕ stops the same way — what you labeled is kept, also when you move to another image, pick another tool or leave the editor mid-walk (`Ctrl+Z` takes them back).

**Whole dataset:** Auto-label → *Find all by concept — SAM 3*.
1. Tick the classes to find (each has an editable phrase, default = the class name, e.g. "USB port"), set min score and scope. One run handles all ticked classes; if two phrases hit the same object, the higher score wins.
2. Run. Matches are saved as model predictions and shown in the preview grid → check them in Review (low confidence first).
3. To add more classes later, run again with scope **All images** (the default skips images that already have annotations). Duplicates of the same class are skipped.

**Generic mode (no classes yet):** in the same card switch to *Generic — outline everything, label later* (a project
without classes opens in this mode, since *By class* needs classes). SAM outlines every object using generic nouns — the
project's class names when it has classes, otherwise `component, part, object`. Edit them to name the kind of thing in your
images: SAM 3 does not treat vehicles as an "object" (on VisDrone `component, part, object` found 0 of 681 vehicles,
`car, van, truck, bus` 78 %). Nothing is labeled automatically: the objects are saved as class-less proposals.
1. When the run finishes click **Label the found objects →** (or open the editor on any image showing the **⌖ Label found objects** button).
   No classes yet? The button says **Add classes →**: add them on the Classes page, which then offers **Label them →**.
2. The editor walks through each outlined object (highlighted, class panel bottom-right): pick a class (`1`–`9`, `0` = 10th), erase wrong ones (`Del`), **Done** (`Enter`). It then jumps to the next image that still has proposals.
3. `Esc` pauses: proposals stay until you finish an image (unlabeled ones are dropped at that point).

Note: a box example only works inside its own image; across images SAM 3 uses text phrases.
SAM 3 sees each image at its native 1008 px (it used to be ultralytics' default 640, which missed small objects); on a
GPU out-of-memory error it retries once at 644 px.

---

## 7. Active learning (Auto-label → Active learning)

1. Pick a model in the Auto-label model dropdown (a trained one is best) → **Rank unlabeled images**. This ranks every
   image nobody has checked yet: unlabeled ones and those holding only unreviewed predictions (after a Bootstrap round or
   a find-all that is most of them).
2. When done, the page shows how many images are ranked and by which model.
3. Open the annotator: tick **Most uncertain first**. Those images are walked from most to least uncertain. Re-rank after retraining.

Uncertainty: 1 − the mean confidence of the image's detections (those ≥ 0.25); an image with no detections scores 0.5;
classification uses entropy. (The old rule — the single most ambiguous detection decides — gave almost every busy image
≈ 1.0; on VisDrone it didn't correlate with how wrong the model was, the mean does: Spearman −0.64 vs per-image F1.)

---

## 8. Bootstrap (Auto-label → Bootstrap)

Label a few images by hand; YAAP trains a small model on them and pre-labels the rest. Repeat in rounds.

**What it trains on:** images a human has checked — *annotated* (saved in the editor), *approved* (accepted in Review)
and *empty* (marked "no objects", used as background). Unreviewed model output and rejected images are never used.
**What it labels:** images with no annotations, plus (option, on by default) images that only hold unreviewed predictions
(*auto*, from an earlier round, SAM or *Run a model*) — those get the new model's predictions instead; if the
new model finds nothing there, the old prediction stays. Also (option, on by default) **rejected** images
(*Needs fix*) whose boxes all came from a model: the new model's predictions replace the rejected ones and
the image goes back to Review — so the round after a review gives every rejected image a fresh try. Hand labels and
review decisions are never overwritten, even if you keep labeling or reviewing while a round runs (each image is
re-checked at the moment it is written); a rejected image with boxes a person drew stays for you to fix.
Your original image files are never modified — the training set is a temporary copy, deleted after training.

1. Label at least 5 images (10+ recommended) in the editor — every class you care about should appear a few times.
2. Auto-label → **⚡ Bootstrap**. Step 1/2 trains `yolo11n` (or `-seg` / `-cls`, matching the project) — ~1 min on a GPU
   for 10 images; the progress bar shows the epoch. Step 2/2 labels the images; the log lists each one.
3. **Review round N → (count)** opens Quick Review with only this round's images still waiting: Accept (`A`) what's right,
   Reject (`R`) what's wrong. Fix rejected ones in the editor later (Images → Needs fix). If a round replaced an
   image's predictions while you were looking at it, Accept refuses and shows the new ones.
4. Back on Auto-label the card shows "+N labeled since the last round" and "N rejected" → **⚡ Run round N+1**: it trains
   on everything you accepted and re-labels what you rejected.

Options: base model, epochs (auto: about 1000 optimizer steps — 300 epochs for up to ~20 images, 200 for 40–80, 77 for 200, never below 50; the old rule gave 80 images only 56 epochs and round 2 came out worse), image size (640; use 1280 for small
objects — batch is lowered automatically for larger sizes), min confidence (0.4), duplicate overlap (0.7, see section 11),
re-label unreviewed, re-label rejected, and **also replace predictions made by SAM or Run a model** (off: a round only
replaces its own earlier guesses — on VisDrone, round 1 replacing SAM's boxes lowered truck F1 from .64 to .43).
**Tick it once you have corrected some of Find all's images**: the model then learns from your corrections and relabels the rest.
Left off, a round after *Find all* has almost nothing to label and the uncorrected SAM output stays (benchmark 2026-11, find all →
fix 30 images → Bootstrap: UP_board F1 .29 kept vs .96 replaced, HIT-UAV .40 vs .59; on Dart and the UI_2025 shapes, where SAM
names the objects well, replacing changed little). The card says how many images keep SAM's predictions and points to this option.

**Compare with SAM 3 per class** (Options) is the better way after *Find all* once 10+ images are labeled: the model trains on
your images only, keeps 2 or more of them aside, and both SAM 3 (with each class's saved prompts) and the model are scored per
class on those. Each class keeps the better source: SAM's objects stay where SAM scores the same or higher; where the model
scores higher, SAM's unreviewed objects of that class are replaced by the model's; a class without prompts is added when the
model scores ≥ 0.5. Your labels are never touched and the round rolls back. The finished round says which class went where
("model: USB, CPU · SAM 3 kept: board"). Benchmark 2026-11-24 (10 labels → find all → this round vs. the plain fill):
RaspberryPI F1 .74 → .98, Dart .75 → .78, cap_colour .84 → .86, UP_board .86 → .87, UI_2025 and HIT-UAV equal. With only 2
held-out images per comparison, a class with few objects is decided on little evidence; ties keep SAM 3.
Each round is also a normal training job (Train page, labeled "bootstrap round N") and registers its weights as
"Bootstrap rN · yolo11n · K imgs" — usable in *Run a model*, Test model, or as an active-learning ranker.
**Stop** (on the card, or stop/✕ on the Train page) ends the whole round; images labeled so far keep their predictions.
Classification rounds use *Min confidence* too: an image whose top class scores lower stays unlabeled. They train at
224 px (the *Image size* default for classification; 640 for boxes/outlines) and need far more labels than detection:
on VisDrone vehicle crops (car/van/truck/bus), 8 labeled images per class gave ~35 % accuracy, 24 per class ~55 %, 40 per
class ~65 % — the card warns below 20 per class. Such a small model is also over-confident (wrong answers at ~90 %), so
*Min confidence* filters little and the uncertainty ranking can't yet tell right from wrong; label more first.
In the editor a classification image has one class tag: click a class or press its key (`1`–`9`, `0`); `Ctrl+Z` undoes.

Which tool for which data: on the UP_board photos (10 large electronics parts) Bootstrap from 17–19 photos reached box
F1 .86–.99 (300 epochs; 88 epochs gave .80–.94), from 10 photos only .58 — label 15–20 photos from different angles.
SAM 3 *Find all by class* found almost none of those parts by name (F1 ≤ .10) but works well for everyday objects
(vehicles on VisDrone: F1 .76); its *Generic* outlines still found 80 % of the parts, which speeds up labeling the seed.

Why YOLO and not a few-shot "proposer": on RaspberryPI01 with 10 labeled photos a 1-minute YOLO11n fine-tune reached
box F1 0.74 (0.75 with 20), vs 0.55 for a DINOv2 + SAM 3 proposer and 0.33 for SAM 3 text prompts alone.

Quick test: a detect project with ~10 annotated and ~30+ unlabeled images → Bootstrap → watch the epochs → Review round 1.

---

## 9. Jobs and you, at the same time

- **Auto-label / Find all never overwrite your work in progress.** If you save, approve or reject an image while a
  job is processing it, the job leaves that image alone (its log says "changed by hand meanwhile, left alone").
- **Find all on images you labeled or approved:** where it adds boxes the image goes back to *auto* (the new boxes are
  unchecked; your own stay). The Find-all card asks before it starts on *All images*, and the job log and result list how many
  images went back (`back_to_review`).
- **Splits keep photo copies together.** Generating a version deals Roboflow-named copies of one photo (`…_jpg.rf.<hash>_augN`)
  into the same split; the health report warns when a version has copies in several.
- **One labeling run at a time per project.** Auto-label, Find all and Bootstrap take the same images from each other and
  share the GPU, so starting one while another is running is refused (409, "…is still running — wait for it, or cancel it
  first"). Ranking (Active learning) and training on the Train page are not blocked.
- **"Replace existing annotations" only replaces.** If the model finds nothing on an image (or only classes the
  project doesn't have), the image keeps its annotations and status — an approved image is never emptied.
- **Closing the tab no longer kills a running job.** The idle shutdown waits until auto-label, Find all, ranking,
  training or Bootstrap finishes, then stops the container ~60 s later. Opening YAAP again cancels it.
  Jobs cut off by a server restart now show as failed ("Interrupted…") instead of "running" forever.

Quick test: start Find all on many images, close the tab, check `docker ps` — the container stays up until the job
ends, then stops about a minute later.

---

## 10. Housekeeping

- **Deleting a project deletes everything it owns.** Besides its images, labels and versions: its training jobs
  (a running one is stopped first), their `data/runs/job_<id>/` folders and logs, the weights trained or uploaded for
  it, its auto-label jobs and Bootstrap rounds. Folders on an SSH host are not touched.
- **"labeled" means checked by a person.** The header and the project cards count *annotated*, *approved* and
  *empty* images as labeled, and show model output nobody has reviewed yet separately as **predicted**
  (e.g. `177 imgs · 10 labeled · 167 predicted`). Rejected images count as neither.
- **Database upgrades are automatic.** On start YAAP adds new tables and columns to an existing `data/yaap.db` and runs
  any pending one-off fixes, so updates never need a fresh database. Back up `data/` before big updates anyway.

Quick test: delete a project that has a training job — its `data/runs/job_<id>/` folder and its ★ weights are gone.

---

## 11. One box per object (duplicate overlap)

Every model-based labeling — *Run a model*, *Bootstrap*, *Find all by concept* (both modes) and *Find all like this* in
the editor — now keeps **one box per object**:

- two boxes of the **same class** overlapping by IoU ≥ 0.5 are the same object (the higher score is kept);
- two boxes of **any class** overlapping by IoU ≥ **Duplicate overlap** (default 0.7) are the same object — e.g. a
  model unsure between *Triangle* and *Rectangle* outputs both on one shape;
- a box that is **already on the image** always wins: a model never adds a second box on an object someone (or an
  earlier run) already boxed. If every detection on an image is such a duplicate, the image is left as it was.

Set *Duplicate overlap* in the Bootstrap options, the *Run a model* card and the *Find all* card; lower it to merge more
aggressively, 1 keeps everything. Job logs say how many duplicates were skipped ("…, 2 duplicate(s) skipped").
In the editor, SAM leaves out objects that already have a box or outline — for a click / box (`S`: "this object already has
a box") and for *Find all like this* (`E`: "· 3 already labeled"). An object counts as labeled when SAM's shape overlaps one
closely, or lies inside one and fills a good part of it (a tight mask in your looser box). A small object inside a big box —
a chip on the board you boxed — is still suggested.

**Run a model on rejected images:** the *Scope* list has *Rejected images (needs fix)*. It ticks *Replace
existing annotations* for you, so the new boxes replace the rejected ones; the images go back to Review.

Quick test: on the Shapes data a Bootstrap round skipped 15 duplicate boxes in 11 images and left none; after rejecting
3 images in Review, the next round trained on the accepted ones and gave the 3 rejected images new boxes.

---

## 12. Segmentation projects

Every auto-label feature works the same way in a segmentation project — the labels are outlines (polygons) instead
of boxes: Bootstrap trains `yolo11n-seg`, *Run a model* uses `-seg` models, *Find all by concept* / *Generic* /
*Find all like this* (SAM 3) save outlines, Review and the rejected-image loop are unchanged.

- **Editable outlines:** model outlines are simplified like SAM's (≈ 10 points instead of hundreds).
- **One outline per object** compares outlines **by area**, not by box: two shapes whose boxes overlap (a triangle
  lying on a hexagon) are both kept; two outlines of the same shape are merged.
- **Few examples warning:** the Bootstrap card warns when a class has fewer than 5 labeled objects
  ("Few examples of: Circle (4)").

Tested on a segmentation copy of Shapes (outlines made by SAM 3, 10 hand-labeled images):

| | Result |
|---|---|
| Bootstrap round 1 (yolo11n-seg, 10 images, 29 objects) | 72/79 images; 98 % of outlines land on a real shape and fit it well, but only 41 % have the right class — Circle had 4 examples, Triangle 6 |
| Reject 3 / accept 2 → round 2 | the 3 rejected images got new outlines and went back to Review |
| Find all by class (SAM 3, no training) | 79/79 images · 99 % precision, 100 % recall |
| Generic (no classes) | 263 outlines for 266 objects |
| Every path | 0 duplicate outlines left (37 + 25 skipped in the two rounds) |

So for segmentation: start with *Find all by concept* when the class names describe the objects, and give Bootstrap
at least ~5 labeled objects of every class (the warning says which ones are short).

---

## 13. Undo / redo in the editor, Exit in Review

- **Undo** — the **↶** button under the tools, or `Ctrl+Z` (`Cmd+Z` on a Mac). **Redo** — **↷**, `Ctrl+Shift+Z` or
  `Ctrl+Y`. Every change can be taken back: a drawn box or polygon, a move or resize (one drag = one step), a vertex
  added, moved or removed, a delete, a class change, SAM results accepted, the "find all" walkthrough, *Mark empty*.
  While you are still drawing a polygon, `Ctrl+Z` removes its last point. Undone changes are saved like any edit.
- Each image keeps its own history (up to 100 steps) while the editor is open — go to the next image and back, and
  you can still undo there. The history is cleared when you leave the editor.
- **Review → ⏏ Exit** (or `Esc`) returns to the project Overview.

---

## 14. A new class on an already-annotated dataset

Import or upload an annotated dataset, add the new class on the Classes page, then Auto-label → *Find all by concept*:
tick **only the new class** (*All / none* clears the rest), edit its phrase if needed, set *Scope* to **All images**, run.
SAM 3 adds the new class (boxes or outlines, matching the project) and never changes or deletes what is already there;
a new box that would sit on an already-labeled object is skipped. Images that got new labels move to *To review*
(the new labels are unchecked predictions); the others keep their status.

Tested on the segmentation copy of Shapes: 89 approved images without hexagons → "Hexagon" added → 75 of 75
hexagons found, 1 wrong outline, earlier annotations unchanged on all 89 images, 41 images back in To review.

*Run a model* is not the tool for this: it predicts every class the model knows (already-boxed objects are skipped,
but near-misses are not), and Bootstrap only labels images without human labels.

