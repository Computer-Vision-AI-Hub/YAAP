/* YAAP application — hash-routed views over the API. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const S = { project: null, images: [], curImage: -1, editor: null, saveTimer: null,
            activeClassId: null, jobPoll: null, verPoll: null,
            // one-shot hints consumed by the next viewAnnotate() call, set by whoever
            // navigates there (e.g. the Review grid) to control which image opens first,
            // which QC section's images to confine Prev/Next + the counter to, and
            // whether to flag already-annotated images
            pendingImageId: null, annotateScope: null, warnIfAnnotated: false,
            // one-shot: confine the next Quick Review to these image ids (a Bootstrap round)
            reviewOnly: null,
            // set by viewAnnotate() while it's the active view; lets the Home button
            // (and reaching the last image) run the same save+push-to-review confirm
            // as the editor's own Exit button, instead of just jumping away silently
            onLeaveAnnotate: null,
            // route() bumps navSeq; a view that awaited data checks it so it doesn't paint over a newer view
            navSeq: 0,
            // set by viewAnnotate(): save before route() swaps the view / flush on tab close
            beforeLeave: null, flushSave: null };

/* ── plumbing ─────────────────────────────────────────────────────── */
function toast(msg, kind = "", ms = 4200) {
  const el = document.createElement("div");
  el.className = `toast ${kind}`; el.textContent = msg;
  $("#toastHost").append(el);
  setTimeout(() => el.remove(), ms);
}
const err = e => toast(e.message || String(e), "err");

function nav(view) { location.hash = S.project ? `#/p/${S.project.id}/${view}` : "#/"; }

// rail buttons that cover several views (the view's tab bar switches between them)
const RAIL_OF = { quickreview: "review", versions: "generate", testmodel: "train" };
// tab bars that connect views of one rail item: Dataset = Generate + Versions, Train = Train + Test model
const DATASET_TABS = [["generate", "⚙ Generate"], ["versions", "⬇ Versions & export"]];
const TRAIN_TABS = [["train", "▶ Train"], ["testmodel", "🧪 Test model"]];
function groupTabs(items, active) {
  return `<div class="row group-tabs">${items.map(([v, label]) =>
    `<a class="btn small ${v === active ? "primary" : "ghost"}" href="#/p/${S.project.id}/${v}">${label}</a>`).join("")}</div>`;
}

window.addEventListener("hashchange", route);
window.addEventListener("DOMContentLoaded", () => {
  $("#brand").onclick = () => { location.hash = "#/"; };
  // while the annotator is open it owns leaving (it saves first) — for every rail button
  $$(".rail-btn[data-view]").forEach(b => b.onclick = () => {
    if (S.onLeaveAnnotate && b.dataset.view !== "annotate") {
      const go = b.dataset.view;
      S.onLeaveAnnotate(go);
      return;
    }
    nav(b.dataset.view);
  });
  $("#homeBtn").onclick = () => { location.hash = "#/"; };
  $("#viewerClose").onclick = closeViewer;
  // click on the dark area around the content closes it, like most lightboxes
  $("#viewer").onclick = e => { if (e.target.id === "viewer" || e.target.id === "viewerBody") closeViewer(); };
  // Esc closes natively; "close" fires asynchronously, so skip the wipe if
  // another viewer has opened in the meantime
  $("#viewer").addEventListener("close", () => { if (!$("#viewer").open) $("#viewerBody").innerHTML = ""; });
  loadDevice();
  route();
  const here = () => fetch(`/api/system/here?tab=${TAB_ID}`, { method: "POST" }).catch(() => {});
  here();
  setInterval(here, 20000);          // heartbeat: the server shuts down only when no tab is left
});
// one id per tab, so closing one of two tabs doesn't shut YAAP down
const TAB_ID = Math.random().toString(36).slice(2, 12);
// tells launch.sh's host-side watcher we're actually leaving (tab closed,
// navigated away, or reloading) — not just backgrounded — so it can free the
// container's resources after a grace period if we don't come back
window.addEventListener("pagehide", () => {
  S.flushSave?.();                   // an edit made in the last 0.7 s must not be lost (see viewAnnotate)
  navigator.sendBeacon && navigator.sendBeacon(`/api/system/leaving?tab=${TAB_ID}`);
});

async function loadDevice() {
  try {
    const d = await API.device();
    const chip = $("#deviceChip");
    if (!d.torch) { chip.textContent = "no torch"; chip.className = "chip mono warn"; chip.title = d.message; }
    else if (d.cuda) { chip.textContent = d.devices[0].split("—")[1]?.trim() || "CUDA"; chip.className = "chip mono ok"; chip.title = d.devices.join("\n"); }
    else { chip.textContent = `CPU · torch ${d.torch}`; chip.className = "chip mono"; }
  } catch (_) { $("#deviceChip").textContent = "offline"; }
}

async function route() {
  const seq = ++S.navSeq;
  const leaving = S.beforeLeave; S.beforeLeave = null;
  if (leaving) await leaving();       // the annotator saves pending edits before it goes away
  if (seq !== S.navSeq) return;
  clearInterval(S.jobPoll); clearInterval(S.verPoll);
  S.onLeaveAnnotate = null;   // stale hook would otherwise fire against a view that's no longer live
  if ($("#viewer")?.open) closeViewer();
  // a pending autosave still runs — destroy() only drops the editor's listeners
  S.editor?.destroy(); S.editor = null;
  window.onkeydown = null;   // Annotate's ←/→ image navigation
  const m = location.hash.match(/^#\/p\/(\d+)\/(\w+)/);
  if (!m) { S.project = null; $("#rail").hidden = true; $("#topbarMid").innerHTML = ""; return viewHome(); }
  const [, pid, view] = m;
  try {
    S.project = await API.project(+pid);
  } catch (e) { err(e); location.hash = "#/"; return; }
  if (seq !== S.navSeq) return;
  $("#rail").hidden = false;
  $$(".rail-btn").forEach(b => b.classList.toggle("active", b.dataset.view === (RAIL_OF[view] || view)));
  $("#topbarMid").innerHTML = `
    <span class="proj-crumb">${esc(S.project.name)}</span>
    <span class="task-badge ${S.project.task_type}">${S.project.task_type}</span>
    <span class="chip mono" title="labeled = done or checked by a person; predicted = model output nobody has reviewed yet">${S.project.image_count} imgs · ${S.project.annotated_count} labeled${S.project.predicted_count ? ` · ${S.project.predicted_count} predicted` : ""}</span>`;
  ({ overview: viewOverview, upload: viewImages, images: viewImages, annotate: viewAnnotate, review: viewReviewQueue,
     quickreview: viewQuickReview, classes: viewClasses, autolabel: viewAutolabel,
     generate: viewGenerate, versions: viewVersions, train: viewTrain,
     testmodel: viewTestModel, activity: viewActivity }[view] || viewOverview)();
}

/* ── home: projects ───────────────────────────────────────────────── */
async function viewHome() {
  const seq = S.navSeq;
  const stage = $("#stage");
  let projects = [];
  try { projects = await API.projects(); } catch (e) { err(e); }
  if (seq !== S.navSeq) return;     // the user went to another view meanwhile
  stage.innerHTML = `<div class="stage-pad">
    <h1 class="page">Projects</h1>
    <p class="sub">Everything lives on this machine — images, labels, models and training runs
      are stored under <span class="mono">data/</span>. Nothing leaves your network.</p>
    <div class="proj-grid">
      ${projects.map(p => `
        <div class="proj-card" data-id="${p.id}">
          <button class="del" title="Delete project">✕</button>
          <h2>${esc(p.name)}</h2>
          <div class="desc">${esc(p.description)}</div>
          <div class="proj-stats">
            <span><b>${p.image_count}</b> images</span>
            <span><b>${p.annotated_count}</b> labeled</span>
            ${p.predicted_count ? `<span title="model output nobody has reviewed yet"><b>${p.predicted_count}</b> predicted</span>` : ""}
            <span><b>${p.class_count}</b> classes</span>
            <span><b>${p.version_count}</b> versions</span>
          </div>
          <div style="margin-top:12px"><span class="task-badge ${p.task_type}">${p.task_type}</span></div>
        </div>`).join("")}
      <div class="proj-card new-card" id="newProj">＋ New project</div>
    </div></div>`;

  $$(".proj-card[data-id]").forEach(c => {
    c.onclick = e => { if (!e.target.matches(".del")) location.hash = `#/p/${c.dataset.id}/overview`; };
    $(".del", c).onclick = async () => {
      const name = $("h2", c).textContent;
      if (!confirm(`Delete project "${name}"? Its images, labels, dataset versions, training runs and model ` +
                   "weights are deleted from disk. This can't be undone.")) return;
      try { await API.deleteProject(+c.dataset.id); viewHome(); } catch (e) { err(e); }
    };
  });
  $("#newProj").onclick = showNewProject;
}

function showNewProject() {
  openModal(`
    <h1 class="page" style="font-size:19px">New project</h1>
    <label class="fld">Name</label><input class="input" id="npName" placeholder="e.g. Ultrasound nerves">
    <label class="fld">Description</label><input class="input" id="npDesc" placeholder="optional">
    <label class="fld">Task type — this decides annotation tools and export format</label>
    <select class="input" id="npTask">
      <option value="detect">Object detection · bounding boxes → YOLO txt</option>
      <option value="segment">Instance segmentation · polygons → YOLO-seg txt</option>
      <option value="classify">Classification · one label per image → folders</option>
    </select>
    <div class="row" style="margin-top:20px;justify-content:flex-end">
      <button class="btn ghost" onclick="closeModal()">Cancel</button>
      <button class="btn primary" id="npGo">Create project</button>
    </div>`);
  $("#npGo").onclick = async () => {
    try {
      const p = await API.createProject({ name: $("#npName").value || "Untitled",
        description: $("#npDesc").value, task_type: $("#npTask").value });
      closeModal(); location.hash = `#/p/${p.id}/classes`;
      toast("Project created — add your classes, then upload images.", "ok");
    } catch (e) { err(e); }
  };
}

function openModal(html) { $("#modalBody").innerHTML = html; $("#modal").showModal(); }
function closeModal() { $("#modal").close(); }

/* full-screen viewer: one <dialog> reused for images, annotated cards and logs */
function openViewer(title, html, { hint = "", bodyClass = "" } = {}) {
  $("#viewerTitle").textContent = title;
  $("#viewerHint").textContent = hint;
  const body = $("#viewerBody");
  body.className = `viewer-body ${bodyClass}`;
  body.innerHTML = html;
  $("#viewer").showModal();
}
function closeViewer() {
  if ($("#viewer").open) $("#viewer").close();
  $("#viewerBody").innerHTML = "";
}
function openImageViewer(title, src) {
  openViewer(title, `<img class="viewer-img" src="${src}" alt="${esc(title)}">`,
    { hint: "click the image to toggle actual size" });
  const img = $("#viewerBody .viewer-img");
  img.onclick = () => { img.classList.toggle("actual"); $("#viewerBody").classList.toggle("scroll"); };
}
// click any .al-frame inside `host` → that image with its overlay, full screen,
// carrying over the grid's hide-boxes / hide-labels state
function enableFrameViewer(host) {
  host.addEventListener("click", e => {
    const frame = e.target.closest(".al-frame");
    if (!frame || !host.contains(frame)) return;
    const name = frame.closest(".al-card")?.querySelector(".al-meta span")?.textContent || "";
    const toggles = ["hide-boxes", "hide-labels"].filter(c => host.classList.contains(c)).join(" ");
    openViewer(name, `<div class="viewer-frame">${frame.innerHTML}</div>`, { bodyClass: toggles });
  });
}

/* ── overview: where the project stands and what to do next ──────── */
const STATUS_LABEL = { new: "New", auto: "Auto", labeled: "Labeled", ready: "Ready", fix: "Needs fix", approved: "Approved" };
const STATUS_HELP = {
  new: "nothing on it yet", auto: "a model labeled it, nobody has looked", labeled: "a person labeled it",
  ready: "passed the checks, waiting for you", fix: "sent back — the note says what", approved: "approved: training data",
};
async function viewOverview() {
  const seq = S.navSeq;
  const p = S.project;
  let health, cover, events = [];
  try {
    [health, cover] = await Promise.all([API.health(p.id), API.coverage(p.id)]);
    events = (await API.activity(p.id)).slice(0, 6);
  } catch (e) { if (!health) return err(e); }
  if (seq !== S.navSeq) return;
  const by = health.by_status || {};
  const total = health.images || 0;
  const n = k => by[k] || 0;
  const waiting = n("auto") + n("labeled") + n("ready");
  const who = { agent: "agent", person: "you", nobody: "" }[cover?.who] || "";
  const next = cover && cover.stage !== "done" ? cover.next_step : "Every image is approved — generate a dataset version.";
  const act = [];                                               // the buttons that fit the next step
  if (!total) act.push(["Upload images", "images", true]);
  else {
    if (cover?.who === "person" && ["label_examples", "label_missing"].includes(cover.stage)) act.push(["Label images", "annotate", true]);
    if (waiting) act.push([`Review ${waiting} image${waiting === 1 ? "" : "s"}`, "review", cover?.who === "person" && cover.stage === "review"]);
    if (cover?.who === "agent") act.push(["Let an agent do this", "autolabel", true]);
    if (n("new")) act.push(["Auto-label", "autolabel", false]);
    if (n("approved")) act.push(["Generate a dataset", "generate", false]);
  }
  $("#stage").innerHTML = `<div class="stage-pad" style="max-width:none">
    <h1 class="page">${esc(p.name)}</h1>
    <p class="sub">${esc(p.description || "")}${p.description ? " · " : ""}${p.task_type} · ${p.classes.length} class${p.classes.length === 1 ? "" : "es"}</p>

    <div class="card ov-next">
      <div class="ov-next-head">What's next${who ? ` <span class="chip mono ov-who ${cover.who}">${who}</span>` : ""}</div>
      <div class="ov-next-body">${esc(next)}</div>
      <div class="row" style="gap:8px;margin-top:12px">${act.map(([label, view, primary]) =>
        `<a class="btn ${primary ? "primary" : ""}" href="#/p/${p.id}/${view}">${esc(label)}</a>`).join("")}</div>
    </div>

    <h3 class="sect">Images <span class="mono faint" style="font-size:12px">${total}</span></h3>
    ${total ? `<div class="ov-bar" title="images by state">${Object.keys(STATUS_LABEL).filter(k => n(k)).map(k =>
        `<a class="ov-seg st-${k}" style="flex:${n(k)}" href="#/p/${p.id}/images" data-st="${k}"
           title="${STATUS_LABEL[k]}: ${n(k)} — ${STATUS_HELP[k]}">${n(k) / total > 0.06 ? n(k) : ""}</a>`).join("")}</div>
      <div class="ov-legend">${Object.keys(STATUS_LABEL).map(k =>
        `<span title="${STATUS_HELP[k]}"><i class="ov-dot st-${k}"></i>${STATUS_LABEL[k]} <b class="mono">${n(k)}</b></span>`).join("")}</div>`
      : `<div class="empty">No images yet.</div>`}

    <div class="ov-cols">
      <div>
        <h3 class="sect">Classes</h3>
        <table class="fb-table ov-table"><tr><th>Class</th><th>Objects</th><th>Images</th><th>Labeled by</th></tr>
          ${(cover?.classes || []).map(c => {
            const hc = (health.classes || []).find(x => x.id === c.class_id) || {};
            return `<tr><td><span class="swatch" style="background:${(p.classes.find(x => x.id === c.class_id) || {}).color || "#999"}"></span>${esc(c.class)}</td>
              <td>${hc.objects ?? 0}</td><td>${hc.images ?? 0}</td>
              <td>${c.state === "needs_your_labels" ? "<b>you only</b>" : esc(c.labeled_by)}${c.state === "partial" ? ` <span class="faint">· missing on ${c.images_missing_it}</span>` : ""}</td></tr>`;
          }).join("") || `<tr><td colspan="4" class="faint">No classes yet — <a href="#/p/${p.id}/classes">add some</a>.</td></tr>`}
        </table>
        ${(health.warnings || []).length ? `<ul class="ov-warn">${health.warnings.slice(0, 4).map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}
      </div>
      <div>
        <h3 class="sect">Recent activity <a class="faint" style="font-size:12px;margin-left:8px" href="#/p/${p.id}/activity">all →</a></h3>
        <div class="ov-feed">${events.map(e => `<div class="ev-row"><span class="ev-actor ${esc(e.actor)}">${esc(e.actor)}</span>${esc(e.message)}</div>`).join("")
          || `<div class="empty" style="padding:16px">Nothing yet.</div>`}</div>
      </div>
    </div>
  </div>`;
}

/* ── adding images and moving datasets in/out (used by the Images page) ─────────── */
async function uploadFiles(files, dz) {
  if (!files.length) return;
  const p = S.project, idle = dz.innerHTML;
  const say = t => { const n = dz.querySelector(".dz-text"); if (n) n.textContent = t; };
  say(`Uploading 0 / ${files.length}…`);
  let n = 0;
  try {
    const res = await API.upload(p.id, files, () => say(`Uploading ${++n} / ${files.length}…`));
    toast(`✓ Uploaded ${res.created.length} image(s)` +
          (res.skipped.length ? `, skipped ${res.skipped.length}` : ""), "ok", 8000);
  } catch (e) { err(e); dz.innerHTML = idle; }
  route();
}

// The drop zone: big when the project has no images yet, a slim bar above the grid otherwise.
function dropZoneHtml(empty) {
  return `<div class="${empty ? "dropzone" : "dropbar"}" id="dz"><span class="dz-text">${empty
      ? "Drop images here or click to browse" : "⬆ Drop images here or click to add"}</span>
      <span class="mono dz-types">jpg · png · bmp · webp · tiff</span>
      <button class="btn small ghost" id="dsMenu" title="Download, import or merge a whole dataset">⋯ Dataset</button></div>
    <input type="file" id="fileIn" multiple accept="image/*" hidden>`;
}
function wireDropZone() {
  const dz = $("#dz"), fi = $("#fileIn");
  dz.onclick = e => { if (!e.target.closest("button")) fi.click(); };
  dz.ondragover = e => { e.preventDefault(); dz.classList.add("drag"); };
  dz.ondragleave = () => dz.classList.remove("drag");
  dz.ondrop = e => { e.preventDefault(); dz.classList.remove("drag"); uploadFiles([...e.dataTransfer.files], dz); };
  fi.onchange = () => uploadFiles([...fi.files], dz);
  $("#dsMenu").onclick = () => datasetDialog();
}

async function datasetDialog() {
  const p = S.project;
  openModal(`<h2 style="margin:0 0 12px">Dataset in / out</h2>
    <div class="row" style="align-items:flex-start;gap:22px;flex-wrap:wrap">
      <div>
        <div style="font-weight:600;margin-bottom:6px">Download</div>
        <p class="sub" style="margin-bottom:8px;max-width:260px">Every current image + annotation,
          as-is — no split, no version, no augmentation.</p>
        <label class="fld" style="margin:0 0 8px"><input type="checkbox" id="rawApproved"> Approved images only</label>
        <button class="btn" id="rawGo">⬇ Download dataset (zip)</button>
      </div>
      <div>
        <div style="font-weight:600;margin-bottom:6px">Import</div>
        <p class="sub" style="margin-bottom:8px;max-width:260px">Load a dataset zip — YOLO
          detect/segment layout, a classify folder-per-class layout, or plain images.</p>
        <input type="file" id="impFile" accept=".zip" class="input" style="margin-bottom:8px">
        <button class="btn" id="impGo">Import zip</button>
      </div>
      <div>
        <div style="font-weight:600;margin-bottom:6px">Merge</div>
        <p class="sub" style="margin-bottom:8px;max-width:260px">Copy another project's images,
          classes and annotations into this one.</p>
        <select class="input" id="mrgProject" style="margin-bottom:8px"></select>
        <button class="btn" id="mrgGo">Merge in</button>
      </div>
    </div>
    <div class="row" style="margin-top:16px"><span style="flex:1"></span><button class="btn ghost" id="dsClose">Close</button></div>`);
  $("#dsClose").onclick = closeModal;

  $("#rawGo").onclick = () => {
    const a = document.createElement("a");
    a.href = API.exportRawUrl(p.id, $("#rawApproved").checked);
    a.click();
  };

  $("#impGo").onclick = async () => {
    const f = $("#impFile").files[0];
    if (!f) return toast("Choose a .zip file first.", "err");
    const btn = $("#impGo"), label = btn.textContent;
    btn.disabled = true; btn.textContent = "Importing…";
    try {
      const res = await API.importDataset(p.id, f);
      toast(`✓ Imported ${res.images_created} image(s)` +
            (res.images_skipped ? `, skipped ${res.images_skipped}` : "") +
            (res.label_lines_skipped ? ` · ${res.label_lines_skipped} malformed label line(s) skipped, e.g. ${res.label_line_errors[0]}` : ""),
            res.label_lines_skipped ? "err" : "ok", 10000);
      closeModal(); route(); return;
    } catch (e) { err(e); }
    btn.disabled = false; btn.textContent = label;
  };

  try {
    const others = (await API.projects()).filter(x => x.id !== p.id && x.task_type === p.task_type);
    $("#mrgProject").innerHTML = others.length
      ? others.map(x => `<option value="${x.id}">${esc(x.name)} (${x.image_count} imgs)</option>`).join("")
      : `<option value="">No other ${p.task_type} projects</option>`;
    $("#mrgGo").disabled = !others.length;
  } catch (e) { err(e); }
  $("#mrgGo").onclick = async () => {
    const sid = +$("#mrgProject").value;
    if (!sid) return;
    if (!confirm("Copy all images, classes and annotations from that project into this one?")) return;
    const btn = $("#mrgGo"); btn.disabled = true;
    try {
      const res = await API.mergeProject(p.id, { source_project_id: sid });
      toast(`Merged ${res.images_merged} image(s)` +
            (res.images_skipped ? `, skipped ${res.images_skipped}` : ""), "ok");
      closeModal(); route(); return;
    } catch (e) { err(e); }
    btn.disabled = false;
  };
}

/* ── paging: every long list of images is shown 50 at a time ──────── */
const PAGE_SIZE = 50;
const pageCount = total => Math.max(1, Math.ceil(total / PAGE_SIZE));
const pageSlice = (list, page) => list.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
function pagerHtml(total, page) {
  if (!total) return "";
  const pages = pageCount(total), from = page * PAGE_SIZE + 1, to = Math.min(total, (page + 1) * PAGE_SIZE);
  if (pages === 1) return `<div class="pager"><span class="faint">${total} image${total === 1 ? "" : "s"}</span></div>`;
  const b = (go, label, off, title) => `<button class="btn small" data-pg="${go}" ${off ? "disabled" : ""} title="${title}">${label}</button>`;
  return `<div class="pager">
    ${b("first", "«", page === 0, "First page")}${b("prev", "‹ Previous", page === 0, "Previous 50")}
    <span class="pager-pos">${from}–${to} of ${total} · page
      <input class="input" type="number" min="1" max="${pages}" value="${page + 1}" data-pgjump title="Go to page"> of ${pages}</span>
    ${b("next", "Next ›", page >= pages - 1, "Next 50")}${b("last", "»", page >= pages - 1, "Last page")}
  </div>`;
}
// Fills `host` with the pager and wires it: setPage(n) is called with the new 0-based page.
function mountPager(host, total, page, setPage) {
  if (!host) return;
  host.innerHTML = pagerHtml(total, page);
  const last = pageCount(total) - 1;
  $$("[data-pg]", host).forEach(btn => btn.onclick = () =>
    setPage({ first: 0, prev: page - 1, next: page + 1, last }[btn.dataset.pg]));
  const jump = $("[data-pgjump]", host);
  if (jump) jump.onchange = () => setPage(Math.min(last, Math.max(0, (parseInt(jump.value, 10) || 1) - 1)));
}

/* ── review / quality control ────────────────────────────────────── */
// Six statuses (services/status.py): new · auto (a model labeled it) · labeled (a person did) · ready (passed the
// checks) · fix (sent back with a reason) · approved. "To review" = auto + labeled + ready; "fix" is never in it.
// Fixing + saving a "fix" image flips it to "labeled" (annotations.py), so it reappears under "To review".
const QC_FILTERS = [
  ["reviewable", "To review"], ["new", "New"], ["auto", "Auto"], ["labeled", "Labeled"],
  ["ready", "Ready"], ["fix", "Needs fix"], ["approved", "Approved"],
];
const REVIEWABLE = ["auto", "labeled", "ready"];       // images that still need a person's decision
const qcMatch = (im, filter) => filter === "proposals" ? im.proposal_count > 0 : filter === "reviewable"
  ? REVIEWABLE.includes(im.status)
  : im.status === filter;

async function viewImages() {
  const seq = S.navSeq;
  const p = S.project;
  let images;
  try { images = await API.images(p.id); } catch (e) { return err(e); }
  if (seq !== S.navSeq) return;     // the user went to another view meanwhile
  if (!QC_FILTERS.some(([k]) => k === S.qcFilter)) S.qcFilter = "reviewable";
  if (!S.qcTile) { try { S.qcTile = +localStorage.getItem("yaap.qcTile") || 180; } catch (_) { S.qcTile = 180; } }

  function render() {
    if (!images.length) {
      $("#stage").innerHTML = `<div class="stage-pad">
        <h1 class="page">Images</h1>
        <p class="sub">No images yet. They are copied into this project's local folder and thumbnailed for the
          browser — originals are never modified. You can also import a dataset zip from the Dataset menu.</p>
        ${dropZoneHtml(true)}</div>`;
      wireDropZone();
      return;
    }
    const counts = {};
    for (const [k] of QC_FILTERS) counts[k] = images.filter(im => qcMatch(im, k)).length;
    const list = images.filter(im => qcMatch(im, S.qcFilter));
    if (S.qcByPriority) list.sort((a, b) => (b.review_priority || 0) - (a.review_priority || 0) || a.id - b.id);
    const flagged = images.filter(im => (im.review_flags || []).length).length;
    S.qcPage = Math.min(S.qcPage || 0, pageCount(list.length) - 1);

    $("#stage").innerHTML = `<div class="stage-pad" style="max-width:none">
      <h1 class="page">Images</h1>
      <p class="sub">Add images, then filter by state, open one to fix a label, approve it, send it back with ✕, or
        erase its annotations (🗑). To go through what is waiting for a decision, use <a href="#/p/${p.id}/review">Review</a>.</p>
      ${dropZoneHtml(false)}
      <div class="row" style="margin-bottom:16px" id="qcFilters">
        ${QC_FILTERS.map(([k, label]) => `
          <button class="btn small ${k === S.qcFilter ? "primary" : "ghost"}" data-f="${k}">${label} <span class="mono">${counts[k] ?? 0}</span></button>`).join("")}
        <span style="flex:1"></span>
        <label class="qr-slider" title="How big the pictures in the grid are">Size
          <input type="range" id="qcTile" min="120" max="320" step="20" value="${S.qcTile}"></label>
        <label class="chk" title="Images with the most doubtful labels first — flags come from Check labels and from agents"><input type="checkbox" id="qcPrio" ${S.qcByPriority ? "checked" : ""}> Most doubtful first</label>
        <button class="btn small ghost" id="qcValidate" title="Look for geometry problems, duplicates, low confidence and outliers; flags the images concerned">Check labels${flagged ? ` <span class="mono">${flagged} flagged</span>` : ""}</button>
      </div>
      <div id="qcPagerTop"></div>
      <div class="img-grid" id="qcGrid" style="--tile:${S.qcTile}px"></div>
      <div id="qcPagerBot"></div>
    </div>`;
    wireDropZone();
    const gotoPage = n => { S.qcPage = n; render(); $("#stage").scrollTop = 0; };
    mountPager($("#qcPagerTop"), list.length, S.qcPage, gotoPage);
    mountPager($("#qcPagerBot"), list.length, S.qcPage, gotoPage);

    $("#qcTile").oninput = e => {
      S.qcTile = +e.target.value;
      $("#qcGrid").style.setProperty("--tile", S.qcTile + "px");
      try { localStorage.setItem("yaap.qcTile", S.qcTile); } catch (_) {}
    };

    $("#qcPrio").onchange = e => { S.qcByPriority = e.target.checked; S.qcPage = 0; render(); };
    $("#qcValidate").onclick = async () => {
      try {
        const r = await API.validate(p.id);
        images = await API.images(p.id);
        S.qcByPriority = true; S.qcPage = 0;
        render();
        toast(`Checked ${r.validated} image(s): ${r.flagged} flagged.`, "ok");
      } catch (e) { err(e); }
    };
    $$("#qcFilters [data-f]").forEach(b => b.onclick = () => {
      S.qcFilter = b.dataset.f; S.qcPage = 0;
      render();
    });

    const host = $("#qcGrid");
    if (!list.length) { host.innerHTML = `<div class="empty" style="grid-column:1/-1">No images in this state.</div>`; return; }
    host.innerHTML = pageSlice(list, S.qcPage).map(im => `
      <div class="img-tile qc-tile" data-id="${im.id}" title="${esc(im.filename)}${im.review_note ? "\n" + esc(im.review_note) : ""}">
        <img loading="lazy" src="${API.thumbUrl(p.id, im.id)}" alt="">
        <span class="st ${im.status}"></span>
        ${(im.review_flags || []).length || im.review_note ? `<div class="qc-flags">${(im.review_flags || []).map(f =>
          `<span class="flag-chip" title="${esc(FLAG_HELP[f] || f)}">${esc(f.replace(/_/g, " "))}</span>`).join("")}${
          im.review_note ? `<span class="flag-chip note" title="${esc(im.review_note)}">✎ note</span>` : ""}</div>` : ""}
        <div class="qc-actions">
          <button class="btn small" data-open="${im.id}" title="Open in editor">✎</button>
          <button class="btn small ${im.status === "fix" ? "danger" : ""}" data-reject="${im.id}"
            title="${im.status === "fix" ? "Sent back for a fix — clear" : "Needs a fix — send it back"}">✕</button>
          <button class="btn small ${im.status === "approved" ? "primary" : ""}" data-approve="${im.id}"
            title="${im.status === "approved" ? "Un-approve" : "Approve"}">✓</button>
          <button class="btn small" data-clear="${im.id}" ${im.annotation_count ? "" : "disabled"}
            title="Erase annotations — back to new">🗑</button>
        </div>
        <span class="nm">${esc(im.filename)} · ${im.annotation_count} ann.</span>
      </div>`).join("");

    // already-annotated sections open the image in Quick Review; the ✎ button
    // is the explicit way into the editor from there
    $$(".qc-tile", host).forEach(t => t.onclick = e => {
      if (e.target.closest("button")) return;
      const im = images.find(x => x.id === +t.dataset.id);
      if (REVIEWABLE.includes(im?.status)) startQuickReview(+t.dataset.id, "review");
      else if (im?.status === "approved") startQuickReview(+t.dataset.id, "approved");
      else openReviewImage(+t.dataset.id);
    });
    $$("[data-open]", host).forEach(b => b.onclick = () => openReviewImage(+b.dataset.open));
    $$("[data-approve]", host).forEach(b => b.onclick = async () => {
      const im = images.find(x => x.id === +b.dataset.approve);
      const next = im.status === "approved" ? "labeled" : "approved";
      try { im.status = (await API.patchImage(p.id, im.id, { status: next })).status; render(); }
      catch (e) { err(e); }
    });
    $$("[data-clear]", host).forEach(b => b.onclick = async () => {
      const im = images.find(x => x.id === +b.dataset.clear);
      if (!confirm(`Erase all ${im.annotation_count} annotation(s) on "${im.filename}" and make it new again?`)) return;
      try { await API.saveAnnotations(p.id, im.id, []); }
      catch (e) { return err(e); }
      im.status = "new"; im.annotation_count = 0;
      render();
      toast("Annotations cleared.", "ok");
    });
    $$("[data-reject]", host).forEach(b => b.onclick = async () => {
      const im = images.find(x => x.id === +b.dataset.reject);
      const next = im.status === "fix" ? "labeled" : "fix";
      try { im.status = (await API.patchImage(p.id, im.id, { status: next })).status; render(); }
      catch (e) { err(e); }
    });
  }

  function openReviewImage(imgId) {
    // viewAnnotate() re-fetches images itself, so hand it a hint instead of
    // pre-setting S.images/S.curImage directly (that assignment would just get
    // overwritten by the fresh fetch before it's ever read).
    S.pendingImageId = imgId;
    S.annotateScope = S.qcFilter;   // confine Prev/Next + the counter to this section's images
    S.warnIfAnnotated = S.qcFilter === "new";
    nav("annotate");
  }

  render();
}

// The pixel box an annotation covers (polygons by their bounding box), and box overlap.
function annBox(a) {
  if (a.kind === "bbox") return a.data;
  if (a.kind !== "polygon" || !a.data.points?.length) return null;
  const xs = a.data.points.map(q => q[0]), ys = a.data.points.map(q => q[1]);
  const x = Math.min(...xs), y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}
// Overlap of two outlines by area (rasterized) — two triangles splitting one square share a box,
// not an object.
function polyIou(p, q) {
  const all = p.concat(q), xs = all.map(v => v[0]), ys = all.map(v => v[1]);
  const x0 = Math.min(...xs), y0 = Math.min(...ys);
  const s = 128 / Math.max(Math.max(...xs) - x0, Math.max(...ys) - y0, 1);
  const W = Math.ceil((Math.max(...xs) - x0) * s) + 2, H = Math.ceil((Math.max(...ys) - y0) * s) + 2;
  const fill = poly => {
    const c = document.createElement("canvas"); c.width = W; c.height = H;
    const g = c.getContext("2d");
    g.beginPath();
    poly.forEach(([x, y], i) => i ? g.lineTo((x - x0) * s, (y - y0) * s) : g.moveTo((x - x0) * s, (y - y0) * s));
    g.closePath(); g.fill();
    return g.getImageData(0, 0, W, H).data;
  };
  const A = fill(p), B = fill(q);
  let inter = 0, union = 0;
  for (let i = 3; i < A.length; i += 4) {
    const a = A[i] > 127, b = B[i] > 127;
    if (a && b) inter++;
    if (a || b) union++;
  }
  return union ? inter / union : 0;
}
function boxIou(a, b) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const u = a.w * a.h + b.w * b.h - ix * iy;
  return u > 0 ? ix * iy / u : 0;
}

// Shared by Quick Review, the auto-label preview grid and Test model: annotations -> SVG shapes + labels.
// o.fontSize   label size in image pixels (default: from the image width)
// o.strokePx   outline width in SCREEN pixels, constant at any zoom (default: scales with the image)
// o.hidden     Set of class ids not to draw · o.selected  id of the annotation to highlight
// o.conf       false = no confidence in the label · o.smallOnTop  small shapes drawn last (clickable)
function annotationShapesSvg(anns, classes, imgWidth, o = {}) {
  const strokeW = o.strokePx || Math.max(2, Math.round(imgWidth / 350));
  const fixed = o.strokePx ? ` vector-effect="non-scaling-stroke"` : "";
  const fontSize = o.fontSize || Math.min(42, Math.max(14, Math.round(imgWidth / 40)));
  const pad = fontSize * 0.28;
  let list = anns.filter(a => !(o.hidden && o.hidden.has(a.class_id)));
  if (o.smallOnTop) {
    const area = a => { const b = annBox(a); return b ? b.w * b.h : Infinity; };
    list = list.slice().sort((a, b) => area(b) - area(a));
  }
  return list.map(a => {
    const c = classes.find(x => x.id === a.class_id);
    const color = c ? c.color : (a.color || "#999");
    const name = (c ? c.name : (a.class_name || "?")) +
      (a.source === "model" && o.conf !== false ? ` ·${Math.round(a.confidence * 100)}%` : "");
    const sel = o.selected != null && a.id === o.selected;
    const paint = `fill="${color}" style="fill-opacity:var(--ann-fill,.2)" stroke="${sel ? "#fff" : color}"
      stroke-width="${sel ? strokeW * 1.5 : strokeW}"${fixed}`;
    let shape, lx, ly;
    if (a.kind === "bbox") {
      const d = a.data;
      shape = `<rect x="${d.x}" y="${d.y}" width="${d.w}" height="${d.h}" ${paint}/>`;
      lx = d.x; ly = d.y;
    } else if (a.kind === "polygon") {
      const pts = a.data.points.map(pt => pt.join(",")).join(" ");
      shape = `<polygon points="${pts}" ${paint}/>`;
      [lx, ly] = a.data.points[0];
    } else if (a.kind === "classification") {
      shape = ""; lx = 0; ly = 0;                   // whole-image class: just the tag, top-left
    } else return "";
    // label tag above the shape's corner — clamped so it never sits above the image's own top edge
    const labelY = Math.max(fontSize + pad, ly);
    const labelW = name.length * fontSize * 0.62 + pad * 2;
    const label = `<rect x="${lx}" y="${labelY - fontSize - pad}" width="${labelW}" height="${fontSize + pad * 1.4}" fill="${color}"/>
      <text x="${lx + pad}" y="${labelY - pad * 0.9}" font-size="${fontSize}" font-family="monospace"
        font-weight="600" fill="#0a0a0a">${esc(name)}</text>`;
    return `<g class="ann${sel ? " sel" : ""}" data-ann="${a.id ?? ""}"><g class="ann-box">${shape}</g><g class="ann-label">${label}</g></g>`;
  }).join("");
}

// The rail's Review item: the queue of everything waiting for a decision (auto, labeled, ready), one image at a time.
function viewReviewQueue() {
  S.reviewMode = "review";
  S.pendingImageId = null;
  return viewQuickReview();
}

function startQuickReview(imgId, mode = "review") {
  S.pendingImageId = imgId ?? null;
  S.reviewMode = mode;
  nav("quickreview");
}

// How the review screen draws annotations — remembered per browser.
const QR_DEFAULTS = { labels: true, boxes: true, fill: 0.1, labelPx: 12 };
function qrLoadPrefs() {
  try { return { ...QR_DEFAULTS, ...JSON.parse(localStorage.getItem("yaap.reviewView") || "{}") }; }
  catch (_) { return { ...QR_DEFAULTS }; }
}
function qrSavePrefs(v) { try { localStorage.setItem("yaap.reviewView", JSON.stringify(v)); } catch (_) {} }

/* ── quick review: one image filling the window, in two modes.
   "review"   — accept/reject, auto-advances, drains the "To review" queue; ←/→ step without deciding.
   "approved" — browse the approved images, plus a revert button.
   Both share the viewer: wheel zooms at the cursor, drag pans, labels and outlines keep their
   on-screen size at any zoom, and the overlays can be switched off (B boxes, L labels, hold H for
   the bare image, class chips hide one class). ── */
async function viewQuickReview() {
  const seq = S.navSeq;
  const p = S.project;
  const mode = S.reviewMode || "review";
  S.reviewMode = null;
  let images;
  try { images = await API.images(p.id); } catch (e) { return err(e); }
  if (seq !== S.navSeq) return;

  let queue = images.filter(im => qcMatch(im, mode === "approved" ? "approved" : "reviewable"));
  if (S.reviewOnly) {
    const only = new Set(S.reviewOnly);
    queue = queue.filter(im => only.has(im.id));
    S.reviewOnly = null;
  }
  if (S.pendingImageId != null) {
    const i = queue.findIndex(x => x.id === S.pendingImageId);
    if (i > 0) queue = queue.slice(i);
    S.pendingImageId = null;
  }
  if (!queue.length) {
    toast(mode === "approved" ? "No approved images yet." : "Nothing left to review.", "ok");
    nav("overview");
    return;
  }

  const prefs = qrLoadPrefs();
  const hidden = new Set();            // class ids switched off with the chips — kept from image to image
  let idx = 0, anns = [], shownAnnIds = [], selId = null, view = null, im = null, drawnScale = 0;

  const svg = () => $(".qr-frame svg");
  // image pixels per screen pixel at the current zoom
  function pxScale() {
    const s = svg(); if (!s) return 1;
    const m = s.getScreenCTM && s.getScreenCTM();
    return m && m.a ? 1 / m.a : im.width / (s.clientWidth || im.width);
  }
  function draw() {
    const g = $("#qrAnns"); if (!g) return;
    drawnScale = pxScale();
    g.innerHTML = annotationShapesSvg(anns, p.classes, im.width, {
      fontSize: prefs.labelPx * drawnScale, strokePx: 2, hidden, selected: selId, smallOnTop: true });
    const del = $("#qrDelete"); if (del) del.disabled = selId == null || mode !== "review";
  }
  // labels are sized in image pixels, so they are redrawn when the zoom (not the position) changes
  function redrawIfScaled() { if (Math.abs(pxScale() - drawnScale) > drawnScale * 0.01) draw(); }
  function applyView() {
    const s = svg(); if (!s) return;
    s.setAttribute("viewBox", `${view.x} ${view.y} ${view.w} ${view.h}`);
    const lvl = $("#qrZoomLevel"); if (lvl) lvl.textContent = Math.round(im.width / view.w * 100) + "%";
    redrawIfScaled();
  }
  function fit() { view = { x: 0, y: 0, w: im.width, h: im.height }; applyView(); }
  function zoomAt(f, cx = view.x + view.w / 2, cy = view.y + view.h / 2) {
    const w = Math.min(im.width, Math.max(im.width / 40, view.w / f));
    if (w >= im.width) return fit();
    const k = w / view.w;
    view = { x: cx - (cx - view.x) * k, y: cy - (cy - view.y) * k, w, h: view.h * k };
    applyView();
  }
  function toImage(e) {
    const s = svg(), m = s.getScreenCTM && s.getScreenCTM();
    if (!m) return [view.x + view.w / 2, view.y + view.h / 2];
    const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    return [q.x, q.y];
  }
  function applyPrefs() {
    const f = $(".qr-frame"); if (!f) return;
    f.classList.toggle("hide-boxes", !prefs.boxes);
    f.classList.toggle("hide-labels", !prefs.labels);
    f.style.setProperty("--ann-fill", prefs.fill);
    $("#qrBoxes")?.classList.toggle("on", prefs.boxes);
    $("#qrLabels")?.classList.toggle("on", prefs.labels);
    qrSavePrefs(prefs);
  }
  function peek(on) { $(".qr-frame")?.classList.toggle("peek", on); }
  function renderChips() {
    const host = $("#qrClasses"); if (!host) return;
    const n = {};
    for (const a of anns) n[a.class_id] = (n[a.class_id] || 0) + 1;
    host.innerHTML = p.classes.filter(c => n[c.id]).map(c => `
      <button class="qr-chip ${hidden.has(c.id) ? "off" : ""}" data-c="${c.id}" title="Show / hide this class">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)} <span class="mono">${n[c.id]}</span></button>`).join("")
      || `<span class="faint">No annotations on this image.</span>`;
    $$("[data-c]", host).forEach(b => b.onclick = () => {
      const id = +b.dataset.c;
      hidden.has(id) ? hidden.delete(id) : hidden.add(id);
      renderChips(); draw();
    });
  }
  function go(d) {
    const n = idx + d;
    if (n < 0 || n >= queue.length) return;
    idx = n; renderCurrent();
  }
  function openEditor() {
    S.pendingImageId = im.id;
    S.annotateScope = mode === "approved" ? "approved" : "reviewable";
    S.warnIfAnnotated = false;
    nav("annotate");
  }
  // remove the selected box right here — the quick fix for an obvious false positive
  async function removeSelected() {
    const a = anns.find(x => x.id === selId);
    if (!a || mode !== "review") return;
    const rest = anns.filter(x => x.id !== selId).map(x => ({ class_id: x.class_id, kind: x.kind, data: x.data,
      source: x.source, confidence: x.confidence, origin: x.origin || "", uid: x.uid || null }));
    try { await API.saveAnnotations(p.id, im.id, rest, anns.map(x => x.id)); }
    catch (e) {
      if (e.status === 409) { toast(e.message); return renderCurrent(); }
      return err(e);
    }
    try { anns = await API.annotations(p.id, im.id); } catch (_) { anns = anns.filter(x => x.id !== selId); }
    shownAnnIds = anns.map(x => x.id);
    selId = null;
    const cnt = $("#qrCount"); if (cnt) cnt.textContent = `${anns.length} annotation(s)`;
    renderChips(); draw();
  }

  function onKey(e) {
    if (e.target.matches("input,textarea,select")) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if (k === "Escape") { if (selId != null) { selId = null; return draw(); } return $("#qrExit")?.click(); }
    if (k === "h") return peek(true);
    if (k === "b") { prefs.boxes = !prefs.boxes; return applyPrefs(); }
    if (k === "l") { prefs.labels = !prefs.labels; return applyPrefs(); }
    if (k === "f" || k === "0") return fit();
    if (k === "+" || k === "=") return zoomAt(1.25);
    if (k === "-") return zoomAt(0.8);
    if (k === "e") return openEditor();
    if (k === "Delete" || k === "Backspace") { e.preventDefault(); return removeSelected(); }
    if (k === "ArrowLeft") return go(-1);
    if (k === "ArrowRight") return go(1);
    if (mode === "review") {
      if (k === "a") $("#qrAccept")?.click();
      else if (k === "r") $("#qrReject")?.click();
    }
  }
  function onKeyUp(e) { if (e.key.toLowerCase() === "h") peek(false); }
  const onResize = () => redrawIfScaled();
  window.addEventListener("keydown", onKey);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("resize", onResize);
  window.addEventListener("hashchange", function cleanup() {
    window.removeEventListener("keydown", onKey);
    window.removeEventListener("keyup", onKeyUp);
    window.removeEventListener("resize", onResize);
    window.removeEventListener("hashchange", cleanup);
  });

  async function renderCurrent() {
    im = queue[idx];
    anns = [];
    try { anns = await API.annotations(p.id, im.id); } catch (e) { /* show image without overlays */ }
    shownAnnIds = anns.map(a => a.id);
    selId = null;
    const flags = (im.review_flags || []).map(f =>
      `<span class="flag-chip" title="${esc(FLAG_HELP[f] || f)}">${esc(f.replace(/_/g, " "))}</span>`).join("");
    const nav2 = `
      <button class="btn" id="qrPrev" ${idx === 0 ? "disabled" : ""} title="Previous image, no decision (←)">←</button>`;
    const next2 = `
      <button class="btn" id="qrNext" ${idx === queue.length - 1 ? "disabled" : ""} title="Next image, no decision (→)">→</button>`;
    const actionsHtml = mode === "review" ? `${nav2}
        <button class="btn danger qr-btn" id="qrReject">✕ Reject <span class="kbd">R</span></button>
        <button class="btn primary qr-btn" id="qrAccept">✓ Accept <span class="kbd">A</span></button>${next2}`
      : `${nav2}
        <button class="btn danger qr-btn" id="qrRevert">↺ Send back for a fix</button>${next2}`;

    $("#stage").innerHTML = `<div class="qr">
      <div class="qr-bar">
        <button class="btn small ghost" id="qrExit" title="Back to the project Home (Esc)">⏏ Exit</button>
        <b class="qr-title">${mode === "approved" ? "Approved images" : "Review queue"}</b>
        <span class="sub">${idx + 1} of ${queue.length} · ${esc(im.filename)} · <span id="qrCount">${anns.length} annotation(s)</span></span>
        <span style="flex:1"></span>
        <button class="btn small qr-toggle" id="qrBoxes" title="Show / hide boxes and outlines (B)">Boxes <span class="kbd">B</span></button>
        <button class="btn small qr-toggle" id="qrLabels" title="Show / hide the name tags (L). Hover a box to see its tag while they are hidden.">Labels <span class="kbd">L</span></button>
        <button class="btn small" id="qrPeek" title="Hold to see the bare image (hold H)">Hold: bare image <span class="kbd">H</span></button>
        <label class="qr-slider" title="How strongly shapes are filled — 0 leaves only the outline">Fill
          <input type="range" id="qrFill" min="0" max="0.5" step="0.05" value="${prefs.fill}"></label>
        <label class="qr-slider" title="Size of the name tags — the same on screen at any zoom">Label size
          <input type="range" id="qrLabelPx" min="8" max="24" step="1" value="${prefs.labelPx}"></label>
        <span class="qr-zoom">
          <button class="btn small" id="qrZoomOut" title="Zoom out (−)">−</button>
          <span class="mono" id="qrZoomLevel">100%</span>
          <button class="btn small" id="qrZoomIn" title="Zoom in (+)">+</button>
          <button class="btn small ghost" id="qrZoomReset" title="Fit the image to the window (F)">Fit</button>
        </span>
      </div>
      <div class="qr-classes" id="qrClasses"></div>
      <div class="qr-frame">
        <svg viewBox="0 0 ${im.width} ${im.height}" preserveAspectRatio="xMidYMid meet">
          <image href="${API.imageUrl(p.id, im.id)}" width="${im.width}" height="${im.height}"></image>
          <g id="qrAnns"></g>
        </svg>
        ${flags || im.review_note ? `<div class="qr-note">${flags}${im.review_note ? `<span>${esc(im.review_note)}</span>` : ""}</div>` : ""}
      </div>
      <div class="qr-actions">
        <span class="qr-side faint">Scroll to zoom · drag to move · click a box to select it</span>
        ${actionsHtml}
        <span class="qr-side" style="justify-content:flex-end">
          <button class="btn small" id="qrDelete" disabled title="${mode === "review"
            ? "Remove the selected box (Del)" : "Removing a box would un-approve the image — open the editor instead"}">🗑 Remove box <span class="kbd">Del</span></button>
          <button class="btn small" id="qrEdit" title="Open this image in the editor (E)">✎ Edit <span class="kbd">E</span></button>
        </span>
      </div>
    </div>`;

    view = { x: 0, y: 0, w: im.width, h: im.height };
    applyPrefs();
    renderChips();
    applyView();
    draw();

    $("#qrExit").onclick = () => nav("overview");
    $("#qrBoxes").onclick = () => { prefs.boxes = !prefs.boxes; applyPrefs(); };
    $("#qrLabels").onclick = () => { prefs.labels = !prefs.labels; applyPrefs(); };
    const pk = $("#qrPeek");
    pk.onpointerdown = () => peek(true);
    pk.onpointerup = pk.onpointerleave = () => peek(false);
    $("#qrFill").oninput = e => { prefs.fill = +e.target.value; applyPrefs(); };
    $("#qrLabelPx").oninput = e => { prefs.labelPx = +e.target.value; qrSavePrefs(prefs); draw(); };
    $("#qrZoomIn").onclick = () => zoomAt(1.25);
    $("#qrZoomOut").onclick = () => zoomAt(0.8);
    $("#qrZoomReset").onclick = fit;
    $("#qrEdit").onclick = openEditor;
    $("#qrDelete").onclick = removeSelected;
    $("#qrPrev").onclick = () => go(-1);
    $("#qrNext").onclick = () => go(1);

    const frame = $(".qr-frame");
    frame.addEventListener("wheel", e => {
      e.preventDefault();
      zoomAt(e.deltaY < 0 ? 1.2 : 1 / 1.2, ...toImage(e));
    }, { passive: false });
    frame.addEventListener("dblclick", fit);
    let drag = null;
    frame.addEventListener("pointerdown", e => {
      if (e.button !== 0 || e.target.closest(".qr-note")) return;
      drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y, k: pxScale(), moved: false,
               ann: e.target.closest(".ann")?.dataset.ann };
    });
    frame.addEventListener("pointermove", e => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 4) return;
      drag.moved = true;
      frame.classList.add("panning");
      view.x = Math.min(im.width - view.w * 0.2, Math.max(-view.w * 0.8, drag.vx - dx * drag.k));
      view.y = Math.min(im.height - view.h * 0.2, Math.max(-view.h * 0.8, drag.vy - dy * drag.k));
      applyView();
    });
    const endDrag = () => {
      if (!drag) return;
      frame.classList.remove("panning");
      if (!drag.moved) {                       // a click: select the box under it, or clear the selection
        const id = drag.ann ? +drag.ann : null;
        selId = id != null && id === selId ? null : id;
        draw();
      }
      drag = null;
    };
    frame.addEventListener("pointerup", endDrag);
    frame.addEventListener("pointerleave", () => { if (drag && drag.moved) endDrag(); else drag = null; });

    if (mode === "review") {
      $("#qrAccept").onclick = () => decide("approved");
      $("#qrReject").onclick = () => decide("fix");
    } else {
      $("#qrRevert").onclick = () => revert();
    }
  }

  let deciding = false;
  async function decide(status) {
    if (deciding) return;               // a second A/R before the next image is shown would hit it unseen
    deciding = true;
    try { await decideNow(status); } finally { deciding = false; }
  }
  async function decideNow(status) {
    const cur = queue[idx];
    // Accept approves what was shown — a Bootstrap round may have replaced it meanwhile
    const body = status === "approved" ? { status, expect_annotations: shownAnnIds } : { status };
    try { await API.patchImage(p.id, cur.id, body); }
    catch (e) {
      if (e.status === 409) { toast(e.message); return renderCurrent(); }
      return err(e);
    }
    idx++;
    if (idx >= queue.length) {
      toast("Review queue complete!", "ok");
      nav("overview");
      return;
    }
    await renderCurrent();
  }

  async function revert() {
    const cur = queue[idx];
    try { await API.patchImage(p.id, cur.id, { status: "fix" }); } catch (e) { return err(e); }
    toast(`"${cur.filename}" sent back for a fix.`, "ok");
    queue.splice(idx, 1);
    if (!queue.length) {
      toast("No more approved images.", "ok");
      nav("overview");
      return;
    }
    if (idx >= queue.length) idx = queue.length - 1;
    renderCurrent();
  }

  await renderCurrent();
}

/* ── classes ──────────────────────────────────────────────────────── */
async function viewClasses() {
  const p = S.project;
  $("#stage").innerHTML = `<div class="stage-pad" style="max-width:640px">
    <h1 class="page">Classes</h1>
    <p class="sub">The class order here becomes the class index in exported YOLO labels —
      keep it stable once you start training.</p>
    <div class="row" style="margin-bottom:16px">
      <input class="input" id="clsName" placeholder="New class name" style="flex:1">
      <button class="btn primary" id="clsAdd">Add class</button>
    </div>
    <div id="clsList"></div>
    <div class="card" id="clsProposals" style="margin-top:16px" hidden></div>
    <h2 class="page" style="margin-top:28px;font-size:16px">Labeling guidelines</h2>
    <p class="sub">Rules that apply to every class — occlusion, truncation, crowds, reflections. Agents read
      them before every run.</p>
    <textarea class="input" id="projGuidelines" rows="4" style="width:100%"
      placeholder="e.g. Label an object if at least a third of it is visible. Don't label reflections.">${esc(p.guidelines || "")}</textarea>
    <h2 class="page" style="margin-top:28px;font-size:16px">Agents</h2>
    <p class="sub">What an AI agent connected over MCP may do in this project. Nothing an agent or a model
      produced is final until it is approved.</p>
    <div class="card" id="agentPolicy">
      <label class="field-row">Review
        <select class="input" data-set="review_mode">
          <option value="full_review">Agent triages, a person approves</option>
          <option value="agent_review">Agent triages</option>
          <option value="model_only">Structural checks only</option></select></label>
      <label class="field-row" title="With a hosted agent, pictures it looks at are sent to its model provider">What the agent may see
        <select class="input" data-set="agent_visual_access">
          <option value="full">Full images</option>
          <option value="crops_only">Object crops only</option>
          <option value="off">Nothing — statistics and geometry only</option></select></label>
      <label class="chk"><input type="checkbox" data-set="agent_can_approve"> Agent may approve images</label>
      <label class="chk" style="margin-top:6px" title="An agent labels or fixes images and sample-checks them, then marks them “review”. Off: Bootstrap learns only from what you labeled or approved.">
        <input type="checkbox" data-set="bootstrap_uses_reviewed"> Bootstrap also learns from images an agent marked “review”</label>
    </div></div>`;
  $("#projGuidelines").onchange = async e => {
    try { S.project = await API.updateProject(p.id, { guidelines: e.target.value }); toast("Guidelines saved.", "ok"); }
    catch (e2) { err(e2); }
  };
  $$("#agentPolicy [data-set]").forEach(el => {
    const key = el.dataset.set, cur = (p.settings || {})[key];
    if (el.type === "checkbox") el.checked = !!cur; else el.value = cur;
    el.onchange = async () => {
      const value = el.type === "checkbox" ? el.checked : el.value;
      if (key === "agent_can_approve" && value &&
          !confirm("Let an agent approve images? Approved images go into dataset versions without a person looking at them.")) {
        el.checked = false; return;
      }
      try { S.project = await API.updateProject(p.id, { settings: { [key]: value } }); toast("Saved.", "ok"); }
      catch (e2) { err(e2); }
    };
  });
  let waiting = 0;                       // images with SAM-outlined objects that still need a class
  API.images(p.id).then(ims => { waiting = ims.filter(im => im.proposal_count > 0).length; render(); }).catch(() => {});

  function render() {
    $("#clsList").innerHTML = S.project.classes.map((c, i) => `
      <div class="class-row" data-id="${c.id}">
        <input type="color" value="${c.color}" title="Class color">
        <span class="swatch" style="background:${c.color}"></span>
        <span class="nm" contenteditable spellcheck="false">${esc(c.name)}</span>
        <span class="idx">idx ${i} · key ${i < 9 ? i + 1 : i === 9 ? 0 : "—"}</span>
        <button class="btn ghost small">✕</button>
        <textarea class="input cls-desc" rows="1" placeholder="What counts as “${esc(c.name)}”, and what doesn't — for annotators and agents">${esc(c.description || "")}</textarea>
      </div>`).join("") || `<div class="empty">No classes yet — add one above.</div>`;
    const box = $("#clsProposals");
    box.hidden = !(waiting && S.project.classes.length);
    if (!box.hidden) {
      box.innerHTML = `<div class="row" style="align-items:center;justify-content:space-between;gap:12px">
        <span class="sub" style="margin:0">SAM outlined objects in <b>${waiting}</b> image(s) — they're waiting for a class.</span>
        <button class="btn primary" id="clsLabelFound">Label them →</button></div>`;
      $("#clsLabelFound").onclick = () => { S.annotateScope = "proposals"; nav("annotate"); };
    }
    $$(".class-row").forEach(row => {
      const cid = +row.dataset.id;
      $("input[type=color]", row).onchange = async e => {
        try { await API.updateClass(p.id, cid, { color: e.target.value }); refresh(); } catch (e2) { err(e2); }
      };
      $(".nm", row).onblur = async e => {
        try { await API.updateClass(p.id, cid, { name: e.target.textContent.trim() }); refresh(); } catch (e2) { err(e2); }
      };
      $(".cls-desc", row).onchange = async e => {
        try { await API.updateClass(p.id, cid, { description: e.target.value }); toast("Description saved.", "ok"); }
        catch (e2) { err(e2); }
      };
      $("button", row).onclick = async () => {
        if (!confirm("Delete class and all of its annotations?")) return;
        try { await API.deleteClass(p.id, cid); refresh(); } catch (e2) { err(e2); }
      };
    });
  }
  async function refresh() { S.project = await API.project(p.id); render(); }
  $("#clsAdd").onclick = async () => {
    const name = $("#clsName").value.trim();
    if (!name) return;
    try { await API.addClass(p.id, { name }); $("#clsName").value = ""; refresh(); } catch (e) { err(e); }
  };
  $("#clsName").onkeydown = e => { if (e.key === "Enter") $("#clsAdd").click(); };
  render();
}

/* ── activity: jobs + feed ────────────────────────────────────────── */
const FLAG_HELP = {
  invalid_geometry: "A shape is outside the image or has no size",
  agent_doubt: "An agent was unsure — see its note",
  overlap_dup: "Two shapes of one class on the same object",
  low_conf: "A prediction with low confidence",
  count_outlier: "Far more or fewer objects than usual",
  size_outlier: "An object far larger or smaller than usual for its class",
  below_min_size: "An object smaller than its class's size floor",
  edge_truncated: "A shape touches the image border",
  model_disagree: "Two models disagreed",
  box_mask_mismatch: "The box and the mask disagree",
};
const JOB_LABEL = { autolabel: "Auto-label", find_all: "Find all", find_proposals: "Find all (outlines)",
                    bootstrap: "Bootstrap", score: "Uncertainty ranking", train: "Training" };
async function viewActivity() {
  const seq = S.navSeq, p = S.project;
  const when = t => t ? new Date(t + "Z").toLocaleString() : "";
  async function load() {
    let jobs, events;
    try { [jobs, events] = await Promise.all([API.allJobs(p.id), API.activity(p.id)]); } catch (e) { return err(e); }
    if (seq !== S.navSeq) return;
    const open = new Set($$("#jobList details[open]").map(d => d.dataset.id));
    $("#actBody").innerHTML = `<div id="jobList">${jobs.jobs.map(j => `
        <details class="card job-row" data-id="${j.id}" ${open.has(String(j.id)) ? "open" : ""}>
          <summary>
            <span class="job-st ${j.status}">${j.status.replace("_", " ")}</span>
            <b>${esc(JOB_LABEL[j.type] || j.type)}</b> <span class="mono">#${j.id}</span>
            <span class="chip mono">${j.processed}/${j.total}</span>
            ${j.actor === "agent" ? `<span class="src-agent">${esc(j.agent || "agent")}</span>` : ""}
            <span class="sub" style="margin:0 0 0 auto">${when(j.created_at)}</span>
            ${["queued", "running"].includes(j.status) ? `<button class="btn small" data-cancel="${j.id}">Cancel</button>` : ""}
            ${j.can_rollback ? `<button class="btn small ghost" data-rollback="${j.id}" title="Undo this run's annotations">Roll back</button>` : ""}
          </summary>
          ${j.error ? `<div class="sub" style="color:var(--danger,#E5484D)">${esc(j.error)}</div>` : ""}
          <pre class="mono job-detail">${esc(JSON.stringify({ params: j.params, result: { ...j.result, labeled_image_ids: undefined } }, null, 1))}</pre>
        </details>`).join("") || `<div class="empty">No jobs yet — run Auto-label, or connect an agent.</div>`}</div>
      <h2 class="page" style="margin-top:28px;font-size:16px">Feed</h2>
      <div class="card" id="evList">${events.events.map(e => `
        <div class="ev-row"><span class="mono sub" style="margin:0">${when(e.created_at)}</span>
          <span class="ev-actor ${e.actor}">${e.actor}</span> ${esc(e.message)}</div>`).join("")
        || `<div class="empty">Nothing yet.</div>`}</div>`;
    $$("[data-cancel]").forEach(b => b.onclick = async ev => {
      ev.preventDefault();
      try { await API.cancelJob(p.id, +b.dataset.cancel); load(); } catch (e) { err(e); }
    });
    $$("[data-rollback]").forEach(b => b.onclick = async ev => {
      ev.preventDefault();
      if (!confirm(`Roll back job #${b.dataset.rollback}? Its annotations are removed; edits made since are kept.`)) return;
      try {
        const r = await API.rollbackJob(p.id, +b.dataset.rollback);
        toast(`Rolled back: ${r.removed} removed, ${r.restored} restored` +
              (r.kept_later_edits ? `, ${r.kept_later_edits} kept (edited since)` : "") + ".", "ok", 8000);
        load();
      } catch (e) { err(e); }
    });
  }
  $("#stage").innerHTML = `<div class="stage-pad" style="max-width:900px">
    <h1 class="page">Activity</h1>
    <p class="sub">Every model run in this project — started by you or by an agent — and what happened.
      A finished run can be rolled back: the annotations it added are removed, the ones it replaced
      come back, and anything edited since is kept.</p>
    <div class="card" id="covCard" style="margin-bottom:12px">
      <b>Where this project stands</b>
      <div id="covBody" class="sub" style="margin:6px 0 0">Loading…</div></div>
    <div class="card" id="fbCard">
      <b>Tell the agent what's wrong</b>
      <p class="sub" style="margin:4px 0 8px">Short remarks about labels you had to fix — it tunes prompts, class
        descriptions and the next Bootstrap round from these and from your corrections.</p>
      <div class="row" style="gap:8px;align-items:flex-start">
        <select class="input" id="fbClass" style="max-width:170px"><option value="">Any class</option>
          ${p.classes.map(c => `<option value="${c.id}">${esc(c.name)}</option>`).join("")}</select>
        <textarea class="input" id="fbText" rows="2" maxlength="500" style="flex:1"
          placeholder="e.g. USB boxes should include the sticker · misses 40_pins when the board is rotated"></textarea>
        <button class="btn primary" id="fbSend">Send</button></div>
      <div id="fbStats" class="sub" style="margin:10px 0 0"></div></div>
    <div id="actBody" style="margin-top:20px"></div></div>`;
  async function loadCoverage() {
    try {
      const c = await API.coverage(p.id);
      const who = { agent: "agent", person: "you", nobody: "" }[c.who] || "";
      $("#covBody").innerHTML = `<div style="margin-bottom:8px"><b>${who ? who + ": " : ""}</b>${esc(c.next_step)}</div>
        <table class="fb-table"><tr><th>Class</th><th>Labeled by</th><th>Your images</th><th>Machine objects</th>
        <th>Missing on</th></tr>${c.classes.map(x => `<tr><td>${esc(x.class)}</td>
          <td>${x.state === "needs_your_labels" ? "<b>you only — needs your labels</b>" : esc(x.labeled_by)}</td>
          <td>${x.your_images}</td><td>${Object.values(x.machine_objects).reduce((a, b) => a + b, 0)}</td>
          <td>${x.images_missing_it == null ? "–" : x.images_missing_it + " image(s)"}</td></tr>`).join("")}</table>`;
    } catch (_) { $("#covBody").textContent = ""; }
  }
  async function loadFeedback() {
    try {
      const f = await API.feedback(p.id);
      const rows = f.classes.filter(c => c.machine_objects || c.missed_by_machine);
      $("#fbStats").innerHTML = (rows.length ? `<table class="fb-table"><tr><th>Class</th><th>Machine objects</th>
        <th>Kept</th><th>Adjusted</th><th>Other class</th><th>Deleted</th><th>Missed</th></tr>${rows.map(c => `
        <tr><td>${esc(c.class)}</td><td>${c.machine_objects}</td><td>${c.kept}</td><td>${c.adjusted}</td>
        <td>${c.relabeled}</td><td>${c.deleted}</td><td>${c.missed_by_machine}</td></tr>`).join("")}</table>`
        : "Corrections show up here once you've reviewed images a model or agent labeled.") +
        (f.remarks.length ? `<div style="margin-top:8px">${f.remarks.slice(0, 5).map(r =>
          `<div class="ev-row"><span class="ev-actor ${r.actor}">${r.actor}</span>${r.class ? `<b>${esc(r.class)}</b> ` : ""}${esc(r.text)}</div>`).join("")}</div>` : "");
    } catch (_) {}
  }
  $("#fbSend").onclick = async () => {
    const text = $("#fbText").value.trim();
    if (!text) return;
    try {
      await API.sendRemark(p.id, { text, class_id: $("#fbClass").value ? +$("#fbClass").value : null });
      $("#fbText").value = ""; toast("Sent — the agent reads it next time it runs.", "ok");
      loadFeedback(); loadCoverage(); load();
    } catch (e) { err(e); }
  };
  loadFeedback();
  loadCoverage();
  await load();
  S.jobPoll = setInterval(load, 4000);
}

/* ── annotate ─────────────────────────────────────────────────────── */
async function viewAnnotate() {
  const seq = S.navSeq;
  const p = S.project;
  try { S.images = await API.images(p.id); } catch (e) { return err(e); }
  if (seq !== S.navSeq) return;     // the user went to another view meanwhile
  if (!S.images.length) {
    $("#stage").innerHTML = `<div class="stage-pad"><div class="empty">Upload images first.</div></div>`; return;
  }
  if (!p.classes.length && p.task_type !== "detect") { /* classes needed for all tasks actually */ }
  if (!p.classes.length) {
    $("#stage").innerHTML = `<div class="stage-pad"><div class="empty">
      Add at least one class before annotating. <br><br>
      <button class="btn primary" onclick="nav('classes')">Go to classes</button></div></div>`;
    return;
  }
  if (S.annotateScope) {
    // confine Prev/Next and the "N/total" counter to just this QC section's
    // images — a snapshot taken now, not re-filtered as statuses change
    // during the session (so the count doesn't shift under you mid-edit)
    const scoped = S.images.filter(im => qcMatch(im, S.annotateScope));
    if (!scoped.length) {
      S.annotateScope = null;
      $("#stage").innerHTML = `<div class="stage-pad"><div class="empty">
        No images to annotate. <br><br>
        <button class="btn primary" onclick="nav('overview')">Return to Overview</button></div></div>`;
      return;
    }
    S.images = scoped;
  }
  S.annotateScope = null;   // one-shot — only applies to this entry, not future navigation

  // active learning: ranked images exist → offer to walk them most-uncertain first
  // (images nobody has checked yet — unlabeled or holding unreviewed predictions; the rest keeps its order, after them)
  const hasScores = S.images.some(im => im.uncertainty != null);
  let uncOn = false;
  try { uncOn = hasScores && localStorage.getItem("yaap.uncertainFirst") === "1"; } catch (_) {}
  if (uncOn) {
    const unchecked = ["new", "auto", "ready"];
    const ranked = S.images.filter(im => im.uncertainty != null && unchecked.includes(im.status))
      .sort((a, b) => b.uncertainty - a.uncertainty);
    const rest = S.images.filter(im => !ranked.includes(im));
    S.images = [...ranked, ...rest];
    if (S.pendingImageId == null) S.curImage = 0;     // the top of the ranking is always the next one to label
  }

  if (S.pendingImageId != null) {
    const i = S.images.findIndex(x => x.id === S.pendingImageId);
    S.curImage = i >= 0 ? i : 0;
    S.pendingImageId = null;
  } else if (S.curImage < 0 || S.curImage >= S.images.length) {
    S.curImage = 0;
  }
  const warnIfAnnotated = S.warnIfAnnotated;
  S.warnIfAnnotated = false;   // one-shot — consumed here, reused by loadImage() below for this session

  S.activeClassId = S.activeClassId ?? p.classes[0].id;
  if (!p.classes.some(c => c.id === S.activeClassId)) S.activeClassId = p.classes[0].id;

  const isCls = p.task_type === "classify";
  // class-by-class labeling state of a "find all" result (see startWalk) — declared before the
  // Editor is built: its constructor already calls back into updateSamStrip(), which reads it
  let walk = null;
  $("#stage").innerHTML = `
  <div class="editor">
    <div class="ed-canvas-wrap">
      <canvas id="edCanvas"></canvas>
      ${isCls ? "" : `
      <div class="ed-toolbar">
        <button class="tool-btn" data-tool="select" title="Select / edit (V)">➤</button>
        <button class="tool-btn active" data-tool="bbox" title="Bounding box (B)">▭</button>
        <button class="tool-btn" data-tool="polygon" title="Polygon (P)" ${p.task_type === "detect" ? "style='display:none'" : ""}>⬠</button>
        <button class="tool-btn sam" data-tool="sam" title="SAM assist — click / shift-click / drag box (S)">✦</button>
        <button class="tool-btn" data-tool="pan" title="Pan (H, or hold Space)">✥</button>
        <span class="tool-sep"></span>
        <button class="tool-btn" id="edUndo" title="Undo (Ctrl+Z)" disabled>↶</button>
        <button class="tool-btn" id="edRedo" title="Redo (Ctrl+Shift+Z / Ctrl+Y)" disabled>↷</button>
      </div>
      <div class="sam-strip" id="samStrip" hidden>
        <select class="input" id="samModel" title="Model variant"></select>
        <label class="sam-simplify" title="Polygon simplification — higher = fewer vertices, coarser edges">
          simplify
          <input type="range" id="samSimplify" min="0.001" max="0.03" step="0.001" value="0.008">
          <span class="mono" id="samSimplifyVal">0.008</span>
        </label>
        <span class="sam-hint mono" id="samHint">click ＋ · shift-click − · drag box</span>
        <button class="btn small" id="samFindAll" hidden title="Find every object like the boxed one in this image (E) — ctrl-click a match to exclude it">E</button>
        <label class="sam-simplify" id="samConfWrap" hidden title="Minimum match score">min score
          <input class="input" id="samConf" type="number" min="5" max="95" step="5" value="25" style="width:56px;display:inline-block">%</label>
        <button class="btn small primary" id="samAccept" hidden>✓ Accept <span class="kbd">↵</span></button>
        <button class="btn small" id="samDiscard" hidden>✕ <span class="kbd">Esc</span></button>
      </div>
      <div class="sam-label-pick" id="samLabelPick" hidden></div>`}
      <div class="ed-topstrip">
        <span class="fn mono" id="edFn"></span>
        <span class="savestate" id="saveState">saved</span>
        <span class="chip warn" id="edAnnotatedWarn" hidden>⚠ already annotated</span>
        <button class="btn small primary" id="edProposals" hidden title="This image has objects SAM outlined that still need a class">⌖ Label found objects</button>
        <label class="chip" id="edUncWrap" hidden title="Order images by model uncertainty (rank them on the Auto-label page)">
          <input type="checkbox" id="edUnc"> Most uncertain first</label>
        <button class="btn small" id="edReject" title="Flag this image as needing re-work">✕ Reject</button>
        <button class="btn small" id="edApprove" title="Mark this image as QC-approved">✓ Approve</button>
        <button class="btn small ghost" id="edExit" title="Save and exit the annotator">⏏ Exit</button>
      </div>
      <div class="ed-hud" id="edHud">—</div>
    </div>
    <aside class="ed-side">
      ${isCls ? `<h4>Label this image</h4><div class="cls-panel" id="clsPanel"></div>`
              : `<h4>Classes <span class="kbd">1–9, 0</span></h4><div class="ed-classes" id="edClasses"></div>
                 <h4>Annotations</h4><div class="ed-anns" id="edAnns"></div>
                 <button class="btn small ghost" id="edMarkEmpty" style="width:100%;margin-top:8px"
                   title="No objects in this image — approve it as empty, so it counts as checked background">∅ Mark empty</button>`}
      <div class="ed-nav">
        <button class="btn" id="prevImg" title="Previous (←)">←</button>
        <span class="chip mono" id="imgPos" style="align-self:center"></span>
        <button class="btn" id="nextImg" title="Next (→)">→</button>
      </div>
    </aside>
  </div>`;

  S.editor?.destroy();
  const editor = S.editor = new Editor($("#edCanvas"), {
    classes: () => S.project.classes,
    getActiveClass: () => S.project.classes.find(c => c.id === S.activeClassId),
    onChange: () => { markDirty(); renderAnnList(); },
    onSelect: i => markSelectedRow(i),          // just move the highlight — rebuilding 900 rows took 0.2 s
    onToolKey: setTool,
    onClassKey: i => {
      const c = p.classes[i]; if (!c) return;
      if (isCls) return tagImage(c.id);          // classification: the key IS the label
      S.activeClassId = c.id; renderSide();
      if (editor.pendingShape) { $("#samLabelPick").hidden = true; editor.assignPendingClass(c.id); }
      else if (!walk && editor.samPending.some(r => !r.off)) acceptSam(c.id);   // a SAM outline waits: the key labels it
    },
    onSamPrompt: runSamPrompt,
    onSamAccept: acceptSam,
    onSamFindAll: () => findAllLikeThis(),
    onSamToggle: ed => { updateSamStrip(ed); samHint(`${ed.samPending.filter(r => !r.off).length}/${ed.samPending.length} match(es) kept — ctrl-click to toggle, then Accept`); },
    onSamState: updateSamStrip,
    onPendingShape: renderLabelPick,
    onHistory: ed => syncUndoButtons(ed),
  });
  // classification projects have no toolbar (no ↶/↷ buttons) — Ctrl+Z / Ctrl+Y still work there
  function syncUndoButtons(ed = editor) {
    const u = $("#edUndo"), r = $("#edRedo");
    if (u) u.disabled = !ed.canUndo();
    if (r) r.disabled = !ed.canRedo();
  }
  if ($("#edUndo")) $("#edUndo").onclick = () => editor.undo();
  if ($("#edRedo")) $("#edRedo").onclick = () => editor.redo();
  // through the local setTool so the toolbar highlight matches the tool
  if (p.task_type === "segment") setTool("polygon");
  if (isCls) setTool("pan");

  $$(".tool-btn[data-tool]").forEach(b => b.onclick = () => setTool(b.dataset.tool));
  function setTool(t) {
    editor.setTool(t);
    $$(".tool-btn").forEach(b => b.classList.toggle("active", b.dataset.tool === t));
    const strip = $("#samStrip");
    if (strip) { strip.hidden = t !== "sam"; if (t === "sam") initSam(); }
  }

  /* ── SAM assist ─────────────────────────────────────────────── */
  let samReady = false, samBusy = false, samInfo = null;
  function fillVariants() {
    const models = samInfo?.models?.length ? samInfo.models : [{ name: "sam3.pt", label: "sam3.pt" }];
    $("#samModel").innerHTML = models.map(m => `<option value="${m.name}">${esc(m.label)}</option>`).join("");
    const stored = localStorage.getItem("yaap.samModel");
    if (stored && models.some(m => m.name === stored)) $("#samModel").value = stored;
  }
  async function initSam() {
    if (samReady) return;
    try {
      samInfo = await API.samModels();
      fillVariants();
      $("#samModel").onchange = () => localStorage.setItem("yaap.samModel", $("#samModel").value);

      const storedSimplify = localStorage.getItem("yaap.samSimplify");
      if (storedSimplify) { $("#samSimplify").value = storedSimplify; $("#samSimplifyVal").textContent = storedSimplify; }
      $("#samSimplify").oninput = () => { $("#samSimplifyVal").textContent = $("#samSimplify").value; };
      $("#samSimplify").onchange = () => {
        localStorage.setItem("yaap.samSimplify", $("#samSimplify").value);
        if (editor.samPts.length || editor.samBox) runSamPrompt(editor);   // re-segment with the new value
      };

      if (!samInfo.ultralytics)
        toast("SAM needs ultralytics installed on the server (pip install ultralytics).", "err");
      else {                       // load SAM in the background so the first click / E isn't slow
        samHint("warming up SAM…");
        const idle = () => { if ($("#samHint")?.textContent === "warming up SAM…") samHint("click ＋ · shift-click − · drag box"); };
        API.samWarmup({ model_name: $("#samModel").value }).then(idle, idle);
      }
      samReady = true;
    } catch (e) { err(e); }
  }
  function samHint(t) { const h = $("#samHint"); if (h) h.textContent = t; }
  function updateSamStrip(ed) {
    const has = ed.samPending.length > 0;
    if (!has) walk = null;
    const a = $("#samAccept"), d = $("#samDiscard");
    if (a) { a.hidden = !has; d.hidden = !has && !ed.samPts.length && !ed.samBox; }
    if ($("#samFindAll")) { $("#samFindAll").hidden = !ed.samBox; $("#samConfWrap").hidden = !ed.samBox; }
    if (!has) samHint("click ＋ · shift-click − · drag box");
    renderLabelPick();
  }

  /* small class picker that pops up right next to a fresh SAM mask, or a
     freshly-drawn manual bbox/polygon (editor.pendingShape) — click a class
     to label + finish it in one step, no sidebar detour either way. */
  /* class-by-class walkthrough of a "find all" result: each match is highlighted in turn,
     you pick its class (click or 1–9) or delete it if it's wrong; Done keeps what's labeled. */
  function startWalk(fromProposals = false) {
    if (!editor.samPending.length) return;
    if (!p.classes.length) return toast("Add at least one class first.", "err");
    editor.samPending.forEach(r => { r.cls = null; r.cur = false; r.off = false; delete r.color; delete r.label; });
    walk = { i: 0, proposals: fromProposals };
    focusWalk(0);
  }
  function walkLabeled() { return editor.samPending.filter(r => r.cls); }
  function focusWalk(i) {
    const pend = editor.samPending;
    walk.i = Math.max(0, Math.min(pend.length - 1, i));
    pend.forEach((r, k) => { r.cur = k === walk.i; });
    samHint(`label box ${walk.i + 1}/${pend.length} — pick a class (1–9) · Del removes the box`);
    renderLabelPick();
    revealBox(pend[walk.i].bbox);
    editor.draw();
  }
  // pan (never zoom) so the whole box is on screen and not under the fixed class panel (bottom-right)
  function revealBox(b) {
    const cw = editor.cv.clientWidth, ch = editor.cv.clientHeight, v = editor.view, m = 30;
    const panel = $("#samLabelPick");
    const pl = cw - (panel ? panel.offsetWidth : 0) - 24, pt = ch - (panel ? panel.offsetHeight : 0) - 24;
    let [x0, y0] = editor.toScr(b.x, b.y), [x1, y1] = editor.toScr(b.x + b.w, b.y + b.h);
    let dx = 0, dy = 0;
    if (x0 < m) dx = m - x0; else if (x1 > cw - m) dx = Math.max(cw - m - x1, m - x0);
    if (y0 < m + 20) dy = m + 20 - y0; else if (y1 > ch - m) dy = Math.max(ch - m - y1, m + 20 - y0);
    x0 += dx; x1 += dx; y0 += dy; y1 += dy;
    if (x1 > pl && y1 > pt) {                       // overlaps the panel → slide left if room, else up
      if (x0 - (x1 - pl) - 10 >= m) dx -= x1 - pl + 10; else dy -= y1 - pt + 10;
    }
    if (dx || dy) { v.tx += dx; v.ty += dy; }
  }
  function walkNextUnlabeled(from) {
    const pend = editor.samPending, n = pend.length;
    for (let k = 1; k <= n; k++) { const j = (from + k) % n; if (!pend[j].cls) return j; }
    return -1;
  }
  function walkAssign(cid) {
    const r = editor.samPending[walk.i], c = p.classes.find(x => x.id === cid);
    if (!r || !c) return;
    r.cls = cid; r.color = c.color; r.label = c.name;
    const nx = walkNextUnlabeled(walk.i);
    if (nx < 0) return finishWalk();
    focusWalk(nx);
  }
  function walkDelete() {
    editor.samPending.splice(walk.i, 1);
    if (!editor.samPending.length) { walk = null; editor.clearSam(); return; }
    const nx = walkNextUnlabeled(walk.i - 1);
    if (nx < 0) return finishWalk();
    focusWalk(nx);
  }
  function finishWalk() {
    if (!walk) return;                      // already finished (the last class pick ends it)
    const done = walkLabeled(), fromProposals = walk.proposals;
    if (done.length) editor.checkpoint();
    for (const r of done) pushSamAnn(r, p.classes.find(c => c.id === r.cls));
    const dropped = editor.samPending.length - done.length;
    toast(`Added ${done.length} labeled ${p.task_type === "detect" ? "box(es)" : "polygon(s)"}` +
          (dropped ? ` · ${dropped} unlabeled left out` : ""), "ok");
    walk = null;
    editor.clearSam(false);
    markDirty(); renderAnnList(); editor.draw();
    if (fromProposals) afterProposalWalk();
  }
  function cancelWalk() {
    const n = walkLabeled().length;
    if (n && !confirm(`Discard ${n} labeled box(es)?`)) return;
    walk = null; editor.clearSam();
  }
  function renderWalkPanel(box) {
    const pend = editor.samPending, r = pend[walk.i];
    const b = r.bbox;
    box.className = "sam-label-pick walk";
    box.innerHTML = `
      <div class="sam-walk-head">Box ${walk.i + 1} / ${pend.length} · ${Math.round(r.score * 100)}% · ${walkLabeled().length} labeled</div>
      ${p.classes.map((c, i) => `<button class="sam-label-chip" data-id="${c.id}">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)}${i < 10 ? ` <span class="kbd">${(i + 1) % 10}</span>` : ""}</button>`).join("")}
      <div class="sam-walk-actions">
        <button class="btn small danger" id="walkDel" title="This box is wrong — erase it (Del / X)">🗑 Erase box</button>
        <button class="btn small" id="walkPrev" title="Previous (←)">←</button>
        <button class="btn small" id="walkNext" title="Skip to next (→)">Skip →</button>
        <button class="btn small primary" id="walkDone" title="Keep the labeled boxes and finish (Enter)">✓ Done</button>
        <button class="btn small ghost" id="walkCancel" title="Discard all (Esc)">✕</button>
      </div>`;
    $$(".sam-label-chip", box).forEach(b2 => b2.onclick = () => walkAssign(+b2.dataset.id));
    $("#walkDel").onclick = walkDelete;
    $("#walkPrev").onclick = () => focusWalk(walk.i - 1);
    $("#walkNext").onclick = () => focusWalk(walk.i + 1);
    $("#walkDone").onclick = finishWalk;
    $("#walkCancel").onclick = cancelWalk;
    // fixed spot (bottom-right of the canvas, see .sam-label-pick.walk) — always the same place, never over the box
    box.style.left = box.style.top = box.style.maxHeight = box.style.maxWidth = "";
    box.hidden = false;
    box.scrollTop = 0;
  }
  function walkKey(e) {
    if (walk && !editor.samPending.length) walk = null;      // image changed / cleared underneath us
    if (!walk || e.target.matches("input,textarea,select,[contenteditable]") || e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    let handled = true;
    if (/^[0-9]$/.test(k)) { const c = p.classes[k === "0" ? 9 : +k - 1]; if (c) walkAssign(c.id); }
    else if (k === "delete" || k === "backspace" || k === "x") walkDelete();
    else if (e.key === "ArrowRight" || e.key === "Tab" && !e.shiftKey) focusWalk(walk.i + 1);
    else if (e.key === "ArrowLeft" || e.key === "Tab" && e.shiftKey) focusWalk(walk.i - 1);
    else if (e.key === "Enter") finishWalk();
    else if (e.key === "Escape") cancelWalk();
    else handled = false;
    if (handled) { e.preventDefault(); e.stopPropagation(); }
  }
  window.addEventListener("keydown", walkKey, true);
  window.addEventListener("hashchange", function stopWalkKeys() {
    window.removeEventListener("keydown", walkKey, true);
    window.removeEventListener("hashchange", stopWalkKeys);
  });

  function renderLabelPick() {
    const box = $("#samLabelPick");
    if (!box) return;
    if (walk && editor.samPending.length) return renderWalkPanel(box);
    box.className = "sam-label-pick";
    const pending = editor.pendingShape, mask = editor.samPending[0];
    if (!p.classes.length || (!pending && !mask)) { box.hidden = true; return; }
    box.innerHTML = p.classes.map(c => `
      <button class="sam-label-chip" data-id="${c.id}">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)}</button>`).join("");
    if (pending) {
      $$(".sam-label-chip", box).forEach(b => b.onclick = () => { box.hidden = true; editor.assignPendingClass(+b.dataset.id); });
    } else {
      $$(".sam-label-chip", box).forEach(b => b.onclick = () => { box.hidden = true; acceptSam(+b.dataset.id); });
    }
    const [ix, iy] = pending ? pending.anchor : [mask.bbox.x + mask.bbox.w / 2, mask.bbox.y];
    const [sx, sy] = editor.toScr(ix, iy);
    box.hidden = false;
    // above the anchor if it fits, else below it; always inside the canvas (it used to hang off the top edge)
    const wrap = box.parentElement.getBoundingClientRect(), bw = box.offsetWidth, bh = box.offsetHeight;
    const below = sy - bh - 8 < 4;
    box.style.transform = "none";
    box.style.left = `${Math.min(Math.max(4, sx - bw / 2), Math.max(4, wrap.width - bw - 4))}px`;
    box.style.top = `${below ? Math.min(sy + 12, Math.max(4, wrap.height - bh - 4)) : sy - bh - 8}px`;
  }
  let samAgain = false;
  async function runSamPrompt(ed) {
    if (samBusy) { samAgain = true; return; }   // re-run with every click once the current answer is in
    const prompt = ed.samBox
      ? { type: "box", box: [ed.samBox.x0, ed.samBox.y0, ed.samBox.x1, ed.samBox.y1] }
      : { type: "point", points: ed.samPts.map(q => [q[0], q[1]]), labels: ed.samPts.map(q => q[2]) };
    await callSam(prompt);
  }
  async function findAllLikeThis() {
    const b = editor.samBox;
    if (!b || samBusy) return toast("Draw a box around one example first.", "err");
    await callSam({ type: "exemplar", box: [b.x0, b.y0, b.x1, b.y1] },
                  { conf: Math.min(0.95, Math.max(0.05, (+$("#samConf").value || 25) / 100)) });
  }
  $("#samFindAll") && ($("#samFindAll").onclick = () => findAllLikeThis());
  async function callSam(prompt, extra = {}) {
    const im = editingImage;
    const exemplar = prompt.type === "exemplar";
    samBusy = true; samHint(exemplar ? "searching for similar objects…" : "segmenting…");
    try {
      const r = await API.samPredict(p.id, im.id,
        { model_name: $("#samModel").value || "sam3.pt",      // a click before the model list loaded
          prompt, simplify: +$("#samSimplify").value || 0.008, ...extra });
      if (im !== editingImage || S.editor !== editor) {    // the user went to another image meanwhile
        samBusy = false; samAgain = false; samHint(""); return;
      }
      let found = r.results || [], already = 0;
      if (exemplar) {                    // "find all like this": skip objects that already have a box
        const taken = editor.anns.filter(a => annBox(a));
        const same = (m, a) => {             // segment projects compare outlines, detect ones boxes
          const o = boxIou(m.bbox, annBox(a));
          return o > 0 && a.kind === "polygon" && m.polygon?.length ? polyIou(m.polygon, a.data.points) : o;
        };
        const fresh = found.filter(m => !taken.some(a => same(m, a) >= 0.7));
        already = found.length - fresh.length;
        found = fresh;
      }
      editor.samPending = found;
      const note = already ? ` · ${already} already labeled` : "";
      if (already && exemplar) toast(`${already} match(es) already have a box — left out.`, "ok");
      samHint(editor.samPending.length
        ? (exemplar ? `${editor.samPending.length} match(es)${note} — ctrl-click one to exclude, then Accept`
                    : `${editor.samPending.length} mask(s) — refine with more clicks, then Accept`)
        : already ? `every match is already labeled (${already})` : "no mask found — add clicks or adjust the box");
    } catch (e) { samHint(""); err(e); }
    samBusy = false;
    updateSamStrip(editor); editor.draw();
    if (samAgain && !exemplar) {                        // clicks / simplify changes made while it ran
      samAgain = false;
      if (editor.samPts.length || editor.samBox) return runSamPrompt(editor);
    }
    samAgain = false;
    if (exemplar && editor.samPending.length) startWalk();
  }
  $("#samAccept") && ($("#samAccept").onclick = () => acceptSam());
  $("#samDiscard") && ($("#samDiscard").onclick = () => editor.clearSam());
  function pushSamAnn(r, cls) {
    if (p.task_type === "detect")            // segmentation → detection format
      editor.anns.push({ class_id: cls.id, kind: "bbox", source: "model", origin: "sam",
        confidence: r.score, data: { ...r.bbox } });
    else                                     // instance segmentation format
      editor.anns.push({ class_id: cls.id, kind: "polygon", source: "model", origin: "sam",
        confidence: r.score, data: { points: r.polygon.map(q => [q[0], q[1]]) } });
  }
  function acceptSam(clsId) {
    if (walk) return finishWalk();
    const kept = editor.samPending.filter(r => !r.off);
    if (!kept.length) return;
    const cls = p.classes.find(c => c.id === (clsId ?? S.activeClassId));
    if (!cls) return toast("Pick a class first.", "err");
    editor.checkpoint();
    for (const r of kept) pushSamAnn(r, cls);
    toast(`Added ${kept.length} ${p.task_type === "detect" ? "box(es)" : "polygon(s)"} as “${cls.name}”.`, "ok");
    editor.clearSam(false);
    markDirty(); renderAnnList(); editor.draw();
  }

  if (hasScores) {                  // "Most uncertain first" — needs a ranking (Auto-label → Active learning)
    $("#edUncWrap").hidden = false;
    $("#edUnc").checked = uncOn;
    $("#edUnc").onchange = async e => {
      try { localStorage.setItem("yaap.uncertainFirst", e.target.checked ? "1" : "0"); } catch (_) {}
      await save();
      // on: start at the top of the ranking; off: stay on the image you're on
      S.pendingImageId = e.target.checked ? null : S.images[S.curImage]?.id ?? null;
      S.curImage = 0;
      route();
    };
  }
  $("#prevImg").onclick = () => go(S.curImage - 1);
  $("#nextImg").onclick = () => go(S.curImage + 1);
  window.onkeydown = e => {
    if (e.target.matches("input,textarea,[contenteditable]")) return;
    if (e.key === "ArrowLeft") go(S.curImage - 1);
    if (e.key === "ArrowRight") go(S.curImage + 1);
  };

  let dirty = false;
  // the image the editor is showing — save() writes here, not to whatever
  // S.images[S.curImage] points at by the time the debounced save fires
  let editingImage = null;
  let editGen = 0;            // bumped by every edit: a save only counts as done if nothing changed while it ran
  let saving = null;          // the save in flight — saves never overlap
  let serverIds = [];         // annotation ids the server holds for editingImage, as of our last load/save
  let baseline = new Map();   // id → that annotation as last loaded/saved (the base of a 3-way merge)
  const annKey = a => JSON.stringify([a.class_id, a.kind, a.data]);
  const toBody = a => ({ class_id: a.class_id, kind: a.kind, data: a.data, source: a.source,
                         confidence: a.confidence, origin: a.origin || "", uid: a.uid || null });
  function setBaseline(anns) {
    serverIds = anns.map(a => a.id);
    baseline = new Map(anns.map(a => [a.id, annKey(a)]));
  }
  function setSaveState(text, cls) {
    const st = $("#saveState");   // gone if the save finished after leaving the view
    if (st) { st.textContent = text; st.className = `savestate ${cls}`; }
  }
  function markDirty() {
    dirty = true; editGen++;
    setSaveState("unsaved", "dirty");
    clearTimeout(S.saveTimer);
    S.saveTimer = setTimeout(save, 700);
    renderMarkEmpty();   // drawing/deleting anything should reset the "empty" flag right away, not after the debounce
  }
  // → true once everything on screen is on the server; false if the server refused / is unreachable
  async function save() {
    for (let round = 0; round < 5; round++) {
      while (saving) await saving;
      if (!dirty) return true;
      clearTimeout(S.saveTimer);
      saving = doSave(editingImage, editGen).finally(() => { saving = null; });
      if (await saving === "failed") return false;
      // "stale": the user kept editing while it ran — loop and send the newer state right away
    }
    return !dirty;
  }
  async function doSave(im, gen, merged = false) {
    const sent = editor.anns.slice();
    let r;
    try {
      r = await API.saveAnnotations(p.id, im.id, sent.map(toBody), serverIds);
    } catch (e) {
      if (e.status === 409 && !merged && im === editingImage) {   // changed elsewhere: merge, then save again
        try { await mergeRemote(im); } catch (e2) { err(e2); setSaveState("unsaved", "dirty"); return "failed"; }
        return doSave(im, editGen, true);
      }
      err(e);
      setSaveState("not saved — retrying", "dirty");
      clearTimeout(S.saveTimer); S.saveTimer = setTimeout(save, 5000);    // keep trying in the background
      return "failed";
    }
    const saved = r && Array.isArray(r.annotations) ? r.annotations : null;
    if (saved && im === editingImage) {
      setBaseline(saved);
      // same order as sent; the server decides who an annotation belongs to (an edited prediction is yours)
      if (saved.length === sent.length) sent.forEach((a, i) => {
        const s = saved[i];
        a.id = s.id; a.uid = s.uid; a.source = s.source; a.confidence = s.confidence;
        a.source_model = s.source_model; a.source_agent = s.source_agent;
      });
    }
    if (r?.dropped_unknown_class) await classDeletedElsewhere(im, r.dropped_unknown_class);
    im.annotation_count = saved ? saved.length : sent.length;
    im.status = r?.status || (sent.length ? "labeled" : "new");
    if (gen !== editGen) return "stale";
    dirty = false; setSaveState("saved", "saved");
    return "saved";
  }
  // someone else wrote this image (a job's predictions, another tab): keep their new annotations, keep the
  // user's edits, and accept their deletions only for annotations the user hasn't touched
  async function mergeRemote(im) {
    const current = await API.annotations(p.id, im.id);
    const curIds = new Set(current.map(a => a.id));
    const localIds = new Set(editor.anns.map(a => a.id).filter(x => x != null));
    const kept = editor.anns.filter(a => !(a.id != null && baseline.has(a.id) && !curIds.has(a.id)
                                           && baseline.get(a.id) === annKey(a)));
    const added = current.filter(a => !baseline.has(a.id) && !localIds.has(a.id));
    editor.checkpoint();
    editor.anns = [...kept, ...added.map(a => ({ ...a }))];
    setBaseline(current);
    dirty = true; editGen++;
    editor.select(-1); editor.draw(); renderAnnList();
    toast(`This image was changed elsewhere (a job or another tab) — merged` +
          (added.length ? `, ${added.length} new annotation(s) kept` : "") + ".", "ok", 8000);
  }
  async function classDeletedElsewhere(im, n) {
    toast(`${n} annotation(s) of a class deleted elsewhere were dropped.`, "err", 8000);
    try { S.project = await API.project(p.id); p.classes = S.project.classes; } catch (_) { return; }
    if (im !== editingImage) return;
    const ok = new Set(p.classes.map(c => c.id));
    editor.anns = editor.anns.filter(a => ok.has(a.class_id));
    editor.draw(); renderSide();
  }
  // a freshly drawn box still waiting for its class: give it the active class instead of dropping it
  function labelPendingShape() {
    if (!editor.pendingShape) return true;
    const c = p.classes.find(x => x.id === S.activeClassId);
    if (!c) { toast("Pick a class for the new box first (Esc drops it).", "err"); return false; }
    editor.assignPendingClass(c.id);
    return true;
  }
  // closing the tab: send what's unsaved (keepalive outlives the page), and ask first when that may fail
  S.flushSave = () => {
    if (!dirty || !editingImage) return;
    const body = JSON.stringify({ annotations: editor.anns.map(toBody), expect_ids: serverIds });
    try {
      fetch(`/api/projects/${p.id}/images/${editingImage.id}/annotations`,
            { method: "PUT", headers: { "Content-Type": "application/json" }, body, keepalive: body.length < 60000 });
    } catch (_) {}
  };
  const beforeUnload = e => { if (dirty) { S.flushSave(); e.preventDefault(); e.returnValue = ""; } };
  window.addEventListener("beforeunload", beforeUnload);
  window.addEventListener("hashchange", function dropUnloadGuard() {
    window.removeEventListener("beforeunload", beforeUnload);
    window.removeEventListener("hashchange", dropUnloadGuard);
    if (S.flushSave && !document.querySelector("#edCanvas")) S.flushSave = null;
  });
  // leaving through the rail or a link: save first, and say so if that failed (it can't be undone then)
  S.beforeLeave = async () => {
    if (!(await save()))
      toast(`Your last changes to “${editingImage?.filename}” could not be saved.`, "err", 12000);
  };

  // Shared by the Exit button, the rail and running past the last image with Next: save whatever's pending, then
  // land on `where` (default: the project's Overview). No status change needed here — save() above already leaves a
  // finished image as "labeled", which puts it in "To review" (qcMatch). Sending it to "fix" here would be wrong:
  // that status is what the Reject button means.
  async function leaveAnnotator(where) {
    labelPendingShape();
    if (!(await save()) &&
        !confirm("Your latest changes to this image could not be saved (is the server running?). Leave anyway and lose them?"))
      return;
    S.beforeLeave = null;
    nav(typeof where === "string" ? where : "overview");   // the project's Overview, not the global projects list
  }
  S.onLeaveAnnotate = leaveAnnotator;
  $("#edExit").onclick = leaveAnnotator;

  async function go(i) {
    if (!labelPendingShape()) return;
    if (!(await save())) {      // never walk away from edits the server didn't take
      toast("Couldn't save this image — staying on it. YAAP keeps retrying; check that the server is running.", "err", 8000);
      return;
    }
    if (i < 0) return;
    if (i >= S.images.length) { await leaveAnnotator(); return; }
    S.curImage = i;
    await loadImage();
  }

  async function loadImage() {
    const im = editingImage = S.images[S.curImage];
    $("#edFn").textContent = im.filename;
    $("#imgPos").textContent = `${S.curImage + 1}/${S.images.length}`;
    const warnEl = $("#edAnnotatedWarn");
    if (warnEl) warnEl.hidden = !(warnIfAnnotated && im.status !== "new");
    let el, anns;
    try {
      [el, anns] = await Promise.all([
        new Promise((res, rej) => {
          const x = new Image(); x.onload = () => res(x);
          x.onerror = () => rej(new Error(`The browser can't display “${im.filename}” — re-upload it as JPEG or PNG.`));
          x.src = API.imageUrl(p.id, im.id);
        }),
        API.annotations(p.id, im.id),
      ]);
    } catch (e) { return err(e); }
    if (editingImage !== im) return;          // moved on while this one was loading
    setBaseline(anns); dirty = false;
    editor.load(el, anns, im.id);             // undo history is kept per image while the editor is open
    syncUndoButtons();
    $("#edHud").textContent = `${im.width}×${im.height}px`;
    renderApprove(); renderReject(); renderMarkEmpty();
    renderSide();
    renderProposalsBtn();
    if (im.proposal_count > 0 && !isCls) startProposalWalk();     // objects waiting for a class → ask right away
  }
  function renderProposalsBtn() {
    const b = $("#edProposals"), im = S.images[S.curImage];
    if (b && im) { b.hidden = !(im.proposal_count > 0); b.textContent = `⌖ Label found objects (${im.proposal_count})`; }
  }
  $("#edProposals") && ($("#edProposals").onclick = () => startProposalWalk());
  async function startProposalWalk() {
    const im = editingImage;
    let props = [];
    try { props = await API.proposals(p.id, im.id); } catch (e) { return err(e); }
    if (editingImage !== im || !props.length) return;
    editor.samPending = props.map(r => ({ polygon: r.polygon, bbox: r.bbox, score: r.score, label: "" }));
    startWalk(true);
  }
  // after a proposal walk: drop the leftover proposals and jump to the next image that still has some
  async function afterProposalWalk() {
    const im = editingImage;
    try { await API.clearProposals(p.id, im.id); } catch (e) { return err(e); }
    im.proposal_count = 0; renderProposalsBtn();
    const next = S.images.findIndex((x, i) => i > S.curImage && x.proposal_count > 0);
    if (next >= 0) await go(next);
    else toast("All found objects are labeled.", "ok");
  }

  function renderApprove() {
    const im = S.images[S.curImage];
    const btn = $("#edApprove"); if (!btn) return;
    btn.textContent = im.status === "approved" ? "✓ Approved" : "✓ Approve";
    btn.classList.toggle("primary", im.status === "approved");
  }
  const unflagged = () => editor.anns.length ? "labeled" : "new";   // clearing a flag
  $("#edApprove") && ($("#edApprove").onclick = async e => {
    const im = S.images[S.curImage], btn = e.currentTarget;
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      im.status = (await API.patchImage(p.id, im.id, { status: im.status === "approved" ? unflagged() : "approved" })).status;
      renderApprove(); renderReject(); renderMarkEmpty();
      toast(im.status === "approved" ? "Marked as approved." : "Approval cleared.", "ok");
    } catch (e2) { err(e2); }
    btn.disabled = false;
  });

  function renderReject() {
    const im = S.images[S.curImage];
    const btn = $("#edReject"); if (!btn) return;
    btn.textContent = im.status === "fix" ? "✕ Rejected" : "✕ Reject";
    btn.classList.toggle("danger", im.status === "fix");
  }
  $("#edReject") && ($("#edReject").onclick = async e => {
    const im = S.images[S.curImage], btn = e.currentTarget;
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      const next = im.status === "fix" ? unflagged() : "fix";
      im.status = (await API.patchImage(p.id, im.id, { status: next })).status;
      renderApprove(); renderReject(); renderMarkEmpty();
      toast(im.status === "fix" ? "Flagged for re-annotation." : "Rejection cleared.", "ok");
    } catch (e2) { err(e2); }
    btn.disabled = false;
  });

  function renderMarkEmpty() {
    const im = S.images[S.curImage];
    const btn = $("#edMarkEmpty"); if (!btn) return;
    // live anns count, not just im.status — the moment something is drawn it's
    // no longer empty, even before the debounced save confirms it server-side
    const isEmpty = im.status === "approved" && editor.anns.length === 0;
    btn.textContent = isEmpty ? "∅ Marked empty — undo" : "∅ Mark empty";
    btn.classList.toggle("primary", isEmpty);
  }
  $("#edMarkEmpty") && ($("#edMarkEmpty").onclick = async () => {
    const im = S.images[S.curImage];
    if (im.status === "approved" && editor.anns.length === 0) {
      try { await API.patchImage(p.id, im.id, { status: "new" }); }
      catch (e) { return err(e); }
      im.status = "new";
      renderApprove(); renderReject(); renderMarkEmpty();
      toast("Empty mark cleared.", "ok");
      return;
    }
    if (editor.anns.length &&
        !confirm(`This image has ${editor.anns.length} annotation(s). Clear them and mark it empty (no objects)?`)) return;
    clearTimeout(S.saveTimer);
    editor.checkpoint();
    editor.anns = [];
    editor.select(-1);
    editor.draw();
    try {
      while (saving) await saving;
      await API.saveAnnotations(p.id, im.id, []);
      await API.patchImage(p.id, im.id, { status: "approved" });
    } catch (e) { return err(e); }
    setBaseline([]); dirty = false; editGen++;
    const st = $("#saveState"); st.textContent = "saved"; st.className = "savestate saved";
    im.annotation_count = 0; im.status = "approved";
    renderApprove(); renderReject(); renderMarkEmpty(); renderAnnList();
    toast("Marked as empty — no objects to annotate.", "ok");
  });

  function renderSide() {
    if (isCls) return renderClsPanel();
    $("#edClasses").innerHTML = p.classes.map((c, i) => `
      <button class="ed-class ${c.id === S.activeClassId ? "active" : ""}" data-id="${c.id}">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)}
        <span class="key">${i < 10 ? (i + 1) % 10 : ""}</span>
      </button>`).join("");
    $$(".ed-class").forEach(b => b.onclick = () => {
      S.activeClassId = +b.dataset.id;
      if (editor.pendingShape) editor.assignPendingClass(S.activeClassId);     // labels the box waiting for a class
      else if (editor.sel >= 0 && editor.anns[editor.sel].class_id !== S.activeClassId) {
        editor.checkpoint(); editor.anns[editor.sel].class_id = S.activeClassId; markDirty(); editor.draw();
      }
      renderSide();
    });
    renderAnnList();
  }

  function markSelectedRow(i) {
    const host = $("#edAnns"); if (!host) return renderClsPanel();
    host.querySelector(".ed-ann.sel")?.classList.remove("sel");
    const row = host.querySelector(`.ed-ann[data-i="${i}"]`);
    if (row) { row.classList.add("sel"); row.scrollIntoView({ block: "nearest" }); }
  }
  function renderAnnList() {
    const host = $("#edAnns"); if (!host) return renderClsPanel();
    // one row per annotation; the class dropdown is only built for the row being relabeled
    // (900 rows × a <select> of every class made each rebuild take 0.1–0.2 s on dense images)
    const byId = new Map(p.classes.map(c => [c.id, c]));
    host.innerHTML = editor.anns.map((a, i) => {
      const c = byId.get(a.class_id) || {};
      return `<div class="ed-ann ${i === editor.sel ? "sel" : ""}" data-i="${i}">
        <span class="swatch" style="background:${c.color || "#888"}"></span>
        <button class="relabel" data-i="${i}" title="Change label">${esc(c.name || "?")} ▾</button>
        <span class="kind">${a.kind === "bbox" ? "box" : "poly"}</span>
        ${a.source === "model" ? `<span class="src-model" title="${esc(a.source_model || "")}">model ${Math.round(a.confidence * 100)}%</span>` : ""}
        ${a.source === "agent" ? `<span class="src-agent" title="${esc(a.source_model ? "first drawn by " + a.source_model : "")}">${esc(a.source_agent || "agent")}</span>` : ""}
        <button class="rm" title="Remove">✕</button></div>`;
    }).join("") || `<div class="empty" style="padding:16px;border:none">Draw with <span class="kbd">B</span>${p.task_type !== "detect" ? " or <span class='kbd'>P</span>" : ""}</div>`;
    host.onclick = e => {
      const row = e.target.closest(".ed-ann"); if (!row) return;
      const i = +row.dataset.i;
      if (e.target.matches(".rm")) {
        editor.checkpoint(); editor.anns.splice(i, 1); editor.select(-1); markDirty(); editor.draw(); renderAnnList(); return;
      }
      if (e.target.matches("button.relabel")) return openRelabel(e.target, i);
      if (e.target.matches("select")) return;           // handled by its own onchange
      editor.select(i);
      editor.draw();
    };
  }
  function openRelabel(btn, i) {
    const sel = document.createElement("select");
    sel.className = "relabel";
    sel.innerHTML = p.classes.map(cl =>
      `<option value="${cl.id}" ${cl.id === editor.anns[i]?.class_id ? "selected" : ""}>${esc(cl.name)}</option>`).join("");
    btn.replaceWith(sel);
    sel.focus();
    try { sel.showPicker(); } catch (_) {}
    sel.onchange = () => {
      editor.checkpoint();
      editor.anns[i].class_id = +sel.value;
      markDirty(); editor.draw(); renderAnnList();
    };
    sel.onblur = () => { if (sel.isConnected) renderAnnList(); };
  }

  function renderClsPanel() {
    const host = $("#clsPanel"); if (!host) return;
    const cur = editor.anns.find(a => a.kind === "classification");
    host.innerHTML = p.classes.map(c => `
      <button class="cls-big ${cur && cur.class_id === c.id ? "active" : ""}" data-id="${c.id}">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)}
        ${p.classes.indexOf(c) < 10 ? `<span class="kbd">${(p.classes.indexOf(c) + 1) % 10}</span>` : ""}</button>`).join("");
    $$(".cls-big", host).forEach(b => b.onclick = () => tagImage(+b.dataset.id));
  }
  // classification: one tag per image — a click or a key (1–9, 0) sets it, replacing the previous one
  function tagImage(classId) {
    const cur = editor.anns.find(a => a.kind === "classification");
    if (cur && cur.class_id === classId && cur.source === "manual") return;
    editor.checkpoint();
    editor.anns = [{ class_id: classId, kind: "classification", data: {}, source: "manual", confidence: 1 }];
    markDirty(); renderClsPanel();
  }

  await loadImage();
}

/* ── auto-label ───────────────────────────────────────────────────── */
async function viewAutolabel() {
  const seq = S.navSeq;
  const p = S.project;
  let models;
  try { models = await API.models(p.id, p.task_type); } catch (e) { return err(e); }
  if (seq !== S.navSeq) return;     // the user went to another view meanwhile
  const opts = [
    ...models.weights.map(w => `<option value="weight:${w.id}">★ ${esc(w.name)} (${w.source})</option>`),
    ...models.pretrained.map(m => `<option value="${m}">${m}</option>`),
    ...(models.rtdetr || []).map(m => `<option value="${m}">${m} (RT-DETR)</option>`),
    ...(models.rfdetr_available ? models.rfdetr : []).map(m => `<option value="${m}">${m} (RF-DETR)</option>`),
  ].join("");

  $("#stage").innerHTML = `<div class="stage-pad" style="max-width:860px">
    <h1 class="page">Auto-label</h1>
    <div class="row tab-bar" id="alTabs">
      <button class="btn small" data-tab="bootstrap">⚡ Bootstrap</button>
      <button class="btn small" data-tab="model">▶ Run a model</button>
      <button class="btn small" data-tab="sam">✦ SAM 3</button>
      <button class="btn small" data-tab="active">↕ Active learning</button>
      <button class="btn small" data-tab="weights">⬆ Weights</button>
      <button class="btn small tab-red" data-tab="agent" title="An AI agent may look at your pictures — they can leave this machine">🤖 Agent</button>
    </div>
    <div class="al-pane" data-pane="bootstrap">
    <h3 class="sect">Bootstrap — label a few, YAAP labels the rest</h3>
    <div class="card" id="bsCard">
      <p class="sub" style="margin-top:0">Label about 10 images by hand. Bootstrap trains a small model on them
        (about a minute on a GPU) and pre-labels every image nobody has labeled yet. Accept or reject its work in
        <b>Review</b>, then run another round — each round learns from everything you labeled or accepted.</p>
      <div class="bs-stats" id="bsStats">…</div>
      <details class="hp-details"><summary>Options</summary><div class="hp-body">
        <div class="grid2">
          <div><label class="fld">Base model</label><select class="input" id="bsModel"></select></div>
          <div><label class="fld">Epochs</label>
            <input class="input" id="bsEpochs" type="number" min="0" max="500" step="10" placeholder="auto"></div>
          <div><label class="fld" title="Training and labeling image size. Small objects (drone / aerial photos) need 1280 or more; classification works at 224.">Image size</label>
            <input class="input" id="bsImgsz" type="number" min="64" max="2048" step="32" placeholder="auto"></div>
          <div><label class="fld">Min confidence</label>
            <input class="input" id="bsConf" type="number" min="0.05" max="0.95" step="0.05" value="0.4"></div>
          <div><label class="fld" title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything.">Duplicate overlap (IoU)</label>
            <input class="input" id="bsOverlap" type="number" min="0.1" max="1" step="0.05" value="0.7"
              title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything."></div>
        </div>
        <label class="fld"><input type="checkbox" id="bsRefresh" checked> Also re-label images whose predictions
          nobody has reviewed yet (<i>auto</i>) with the new model</label>
        <label class="fld"><input type="checkbox" id="bsRejected" checked> Also re-label rejected images
          (<i>Needs fix</i>) with the new model — only boxes a model made are replaced</label>
        <label class="fld"><input type="checkbox" id="bsOther"> Also replace predictions made by SAM
          (<i>Find all</i>) or <i>Run a model</i> — off: a round only replaces its own earlier guesses
          (an early round is often worse than SAM)</label>
      </div></details>
      <div class="row" style="margin-top:14px;align-items:center;gap:10px">
        <button class="btn primary" id="bsGo" disabled>⚡ Bootstrap</button>
        <span class="chip" id="bsHint" hidden></span>
      </div>
      <div id="bsProgress"></div>
    </div>
    </div>
    <div class="al-pane" data-pane="model" hidden>
    <h3 class="sect">Run a model</h3>
    <p class="sub">Run a YOLO${(models.rtdetr || []).length ? ", RT-DETR" : ""}${models.rfdetr_available ? " or RF-DETR" : ""} model over your images and
      turn its predictions into editable annotations. Model output is marked
      <span style="color:var(--teal)">for review</span> so you can verify each image in the editor.
      ${!models.rfdetr_available && p.task_type === "detect" ? "RF-DETR is not installed (<span class='mono'>pip install rfdetr</span>)." : ""}</p>
    <div class="card">
      <label class="fld">Model — pretrained aliases download once, then run fully offline</label>
      <select class="input" id="alModel">${opts}</select>
      <div class="grid2">
        <div><label class="fld">Confidence threshold</label>
          <input class="input" id="alConf" type="number" min="0.05" max="0.95" step="0.05" value="0.4"></div>
        <div><label class="fld">Scope</label>
          <select class="input" id="alScope">
            <option value="all">All images</option>
            <option value="unannotated">Only images without annotations</option>
            <option value="rejected">Rejected images (needs re-annotation)</option>
          </select></div>
        <div><label class="fld" title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything.">Duplicate overlap (IoU)</label>
          <input class="input" id="alOverlap" type="number" min="0.1" max="1" step="0.05" value="0.7"
            title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything."></div>
      </div>
      <label class="fld"><input type="checkbox" id="alReplace"> Replace existing annotations on each image</label>
      <label class="fld" title="Off: only your project's classes are kept — predictions of any other class are dropped"><input type="checkbox" id="alCreate"> Also add new project classes for model classes I don't have (e.g. all 80 COCO classes)</label>
      <div class="row" style="margin-top:16px">
        <button class="btn primary" id="alGo">Run auto-label</button>
        <span class="chip mono" id="alStatus"></span>
      </div>
      <div id="alProgress"></div>
    </div>
    <div id="alPreview"></div>
    ${p.task_type === "classify" ? "" : `
    </div>
    <div class="al-pane" data-pane="sam" hidden>
    <h3 class="sect">Find all by concept — SAM 3</h3>
    <div class="card">
      <p class="sub" style="margin-top:0">Type what to look for (e.g. “USB port”) and SAM 3 finds every instance across
        your images. Results are saved as model predictions with their scores — check the least confident first in
        <b>Review</b>. (To find look-alikes of one specific object, use <span class="kbd">E</span> in the editor.)</p>
      <div class="row" id="faMode" style="margin-bottom:12px;gap:8px">
        <button class="btn small primary" data-mode="classes" title="SAM looks for each class by its name/phrase and labels matches automatically">By class</button>
        <button class="btn small ghost" data-mode="generic" title="SAM outlines every object without classes; you then give each one a class in the editor">Generic — outline everything, label later</button>
      </div>
      <div id="faGeneric" hidden>
        <label class="fld">Generic phrases — comma-separated nouns naming the kind of thing in your images
          (e.g. “car, truck, bus”; SAM 3 doesn't treat vehicles as an “object”)</label>
        <input class="input" id="faPhrases" value="${esc(p.classes.length ? p.classes.map(c => c.name).join(", ") : "component, part, object")}">
        <p class="sub" style="margin:6px 0 0">Nothing is labeled automatically: every outlined object waits as a proposal. Open the
          editor on those images and YAAP asks for each object's class, one by one.</p>
      </div>
      <div id="faByClass">
      <div class="row" style="justify-content:space-between;align-items:center;margin-bottom:6px">
        <label class="fld" style="margin:0">Classes to find — tick the ones you want, edit the phrase if the class name isn't descriptive</label>
        <button class="btn small ghost" id="faAll">All / none</button>
      </div>
      <div id="faRows">${p.classes.map(c => `
        <div class="fa-row" data-cid="${c.id}">
          <input type="checkbox" checked>
          <span class="swatch" style="background:${c.color}"></span>
          <span class="fa-name" title="${esc(c.name)}">${esc(c.name)}</span>
          <input class="input" value="${esc(c.name)}" placeholder="phrase to find">
        </div>`).join("")}</div>
      </div>
      <div class="grid2" style="margin-top:10px">
        <div><label class="fld">Min score</label>
          <input class="input" id="faConf" type="number" min="0.05" max="0.95" step="0.05" value="0.4"></div>
        <div><label class="fld">Scope</label>
          <select class="input" id="faScope"><option value="unannotated">Only images without annotations</option>
            <option value="all">All images</option></select></div>
        <div><label class="fld" title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything.">Duplicate overlap (IoU)</label>
          <input class="input" id="faOverlap" type="number" min="0.1" max="1" step="0.05" value="0.7"
            title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything."></div>
      </div>
      <div class="row" style="margin-top:16px">
        <button class="btn primary" id="faGo">⌖ Find in dataset</button>
        <span class="chip warn" id="faNoClass" hidden>Add a class first — or use Generic</span>
      </div>
    </div>`}
    </div>
    <div class="al-pane" data-pane="active" hidden>
    <h3 class="sect">Active learning — most informative images first</h3>
    <div class="card">
      <p class="sub" style="margin-top:0">Rank the images you haven't labeled by how unsure a model is about them, then switch
        on <b>“Most uncertain first”</b> in the editor so you label what helps the next training run most.
        Needs a model — train one first, or use a pretrained alias.</p>
      <div class="row" style="gap:10px"><button class="btn primary" id="rkGo">Rank unlabeled images</button>
        <span class="chip mono" id="rkState"></span></div>
    </div>
    </div>
    <div class="al-pane" data-pane="weights" hidden>
    <h3 class="sect">Bring your own weights</h3>
    <div class="card row">
      <input type="file" id="wtFile" accept=".pt" class="input" style="flex:1">
      <button class="btn" id="wtGo">Upload .pt</button>
    </div>
    </div>
    <div class="al-pane" data-pane="agent" hidden>
      <div class="card tab-red-card">
        <h3 class="sect" style="margin-top:0;color:var(--red)">🤖 An AI agent runs this — pictures may leave your machine</h3>
        <p class="sub" style="margin-bottom:12px">An agent (Claude Code or another MCP client) can label, check and route images
          for you: it plans and checks, YAAP executes and records every change, <b>you approve</b>. With a hosted agent,
          every picture it asks to look at is sent to its model provider. Everything else in YAAP stays local, so this
          is marked like Colab training. Limit what it may see under <a href="#/p/${p.id}/classes">Classes → Agents</a>
          (full images, object crops only, or nothing).</p>
        <div id="alAgentNext" class="sub" style="margin:0 0 12px">Loading where this project stands…</div>
        <label class="fld" style="margin-top:0">Connect it (once)</label>
        <pre class="logbox" style="max-height:none">YAAP_MCP=1 docker compose up -d --build
claude mcp add --transport http yaap http://127.0.0.1:8811/mcp</pre>
        <label class="fld">Then, in Claude Code</label>
        <pre class="logbox" style="max-height:none">/mcp__yaap__auto_annotate ${p.id}          next step of the automatic workflow
/mcp__yaap__annotate_dataset ${p.id}       label a project and triage the result
/mcp__yaap__review_flagged ${p.id}         go through the flagged images</pre>
        <div class="row" style="gap:10px;margin-top:12px">
          <a class="btn small" href="#/p/${p.id}/activity">☰ Jobs and activity</a>
          <a class="btn small" href="#/p/${p.id}/review">✓ Review what it did</a>
        </div>
      </div>
    </div></div>`;

  function setAlTab(tab) {
    S.alTab = tab;
    $$("#alTabs [data-tab]").forEach(b => {
      const on = b.dataset.tab === tab;
      b.classList.toggle("primary", on);
      b.classList.toggle("ghost", !on);
    });
    $$(".al-pane").forEach(el => { el.hidden = el.dataset.pane !== tab; });
    if (tab === "agent") loadAgentNext();
  }
  async function loadAgentNext() {
    try {
      const c = await API.coverage(p.id);
      const who = { agent: "the agent", person: "you", nobody: "nobody" }[c.who] || "";
      $("#alAgentNext").innerHTML = `<b>Next step${who ? ` (${who})` : ""}:</b> ${esc(c.next_step)}`;
    } catch (_) { $("#alAgentNext").textContent = ""; }
  }
  $$("#alTabs [data-tab]").forEach(b => b.onclick = () => setAlTab(b.dataset.tab));
  setAlTab(["bootstrap", "model", "sam", "active", "weights", "agent"].includes(S.alTab) ? S.alTab : "bootstrap");

  $("#alGo").onclick = async () => {
    const btn = $("#alGo"); btn.disabled = true;
    $("#alStatus").textContent = "starting… (first run may download weights)";
    $("#alPreview").innerHTML = "";
    try {
      const imgs = await API.images(p.id), scope = $("#alScope").value;
      const ids = scope === "unannotated" ? imgs.filter(i => !i.annotation_count).map(i => i.id)
        : scope === "rejected" ? imgs.filter(i => i.status === "fix").map(i => i.id) : [];
      if (scope !== "all" && !ids.length) {          // an empty list would mean "all images"
        $("#alStatus").textContent = ""; btn.disabled = false;
        return toast(scope === "rejected" ? "No rejected images." : "Every image already has annotations.");
      }
      const job = await API.autolabel(p.id, {
        model_name: $("#alModel").value, conf: +$("#alConf").value, image_ids: ids,
        replace_existing: $("#alReplace").checked, create_missing_classes: $("#alCreate").checked,
        max_overlap: +$("#alOverlap").value || 0.7,
      });
      $("#alStatus").textContent = "";
      watchAutolabelJob(p, job.id);
    } catch (e) { $("#alStatus").textContent = ""; btn.disabled = false; err(e); }
  };
  // rejected images still hold the boxes that were rejected — the new ones should replace them
  $("#alScope").onchange = () => { if ($("#alScope").value === "rejected") $("#alReplace").checked = true; };
  $("#faAll") && ($("#faAll").onclick = () => {
    const boxes = $$("#faRows input[type=checkbox]");
    const on = boxes.some(b => !b.checked);
    boxes.forEach(b => { b.checked = on; });
  });
  let faMode = "classes";
  function setFaMode(mode) {
    faMode = mode;
    $$("#faMode [data-mode]").forEach(x => {
      x.classList.toggle("primary", x.dataset.mode === mode); x.classList.toggle("ghost", x.dataset.mode !== mode);
    });
    $("#faByClass").hidden = mode !== "classes";
    $("#faGeneric").hidden = mode !== "generic";
    const blocked = mode === "classes" && !p.classes.length;     // generic mode needs no classes
    $("#faGo").disabled = blocked;
    $("#faNoClass").hidden = !blocked;
  }
  if ($("#faMode")) {
    $$("#faMode [data-mode]").forEach(b => b.onclick = () => setFaMode(b.dataset.mode));
    setFaMode(p.classes.length ? "classes" : "generic");          // no classes yet: outline everything
  }
  $("#faGo") && ($("#faGo").onclick = async () => {
    const body = { mode: faMode, conf: +$("#faConf").value, only_unannotated: $("#faScope").value === "unannotated",
                   max_overlap: +$("#faOverlap").value || 0.7 };
    if (faMode === "generic") {
      body.phrases = $("#faPhrases").value.split(",").map(s => s.trim()).filter(Boolean);
      if (!body.phrases.length) return toast("Give at least one phrase.", "err");
    } else {
      body.targets = $$("#faRows .fa-row").filter(r => $("input[type=checkbox]", r).checked)
        .map(r => ({ class_id: +r.dataset.cid, text: $("input.input", r).value.trim() }));
      if (!body.targets.length) return toast("Tick at least one class.", "err");
      if (body.targets.some(t => !t.text)) return toast("Every ticked class needs a phrase.", "err");
    }
    const btn = $("#faGo"); btn.disabled = true; $("#alGo").disabled = true;
    $("#alPreview").innerHTML = "";
    try {
      const job = await API.samFindAll(p.id, body);
      watchAutolabelJob(p, job.id, faMode === "generic" ? "generic" : "find", btn);
    } catch (e) { btn.disabled = false; $("#alGo").disabled = false; err(e); }
  });
  async function refreshRankState() {
    try {
      const s = await API.alState(p.id);
      $("#rkState").textContent = s.scored
        ? `${s.scored} image(s) ranked · ${s.model_name} · ${new Date(s.scored_at + "Z").toLocaleString()}` : "not ranked yet";
    } catch (_) {}
  }
  refreshRankState();
  $("#rkGo").onclick = async () => {
    const btn = $("#rkGo"); btn.disabled = true; $("#alGo").disabled = true;
    $("#alPreview").innerHTML = "";
    try {
      const job = await API.alScore(p.id, { model_name: $("#alModel").value });
      watchAutolabelJob(p, job.id, "score", btn, refreshRankState);
    } catch (e) { btn.disabled = false; $("#alGo").disabled = false; err(e); }
  };
  $("#wtGo").onclick = async () => {
    const f = $("#wtFile").files[0];
    if (!f) return;
    try { await API.uploadWeight(f, p.task_type, p.id); toast("Weights uploaded.", "ok"); viewAutolabel(); }
    catch (e) { err(e); }
  };
  enableFrameViewer($("#alPreview"));

  /* Bootstrap: train on the labeled images → label the rest → review → next round */
  const bsCard = $("#bsCard");
  const bsActive = r => !!r && (r.status === "training" || r.status === "labeling");
  let bs = null, bsGen = 0;
  async function loadBootstrap() {
    try { bs = await API.bootstrapState(p.id); } catch (e) { $("#bsStats").textContent = e.message; return; }
    if (!document.body.contains(bsCard)) return;
    if (!$("#bsModel").options.length)
      $("#bsModel").innerHTML = bs.models.map(m => `<option ${m === bs.default_model ? "selected" : ""}>${m}</option>`).join("");
    $("#bsEpochs").placeholder = `auto (${bs.auto_epochs})`;
    $("#bsImgsz").placeholder = `auto (${bs.default_imgsz || 640})`;
    renderBsState();
    if (bs.last) renderBsRun(bs.last);
    if (bsActive(bs.last)) pollBootstrap(bs.last.id);
  }
  function renderBsState() {
    const refresh = $("#bsRefresh").checked, rejected = $("#bsRejected").checked, last = bs.last;
    const other = $("#bsOther").checked;
    const targets = bs.new + (refresh ? bs.unreviewed + (other ? bs.other_unreviewed || 0 : 0) : 0) +
      (rejected ? bs.rejected + (other ? bs.other_rejected || 0 : 0) : 0);
    const otherN = (bs.other_unreviewed || 0) + (bs.other_rejected || 0);
    $("#bsStats").innerHTML = `
      <span><b>${bs.labeled}</b> labeled image${bs.labeled === 1 ? "" : "s"} to learn from${bs.background ? ` + ${bs.background} empty` : ""}</span>
      <span><b>${bs.new}</b> unlabeled</span>
      ${bs.unreviewed ? `<span><b>${bs.unreviewed}</b> with unreviewed predictions${refresh ? " — get the new model's" : " — kept"}</span>` : ""}
      ${bs.rejected ? `<span><b>${bs.rejected}</b> rejected${rejected ? " — get the new model's" : " — kept for you to fix"}</span>` : ""}
      ${otherN ? `<span><b>${otherN}</b> with predictions from SAM / Run a model${other && (refresh || rejected) ? " — get the new model's" : " — kept"}</span>` : ""}
      ${bs.new_since_last > 0 ? `<span class="ok">+${bs.new_since_last} labeled since the last round</span>` : ""}`;
    let hint = "", warn = false;
    if (bs.labeled < bs.min_labeled) { hint = `Label at least ${bs.min_labeled} images first`; warn = true; }
    else if (!targets) hint = "Nothing left to label";
    else if (bs.labeled < bs.recommended) { hint = `Works best with ${bs.recommended}+ labeled images`; warn = true; }
    else if (bs.few_examples?.length) {
      hint = (bs.task === "classify" ? "Classification needs ~20+ labeled images per class — few: " : "Few examples of: ") +
        bs.few_examples.map(c => `${c.name} (${c.count})`).join(", ") +
        " — label a few more, or the model will confuse them";
      warn = true;
    }
    else if (last && last.status === "done" && last.to_review > 0 && !bs.new_since_last)
      hint = `Review round ${last.round} first — what you accept trains the next round`;
    $("#bsHint").hidden = !hint;
    $("#bsHint").textContent = hint;
    $("#bsHint").className = warn ? "chip warn" : "chip";
    $("#bsGo").disabled = bsActive(last) || bs.labeled < bs.min_labeled || !targets;
    $("#bsGo").textContent = bs.next_round > 1 ? `⚡ Run round ${bs.next_round}` : "⚡ Bootstrap";
  }
  // built once per run + status; polls only update the moving parts, so the log can be
  // scrolled and the Stop button doesn't get swapped out under the pointer
  function renderBsRun(r) {
    const host = $("#bsProgress"), active = bsActive(r), al = r.autolabel;
    const pct = r.status === "training" ? r.epoch / Math.max(1, r.epochs)
      : al ? al.processed / Math.max(1, al.total) : 0;
    const msg = r.status === "failed" ? r.error : r.message;
    const key = `${r.id}:${r.status}:${!!(al && al.log)}`;
    if (host.dataset.key === key) {
      $(".bs-msg", host).textContent = msg;
      const bar = $(".bs-bar i", host); if (bar) bar.style.width = `${Math.round(pct * 100)}%`;
      const lb = $(".logbox", host);
      if (lb && al) {
        const follow = lb.scrollHeight - lb.scrollTop - lb.clientHeight < 30;
        if (lb.textContent !== al.log) { lb.textContent = al.log; if (follow) lb.scrollTop = lb.scrollHeight; }
      }
      return;
    }
    host.dataset.key = key;
    const phase = { training: "step 1/2 · training", labeling: "step 2/2 · labeling" }[r.status] || r.status;
    host.innerHTML = `
      <div class="row bs-head">
        <span class="pill ${active ? "running" : r.status}">round ${r.round} · ${phase}</span>
        <span class="mono bs-msg ${r.status === "failed" ? "wrap" : ""}" title="${esc(msg)}">${esc(msg)}</span>
        ${active ? `<button class="btn small danger" id="bsStop">Stop</button>` : ""}
      </div>
      ${active ? `<span class="hl-bar bs-bar"><i style="width:${Math.round(pct * 100)}%"></i></span>` : ""}
      ${r.status === "training" ? `<p class="sub bs-note">${esc(r.model_arch)} on ${r.train_images} labeled image(s) ·
        full log under Train → job #${r.train_job_id}</p>` : ""}
      ${al && al.log ? (active ? `<div class="logbox">${esc(al.log)}</div>`
        : `<details class="bs-log"><summary>Labeling log</summary><div class="logbox">${esc(al.log)}</div></details>`) : ""}
      ${r.status === "done" && r.to_review ? `
        <div class="row" style="margin-top:12px;align-items:center;gap:12px">
          <button class="btn primary" id="bsReview">Review round ${r.round} → <span class="mono">${r.to_review}</span></button>
          <span class="sub" style="margin:0">Accept (<span class="kbd">A</span>) what's right, reject
            (<span class="kbd">R</span>) what's wrong — accepted images train the next round.</span>
        </div>` : ""}`;
    const lb = $(".logbox", host);
    if (lb && active) lb.scrollTop = lb.scrollHeight;
    $("#bsStop") && ($("#bsStop").onclick = async () => {
      if (!confirm(`Stop bootstrap round ${r.round}? Images it already labeled keep their predictions.`)) return;
      try { renderBsRun(await API.stopBootstrap(p.id, r.id)); } catch (e) { err(e); }
      loadBootstrap();
    });
    $("#bsReview") && ($("#bsReview").onclick = () => {
      S.reviewOnly = r.labeled_image_ids;
      startQuickReview(null, "review");
    });
  }
  function pollBootstrap(bid) {
    const gen = ++bsGen;            // a newer poll (or leaving the page) ends this one
    let watched = false;
    const tick = async () => {
      if (gen !== bsGen || !document.body.contains(bsCard)) return;
      let r;
      try { r = await API.bootstrapRun(p.id, bid); } catch (_) { setTimeout(tick, 4000); return; }
      if (gen !== bsGen || !document.body.contains(bsCard)) return;
      if (bs) bs.last = r;
      renderBsRun(r);
      if (bsActive(r)) {
        if (!watched && bs) renderBsState();   // disable ⚡ while it runs
        watched = true; setTimeout(tick, 1500); return;
      }
      if (watched && r.status === "done") {
        toast(`Bootstrap round ${r.round}: ${r.message}`, "ok", 8000);
        refreshModelPicker();
      } else if (watched && r.status === "failed") toast(`Bootstrap round ${r.round} failed: ${r.error}`, "err");
      loadBootstrap();
    };
    tick();
  }
  async function refreshModelPicker() {        // the new "Bootstrap rN" weights for Run a model / Rank
    try {
      const m = await API.models(p.id, p.task_type), sel = $("#alModel"), keep = sel.value;
      const have = new Set([...sel.options].map(o => o.value));
      m.weights.filter(w => !have.has(`weight:${w.id}`)).reverse().forEach(w => {
        sel.insertAdjacentHTML("afterbegin", `<option value="weight:${w.id}">★ ${esc(w.name)} (${w.source})</option>`);
      });
      sel.value = keep;
    } catch (_) {}
  }
  $("#bsRefresh").onchange = $("#bsRejected").onchange = $("#bsOther").onchange = () => { if (bs) renderBsState(); };
  $("#bsGo").onclick = async () => {
    const btn = $("#bsGo");
    btn.disabled = true;
    try {
      const r = await API.bootstrap(p.id, {
        model_arch: $("#bsModel").value, epochs: +$("#bsEpochs").value || 0, imgsz: +$("#bsImgsz").value || 0,
        conf: +$("#bsConf").value || 0.4, refresh_unreviewed: $("#bsRefresh").checked,
        relabel_rejected: $("#bsRejected").checked, relabel_other_tools: $("#bsOther").checked,
        max_overlap: +$("#bsOverlap").value || 0.7,
      });
      toast(`Bootstrap round ${r.round} started — training on ${r.train_images} labeled image(s).`, "ok");
      if (bs) bs.last = r;
      renderBsRun(r);
      pollBootstrap(r.id);
    } catch (e) { btn.disabled = false; err(e); }
  };
  loadBootstrap();
}

function renderAlProgress(job) {
  $("#alProgress").innerHTML = `
    <div class="row" style="align-items:center;gap:10px;margin-top:14px">
      <span class="pill ${job.status}">${job.status}</span>
      <span class="mono" style="font-size:12px;color:var(--muted)">${job.processed}/${job.total} images
        · ${job.images_labeled} labeled · +${job.annotations_added} annotations${job.skipped.length ? ` · ${job.skipped.length} skipped` : ""}</span>
    </div>
    <div class="logbox">${esc(job.log || "starting…")}</div>`;
}

// kind: "label" (auto-label), "find" (SAM concept search) → both end in the preview grid;
// "score" (active-learning ranking) writes no annotations, so no grid.
async function watchAutolabelJob(p, jid, kind = "label", btn = null, onDone = null) {
  const done = () => { $("#alGo").disabled = false; if (btn) btn.disabled = false; if (onDone) onDone(); };
  const job = await API.autolabelJob(p.id, jid).catch(err);
  if (!$("#alProgress")) return;          // left the Auto-label page: stop polling
  if (!job) { done(); return; }
  renderAlProgress(job);
  if (job.status === "running") { setTimeout(() => watchAutolabelJob(p, jid, kind, btn, onDone), 1200); return; }

  done();
  if (job.status === "failed") { toast(`${kind === "score" ? "Ranking" : "Auto-label"} failed: ${job.error}`, "err"); return; }
  if (kind === "generic") {
    toast(`Outlined objects in ${job.images_labeled}/${job.total} images (${job.annotations_added} proposals).`, "ok", 8000);
    const noClasses = !p.classes.length;
    $("#alPreview").innerHTML = job.images_labeled
      ? `<div class="card" style="margin-top:16px"><p class="sub" style="margin-top:0">${job.annotations_added} object(s) outlined in
           ${job.images_labeled} image(s). They have no class yet — ${noClasses ? "add your classes, then " : ""}the editor
           walks through them and asks for each class.</p>
         <button class="btn primary" id="goLabel">${noClasses ? "Add classes →" : "Label the found objects →"}</button></div>`
      : `<p class="sub" style="margin-top:16px">Nothing found — try other phrases or a lower min score.</p>`;
    $("#goLabel") && ($("#goLabel").onclick = () => {
      if (noClasses) return nav("classes");
      S.annotateScope = "proposals"; nav("annotate");
    });
    return;
  }
  if (kind === "score") { toast(`Ranked ${job.images_labeled}/${job.total} images by uncertainty.`, "ok", 8000); return; }
  toast(`${kind === "find" ? "Found objects in" : "Labeled"} ${job.images_labeled}/${job.total} images · +${job.annotations_added} annotations`, "ok", 8000);
  await renderAlPreviewGrid(p, jid);
}

async function renderAlPreviewGrid(p, jid) {
  let data;
  try { data = await API.autolabelPreview(p.id, jid); } catch (e) { return err(e); }
  if (!data.images.length) {
    $("#alPreview").innerHTML = `<p class="sub" style="margin-top:16px">Nothing was labeled — try a lower confidence threshold.</p>`;
    return;
  }

  const card = im => {
    const shapes = annotationShapesSvg(im.annotations, p.classes, im.width);
    const approved = im.status === "ready";
    return `<div class="al-card ${approved ? "approved" : ""}" data-id="${im.id}">
      <div class="al-frame"><svg viewBox="0 0 ${im.width} ${im.height}" preserveAspectRatio="xMidYMid meet">
        <image href="${API.imageUrl(p.id, im.id)}" width="${im.width}" height="${im.height}"></image>
        ${shapes}
      </svg></div>
      <div class="al-meta">
        <span class="mono" title="${esc(im.filename)}">${esc(im.filename)}</span>
        <span class="mono">${im.annotations.length} obj</span>
      </div>
      <div class="row" style="padding:0 10px 10px">
        <button class="btn small ${approved ? "primary" : ""}" data-approve="${im.id}" ${approved ? "disabled" : ""}>
          ${approved ? "✓ Approved" : "✓ Approve → To review"}</button>
        <a class="btn small ghost" href="#/p/${p.id}/annotate" data-open="${im.id}">Open</a>
      </div>
    </div>`;
  };

  let page = Math.min(S.alPage || 0, pageCount(data.images.length) - 1);
  const draw = () => {
    S.alPage = page;
    $("#alPreview").innerHTML = `
      <div class="row" style="align-items:center;justify-content:space-between;margin-top:20px">
        <h3 class="sect" style="margin:0">Review auto-labeled images (${data.images.length})</h3>
        <button class="btn primary small" id="alApproveAll">✓ Approve all → To review</button>
      </div>
      <div id="alPagerTop"></div>
      <div class="al-grid">${pageSlice(data.images, page).map(card).join("")}</div>
      <div id="alPagerBot"></div>`;
    const gotoPage = n => { page = n; draw(); $("#alPreview").scrollIntoView(); };
    mountPager($("#alPagerTop"), data.images.length, page, gotoPage);
    mountPager($("#alPagerBot"), data.images.length, page, gotoPage);

    $$("[data-approve]", $("#alPreview")).forEach(btn => btn.onclick = async () => {
      const iid = +btn.dataset.approve;
      try { await API.patchImage(p.id, iid, { status: "ready" }); } catch (e) { return err(e); }
      const im = data.images.find(x => x.id === iid);
      if (im) im.status = "ready";
      btn.closest(".al-card").classList.add("approved");
      btn.textContent = "✓ Approved"; btn.classList.add("primary"); btn.disabled = true;
      toast("Approved — moved to the To review queue.", "ok");
    });

    $$("[data-open]", $("#alPreview")).forEach(a => a.onclick = () => { S.pendingImageId = +a.dataset.open; });

    $("#alApproveAll").onclick = async () => {
      const pending = data.images.filter(im => im.status !== "ready");
      if (!pending.length) return toast("Everything here is already approved.", "");
      if (!confirm(`Approve all ${pending.length} remaining auto-labeled image(s)? They'll move to the To review queue.`)) return;
      try { await Promise.all(pending.map(im => API.patchImage(p.id, im.id, { status: "ready" }))); }
      catch (e) { return err(e); }
      pending.forEach(im => { im.status = "ready"; });
      await renderAlPreviewGrid(p, jid);
      toast(`Approved ${pending.length} image(s).`, "ok");
    };
  };
  draw();
}

/* ── generate (preprocess + augment + version) ────────────────────── */
const AUG_DEFS = [
  ["hflip", "Horizontal flip", "check"], ["vflip", "Vertical flip", "check"],
  ["rotate90", "Rotate 90°", "check"], ["rotate", "Rotate ±deg", "range", 0, 45, 1],
  ["shear", "Shear ±deg", "range", 0, 25, 1],
  ["brightness", "Brightness", "range", 0, 0.6, 0.05], ["contrast", "Contrast", "range", 0, 0.6, 0.05],
  ["hue", "Hue shift", "range", 0, 0.3, 0.02], ["saturation", "Saturation", "range", 0, 0.6, 0.05],
  ["blur", "Blur", "range", 0, 1, 0.1], ["noise", "Noise", "range", 0, 1, 0.1],
  ["cutout", "Cutout", "range", 0, 1, 0.1], ["clahe", "CLAHE", "check"], ["gray_p", "Random grayscale", "check"],
];

async function viewGenerate() {
  const p = S.project;
  $("#stage").innerHTML = `<div class="stage-pad" style="max-width:760px">
    ${groupTabs(DATASET_TABS, "generate")}
    <h1 class="page">Generate dataset version</h1>
    <p class="sub">Creates a frozen, ultralytics-ready snapshot: split into train/val/test,
      preprocessed, augmented (train split only — val/test always stay clean) and packaged
      with a <span class="mono">data.yaml</span> — ready for <span class="mono">yolo train</span>.</p>

    <div class="card">
      <label class="fld" style="margin-top:0"><input type="checkbox" id="genApproved" checked>
        Only include <span style="color:var(--blue)">approved</span> images — verify annotations in
        the Review tab first</label>
      ${p.task_type === "classify" ? "" : `
      <h3 class="sect">Export format</h3>
      <select class="input" id="genFormat" style="max-width:360px">
        <option value="yolo">YOLO — data.yaml + txt labels, for YOLO / RT-DETR via ultralytics</option>
        <option value="coco">YOLO + COCO — adds _annotations.coco.json per split, for RF-DETR / HuggingFace / detectron2 (still trainable in-platform)</option>
      </select>`}
      <h3 class="sect">Split</h3>
      <div class="row">
        <div style="flex:1"><label class="fld">Train %</label><input class="input" id="spTrain" type="number" value="70" min="0" max="100"></div>
        <div style="flex:1"><label class="fld">Valid %</label><input class="input" id="spVal" type="number" value="20" min="0" max="100"></div>
        <div style="flex:1"><label class="fld">Test %</label><input class="input" id="spTest" type="number" value="10" min="0" max="100"></div>
      </div>
      <div id="pinNote" class="sub" style="margin:8px 0 0" hidden></div>
      <h3 class="sect">Preprocess</h3>
      <div class="row">
        <div style="flex:1"><label class="fld">Resize (px, 0 = keep)</label><input class="input" id="ppSize" type="number" value="640"></div>
        <div style="flex:1"><label class="fld">Fit mode</label>
          <select class="input" id="ppMode"><option value="stretch">Stretch</option><option value="letterbox">Letterbox (pad)</option></select></div>
        <div style="flex:1"><label class="fld">Grayscale</label><select class="input" id="ppGray"><option value="">No</option><option value="1">Yes</option></select></div>
      </div>
      <h3 class="sect">Augmentation — applied to the train split</h3>
      <div class="row"><label class="fld" style="margin:0">Outputs per training image</label>
        <input class="input" id="augMult" type="number" value="3" min="1" max="10" style="width:80px"></div>
      <div id="augOps" style="margin-top:8px">
        ${AUG_DEFS.map(d => d[2] === "check"
          ? `<div class="aug-op"><span>${d[1]}</span><span></span><input type="checkbox" data-op="${d[0]}"></div>`
          : `<div class="aug-op"><span>${d[1]}</span>
               <input type="range" data-op="${d[0]}" min="${d[3]}" max="${d[4]}" step="${d[5]}" value="0">
               <span class="val">0</span></div>`).join("")}
      </div>
      <div class="row" style="margin-top:14px">
        <select class="input" id="pvImage" style="max-width:280px"></select>
        <button class="btn" id="pvGo">Preview augmentations</button>
      </div>
      <img id="augPreview" alt="augmentation preview">

      <label class="fld" style="margin-top:20px"><input type="checkbox" id="showSnippet">
        Show a matching <span class="mono">model.train()</span> snippet with ultralytics'
        built-in augmentation disabled for whatever's enabled above — avoids double-augmenting</label>
      <div id="snippetBox" style="display:none">
        <div class="row" style="justify-content:flex-end;margin-bottom:6px">
          <button class="btn small" id="snippetCopy">Copy</button>
        </div>
        <pre class="logbox" id="snippetText" style="max-height:none"></pre>
      </div>

      <div class="row" style="margin-top:20px">
        <input class="input" id="verName" placeholder="Version name (optional)" style="max-width:220px">
        <button class="btn primary" id="verGo">⚙ Generate version</button>
      </div>
    </div></div>`;

  // Images pinned to a split (an imported train/ valid/ test/ folder) keep it — the ratios only split the
  // rest. An export with only train/ would otherwise give a version without val/test, silently.
  async function renderPins() {
    let ims = [];
    try { ims = await API.images(p.id); } catch (_) { return; }
    const pins = { train: 0, val: 0, test: 0 };
    ims.forEach(im => { if (im.split in pins) pins[im.split]++; });
    const n = pins.train + pins.val + pins.test, note = $("#pinNote");
    if (!note) return;
    note.hidden = !n;
    if (!n) return;
    note.innerHTML = `⚠ ${n} of ${ims.length} image(s) keep the split they were imported with
      (train ${pins.train} · val ${pins.val} · test ${pins.test}) — these % only split the other ${ims.length - n}.
      <button class="btn small ghost" id="pinClear">Re-split everything</button>`;
    $("#pinClear").onclick = async () => {
      if (!confirm(`Forget the imported split of ${n} image(s), so the % above apply to all images?`)) return;
      try { await API.clearSplits(p.id); toast("Imported splits cleared.", "ok"); renderPins(); } catch (e) { err(e); }
    };
  }
  renderPins();

  // Split %s always add up to 100: editing one rebalances the other two,
  // keeping their ratio to each other.
  const spIds = ["#spTrain", "#spVal", "#spTest"];
  spIds.forEach(id => $(id).onchange = () => {
    const el = $(id);
    const v = Math.max(0, Math.min(100, Math.round(+el.value || 0)));
    el.value = v;
    const [a, b] = spIds.filter(o => o !== id).map(o => $(o));
    const rest = 100 - v, oa = +a.value || 0, ob = +b.value || 0;
    const na = oa + ob ? Math.round(rest * oa / (oa + ob)) : Math.round(rest / 2);
    a.value = na;
    b.value = rest - na;
  });

  $$("#augOps input[type=range]").forEach(r =>
    r.oninput = () => { r.parentElement.querySelector(".val").textContent = r.value; renderSnippet(); });
  $$("#augOps input[type=checkbox]").forEach(c => c.onchange = renderSnippet);
  $("#ppSize").oninput = renderSnippet;
  $("#verName").oninput = renderSnippet;
  $("#showSnippet").onchange = renderSnippet;
  $("#snippetCopy").onclick = () => {
    navigator.clipboard.writeText($("#snippetText").textContent);
    toast("Snippet copied.", "ok");
  };

  try {
    S.images = await API.images(p.id);
    $("#pvImage").innerHTML = S.images.map(im => `<option value="${im.id}">${esc(im.filename)}</option>`).join("");
  } catch (e) { err(e); }

  const collectOps = () => {
    const ops = {};
    $$("#augOps [data-op]").forEach(el => {
      const v = el.type === "checkbox" ? el.checked : +el.value;
      if (v) ops[el.dataset.op] = v;
    });
    return ops;
  };

  function buildSnippet() {
    const ops = collectOps();
    const disableKeys = new Set();
    Object.keys(ops).forEach(k => (AUG_OVERLAP[k] || []).forEach(uk => disableKeys.add(uk)));
    const imgsz = +$("#ppSize").value || 640;
    const name = ($("#verName").value || "train").trim().replace(/\s+/g, "_") || "train";

    const lines = ["data=DATA_YAML", "epochs=100", "batch=8", "patience=6",
      `imgsz=${imgsz}`, 'project="runs"', `name="${name}"`];
    if (disableKeys.size) {
      lines.push("# ultralytics' built-in augmentation disabled — already applied by YAAP's Generate step");
      for (const k of disableKeys) lines.push(`${k}=${k === "auto_augment" ? "None" : 0}`);
    }
    const body = lines.map(l => l.startsWith("#") ? `    ${l}` : `    ${l},`).join("\n");
    return `from ultralytics import YOLO\n\n` +
      `DATA_YAML = "<copy the path shown for this version in the Versions tab>"\n\n` +
      `model = YOLO("yolo26s.pt")\nresults = model.train(\n${body}\n)`;
  }

  function renderSnippet() {
    const show = $("#showSnippet").checked;
    $("#snippetBox").style.display = show ? "block" : "none";
    if (show) $("#snippetText").textContent = buildSnippet();
  }

  $("#pvGo").onclick = async () => {
    if (!S.images.length) return toast("Upload images first.", "err");
    try {
      const url = await API.augPreview(p.id, { image_id: +$("#pvImage").value, ops: collectOps(), count: 4 });
      const img = $("#augPreview"); img.src = url; img.style.display = "block";
    } catch (e) { err(e); }
  };

  $("#verGo").onclick = async () => {
    try {
      await API.createVersion(p.id, {
        name: $("#verName").value,
        format: $("#genFormat")?.value || "yolo",
        splits: { train: +$("#spTrain").value, val: +$("#spVal").value, test: +$("#spTest").value },
        preprocess: { resize: +$("#ppSize").value, mode: $("#ppMode").value, grayscale: !!$("#ppGray").value },
        augment: { multiplier: +$("#augMult").value, ops: collectOps() },
        approved_only: $("#genApproved").checked,
      });
      toast("Version is building — check the Versions tab.", "ok");
      nav("versions");
    } catch (e) { err(e); }
  };
}

/* ── versions ─────────────────────────────────────────────────────── */
function healthHtml(h, task) {
  const bar = (n, max, color = "var(--teal)") =>
    `<span class="hl-bar"><i style="width:${max ? Math.round(100 * n / max) : 0}%;background:${color}"></i></span>`;
  const sc = h.score >= 80 ? "var(--teal)" : h.score >= 50 ? "var(--amber)" : "var(--red)";
  const imgTotal = h.total_images || 1;
  const splitRows = ["train", "val", "test"].map(s => `
    <div class="hl-row"><span>${s}</span>${bar(h.images[s], imgTotal)}
      <span class="mono">${h.images[s]} img · ${Math.round(100 * h.images[s] / imgTotal)}%${task === "classify" ? "" : ` · ${h.empty_images[s]} empty`}</span></div>`).join("");
  const maxCls = Math.max(1, ...h.classes.map(c => c.total));
  const clsRows = h.classes.map(c => `
    <div class="hl-row"><span title="${esc(c.name)}">${esc(c.name)}</span>
      <span class="hl-stack" style="width:${Math.round(100 * c.total / maxCls)}%">
        <i style="flex:${c.train};background:var(--teal)" title="train ${c.train}"></i>
        <i style="flex:${c.val};background:var(--amber)" title="val ${c.val}"></i>
        <i style="flex:${c.test};background:var(--blue)" title="test ${c.test}"></i></span>
      <span class="mono">${c.total} <span style="color:var(--muted)">(${c.train}/${c.val}/${c.test})</span></span></div>`).join("");
  const warn = h.warnings.map(w => `<div class="hl-warn ${w.level}">${w.level === "error" ? "✕" : w.level === "warn" ? "⚠" : "ℹ"} ${esc(w.msg)}</div>`).join("")
    || `<div class="hl-warn ok">✓ No issues found.</div>`;
  const maxH = Math.max(1, ...h.boxes_per_image.hist);
  const hist = h.boxes_per_image.hist.map((n, i) =>
    `<span class="hl-col" title="${i === 10 ? "10+" : i} per image: ${n} image(s)"><i style="height:${Math.round(100 * n / maxH)}%"></i><b>${i === 10 ? "10+" : i}</b></span>`).join("");
  const kv = o => Object.entries(o).map(([k, v]) => `${k} <b>${v}</b>`).join(" · ") || "—";
  return `<div class="health">
    <div class="hl-score" style="color:${sc}">${h.score}<small>/100 health</small></div>
    <div class="hl-warns">${warn}</div>
    <h3 class="sect">Splits</h3>${splitRows}
    <h3 class="sect">Labels per class <span class="sub" style="font-size:11px">(train / val / test)</span></h3>${clsRows || "—"}
    <p class="sub">${h.labels_total} label(s)${h.imbalance_ratio ? ` · imbalance ${h.imbalance_ratio}:1` : ""}</p>
    ${task === "classify" ? "" : `
    <h3 class="sect">Objects per image · mean ${h.boxes_per_image.mean}, max ${h.boxes_per_image.max}</h3>
    <div class="hl-hist">${hist}</div>
    <h3 class="sect">Object size &amp; shape</h3>
    <p class="sub">size: ${kv(h.box_size)}<br>shape: ${kv(h.aspect)}</p>`}
    <h3 class="sect">Duplicates</h3>
    <p class="sub">within a split <b>${h.duplicates.within_split}</b> · across splits (leakage) <b>${h.duplicates.cross_split}</b></p>
  </div>`;
}

async function viewVersions() {
  const p = S.project;
  $("#stage").innerHTML = `<div class="stage-pad" style="max-width:820px">
    ${groupTabs(DATASET_TABS, "versions")}
    <h1 class="page">Versions</h1>
    <p class="sub">Frozen datasets in ultralytics layout. Download the zip or train on it directly
      from the Train tab — the folder path inside <span class="mono">data/</span> is shown per version.</p>
    <div id="verList"></div></div>`;

  async function render() {
    let versions = [];
    try { versions = await API.versions(p.id); } catch (e) { return err(e); }
    $("#verList").innerHTML = versions.map(v => {
      const st = v.stats || {}, src = st.source_images || {}, total = st.source_images_total ?? 0;
      const pct = n => total ? Math.round((n / total) * 100) : 0;
      const meta = v.status === "ready"
        ? `${st.format === "coco" ? "YOLO+COCO" : "YOLO"} · ${total} image(s) · train ${src.train ?? 0} (${pct(src.train ?? 0)}%) · ` +
          `val ${src.val ?? 0} (${pct(src.val ?? 0)}%) · test ${src.test ?? 0} (${pct(src.test ?? 0)}%)` +
          (st.annotations != null ? ` · ${st.annotations} labels` : "") +
          (st.tiny_dropped ? ` · ${st.tiny_dropped} label(s) too small after the resize, left out` : "") : (st.error || "");
      const missing = [...(st.skipped || []), ...(st.bad_annotations || []).map(b => "broken label left out — " + b)];
      return `<div class="v-row">
        <span class="vname">${esc(v.name)}</span>
        <span class="pill ${v.status}">${v.status}</span>
        <span class="meta">${esc(meta)}</span>
        ${missing.length ? `<span class="pill failed" title="${esc(missing.slice(0, 20).join("\n"))}">⚠ ${(st.skipped || []).length} not exported · ${(st.bad_annotations || []).length} broken label(s)</span>` : ""}
        ${v.status === "ready" ? `<button class="btn small" data-health="${v.id}" title="Dataset health statistics">♥ Health</button>` : ""}
        ${v.status === "ready" ? `<a class="btn small" href="${API.versionZip(p.id, v.id)}">⬇ zip</a>` : ""}
        <button class="btn ghost small" data-del="${v.id}">✕</button>
      </div>`;
    }).join("") || `<div class="empty">No versions yet — use Generate.</div>`;
    $$("[data-del]").forEach(b => b.onclick = async () => {
      try { await API.deleteVersion(p.id, +b.dataset.del); render(); } catch (e) { err(e); }
    });
    $$("[data-health]").forEach(b => b.onclick = async () => {
      const v = versions.find(x => x.id === +b.dataset.health);
      b.disabled = true;
      try { openViewer(`Dataset health · ${v.name}`, healthHtml(await API.versionHealth(p.id, v.id), p.task_type),
                       { hint: "computed from the exported files" }); }
      catch (e) { err(e); }
      b.disabled = false;
    });
  }
  await render();
  S.verPoll = setInterval(render, 3000);
}

/* ── ultralytics train() hyperparameters + built-in augmentation ─────
   https://docs.ultralytics.com/modes/train/#train-settings
   https://docs.ultralytics.com/modes/train/#augmentation-settings
   Every row is opt-in — unchecked/"(default)" means the key is simply not
   sent, so ultralytics' own default applies. Types:
     num       — checkbox "override" + number input
     opt-select — checkbox "override" + a fixed choice of strings
     bool3     — a single tri-state select: (default) / On / Off           */
const TRAIN_HYPERPARAMS = [
  ["optimizer", "Optimizer", "opt-select", ["auto", "SGD", "Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSProp"]],
  ["lr0", "Initial LR (lr0)", "num", 0.01, 0, 1, 0.0001],
  ["lrf", "Final LR fraction (lrf)", "num", 0.01, 0, 1, 0.0001],
  ["momentum", "Momentum", "num", 0.937, 0, 1, 0.001],
  ["weight_decay", "Weight decay", "num", 0.0005, 0, 1, 0.0001],
  ["warmup_epochs", "Warmup epochs", "num", 3.0, 0, 20, 0.5],
  ["warmup_momentum", "Warmup momentum", "num", 0.8, 0, 1, 0.01],
  ["warmup_bias_lr", "Warmup bias LR", "num", 0.1, 0, 1, 0.01],
  ["box", "Box loss gain", "num", 7.5, 0, 20, 0.1],
  ["cls", "Class loss gain", "num", 0.5, 0, 20, 0.1],
  ["dfl", "DFL loss gain", "num", 1.5, 0, 20, 0.1],
  ["label_smoothing", "Label smoothing", "num", 0.0, 0, 1, 0.01],
  ["nbs", "Nominal batch size", "num", 64, 1, 256, 1],
  ["close_mosaic", "Close mosaic — last N epochs", "num", 10, 0, 100, 1],
  ["mask_ratio", "Mask downsample ratio (segment)", "num", 4, 1, 16, 1],
  ["dropout", "Dropout (classify)", "num", 0.0, 0, 1, 0.05],
  ["cos_lr", "Cosine LR schedule", "bool3"],
  ["overlap_mask", "Overlap masks (segment)", "bool3"],
  ["amp", "Automatic mixed precision", "bool3"],
  ["multi_scale", "Multi-scale training", "bool3"],
  ["val", "Validate during training", "bool3"],
];

// Maps a YAAP Generate-step augmentation op to the ultralytics train()
// kwarg(s) it overlaps with — used both to render this box and to build the
// "disable what YAAP already did" snippet in the Generate view.
const AUG_OVERLAP = {
  hflip: ["fliplr"], vflip: ["flipud"], rotate90: ["degrees"], rotate: ["degrees"],
  shear: ["shear"], brightness: ["hsv_v"], contrast: ["hsv_v"], hue: ["hsv_h"],
  saturation: ["hsv_s"], cutout: ["erasing"],
};

// Model families offered on the Google Colab tab — same ultralytics train()
// call shape either way, just a different Model subclass + pretrained alias.
const COLAB_MODELS = {
  yolo: { label: "YOLO", importClass: "YOLO", weights: "yolo26s.pt",
    guideUrl: "https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb",
    guideLabel: "Open Ultralytics' Colab notebook ↗" },
  rtdetr: { label: "RT-DETR", importClass: "RTDETR", weights: "rtdetr-l.pt",
    guideUrl: "https://docs.ultralytics.com/models/rtdetr",
    guideLabel: "Open Ultralytics' RT-DETR guide ↗" },
};

const TRAIN_AUG_DEFS = [
  ["hsv_h", "HSV — Hue", "num", 0.015, 0, 1, 0.001],
  ["hsv_s", "HSV — Saturation", "num", 0.7, 0, 1, 0.01],
  ["hsv_v", "HSV — Value", "num", 0.4, 0, 1, 0.01],
  ["degrees", "Rotation ± deg", "num", 0.0, 0, 180, 1],
  ["translate", "Translate", "num", 0.1, 0, 1, 0.01],
  ["scale", "Scale gain", "num", 0.5, 0, 1, 0.01],
  ["shear", "Shear ± deg", "num", 0.0, 0, 180, 1],
  ["perspective", "Perspective", "num", 0.0, 0, 0.001, 0.0001],
  ["flipud", "Flip up-down probability", "num", 0.0, 0, 1, 0.05],
  ["fliplr", "Flip left-right probability", "num", 0.5, 0, 1, 0.05],
  ["bgr", "BGR channel-swap probability", "num", 0.0, 0, 1, 0.05],
  ["mosaic", "Mosaic probability", "num", 1.0, 0, 1, 0.05],
  ["mixup", "MixUp probability", "num", 0.0, 0, 1, 0.05],
  ["cutmix", "CutMix probability", "num", 0.0, 0, 1, 0.05],
  ["copy_paste", "Copy-paste probability", "num", 0.0, 0, 1, 0.05],
  ["copy_paste_mode", "Copy-paste mode", "opt-select", ["flip", "mixup"]],
  ["auto_augment", "Auto augment (classify)", "opt-select", ["randaugment", "autoaugment", "augmix", "none"]],
  ["erasing", "Random erasing probability", "num", 0.4, 0, 1, 0.05],
  ["crop_fraction", "Crop fraction (classify)", "num", 1.0, 0.1, 1, 0.05],
];

function renderHpRow([key, label, type, ...rest]) {
  if (type === "bool3") {
    return `<div class="hp-op"><span>${label}</span>
      <select class="input" data-hp="${key}">
        <option value="">(default)</option><option value="1">On</option><option value="0">Off</option>
      </select></div>`;
  }
  if (type === "opt-select") {
    const [opts] = rest;
    return `<div class="hp-op"><label><input type="checkbox" data-hpov="${key}">${esc(label)}</label>
      <select class="input" data-hp="${key}" disabled>${opts.map(o => `<option value="${o}">${o}</option>`).join("")}</select></div>`;
  }
  const [def, min, max, step] = rest;
  return `<div class="hp-op"><label><input type="checkbox" data-hpov="${key}">${esc(label)}</label>
    <input class="input" type="number" data-hp="${key}" value="${def}" min="${min}" max="${max}" step="${step}" disabled></div>`;
}

function wireHpRows(host) {
  $$("[data-hpov]", host).forEach(cb => cb.onchange = () => {
    const inp = $(`[data-hp="${cb.dataset.hpov}"]`, host);
    inp.disabled = !cb.checked;
  });
}

function collectTrainExtra(host) {
  const extra = {};
  [...TRAIN_HYPERPARAMS, ...TRAIN_AUG_DEFS].forEach(([key, , type]) => {
    if (type === "bool3") {
      const sel = $(`[data-hp="${key}"]`, host);
      if (sel && sel.value !== "") extra[key] = sel.value === "1";
    } else {
      const cb = $(`[data-hpov="${key}"]`, host);
      if (cb && cb.checked) {
        const el = $(`[data-hp="${key}"]`, host);
        if (key === "auto_augment" && el.value === "none") extra[key] = null;
        else extra[key] = el.tagName === "SELECT" ? el.value : +el.value;
      }
    }
  });
  return extra;
}

/* ── train ────────────────────────────────────────────────────────── */
async function viewTrain() {
  const seq = S.navSeq;
  const p = S.project;
  let versions = [], models;
  try { [versions, models] = await Promise.all([API.versions(p.id), API.models(p.id, p.task_type)]); }
  catch (e) { return err(e); }
  if (seq !== S.navSeq) return;
  const ready = versions.filter(v => v.status === "ready");
  const verOpts = ready.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("")
    || `<option value="">No versions yet — use Generate</option>`;

  $("#stage").innerHTML = `<div class="stage-pad" style="max-width:820px">
    ${groupTabs(TRAIN_TABS, "train")}
    <h1 class="page">Train</h1>
    <p class="sub">Three ways to train a model from a generated version: locally through this app, on a
      remote GPU machine over SSH, or on Google's free GPUs via Colab.</p>

    <div class="row" style="margin-bottom:16px" id="trainTabs">
      <button class="btn small primary" data-tab="local">🖥 Local train</button>
      <button class="btn small ghost" data-tab="ssh"><span class="ico-white">🔌</span> SSH</button>
      <button class="btn small ghost" data-tab="colab">☁ Google Colab</button>
    </div>

    <div id="trainLocalPane">
      <div class="card">
        <div class="grid2">
          <div><label class="fld">Dataset version</label>
            <select class="input" id="trVer">${verOpts}</select></div>
          <div><label class="fld">Architecture / starting weights</label>
            <select class="input" id="trArch">
              ${models.pretrained.map(m => `<option ${m === "yolo11n.pt" ? "selected" : ""}>${m}</option>`).join("")}
              ${(models.rtdetr || []).map(m => `<option value="${m}">${m} (RT-DETR)</option>`).join("")}
              ${models.weights.map(w => `<option value="weight:${w.id}">★ ${esc(w.name)}</option>`).join("")}
            </select></div>
          <div><label class="fld">Epochs</label><input class="input" id="trEpochs" type="number" value="100"></div>
          <div><label class="fld">Image size</label><input class="input" id="trImgsz" type="number" value="640"></div>
          <div><label class="fld">Batch</label><input class="input" id="trBatch" type="number" value="16"></div>
          <div><label class="fld" title="Stop early if val loss hasn't improved for this many epochs. 0 disables early stopping.">Patience</label>
            <input class="input" id="trPatience" type="number" value="10" min="0"></div>
          <div><label class="fld">Device</label>
            <select class="input" id="trDevice"><option value="auto">auto (GPU if available)</option>
              <option value="cpu">cpu</option><option value="cuda:0">cuda:0</option></select></div>
        </div>

        <details class="hp-details" id="trHpDetails">
          <summary>Optional hyperparameters &amp; augmentations (ultralytics <span class="mono">train()</span> settings)</summary>
          <div class="hp-body">
            <p class="sub" style="margin:4px 0 12px">Everything here is opt-in — leave a row untouched and
              ultralytics uses its own default. If you already augmented this version in <b>Generate</b>,
              turn the matching rows below off to avoid double-augmenting.</p>
            <h3 class="sect" style="margin-top:0">Hyperparameters</h3>
            <div class="hp-grid">${TRAIN_HYPERPARAMS.map(renderHpRow).join("")}</div>
            <h3 class="sect">Built-in augmentation</h3>
            <div class="hp-grid">${TRAIN_AUG_DEFS.map(renderHpRow).join("")}</div>
          </div>
        </details>

        <div class="row" style="margin-top:16px">
          <button class="btn primary" id="trGo" ${ready.length ? "" : "disabled"}>▶ Start training</button>
          ${ready.length ? "" : `<span class="chip warn">Generate a dataset version first</span>`}
        </div>
      </div>
    </div>

    <div id="trainSshPane" hidden>
      <div class="card">
        <h3 class="sect" style="margin-top:0">🔌 Remote GPU over SSH</h3>
        <p class="sub" style="margin-bottom:6px">Trains on another machine; log, stop and results stay here.
          Key-based auth only (no passwords) — hosts from <span class="mono">~/.ssh/config</span> work too.</p>
        <details class="hp-details" id="sshHowto">
          <summary>First-time setup — remote computer, SSH key, test</summary>
          <div class="hp-body">
            <p class="sub" style="margin:4px 0 4px"><b>1. On the remote (GPU) computer</b> — SSH server, then a Python
              environment with PyTorch (CUDA) and ultralytics, and its IP address:</p>
            <pre class="logbox ssh-howto">sudo apt update
sudo apt install -y openssh-server rsync python3-venv
sudo systemctl enable --now ssh
python3 -m venv ~/yaap-env
~/yaap-env/bin/pip install -U pip
~/yaap-env/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
~/yaap-env/bin/pip install ultralytics
~/yaap-env/bin/python -c "import torch; print(torch.cuda.is_available())"   # must print True
hostname -I                                                                 # its IP address</pre>
            <p class="sub" style="margin:10px 0 4px"><b>2. On this computer</b> (the one running YAAP) — a key
              <i>without</i> a passphrase (YAAP can't type one), copied to the remote once (asks its password one last time):</p>
            <pre class="logbox ssh-howto">ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
ssh-copy-id -i ~/.ssh/id_ed25519.pub user@192.168.x.x
ssh -o BatchMode=yes user@192.168.x.x true && echo OK                       # must print OK, no password</pre>
            <p class="sub" style="margin:10px 0 0"><b>3. Here</b> — fill <i>Host</i> (the IP) and <i>User</i>, leave
              <i>Identity file</i> empty for <span class="mono">~/.ssh/id_ed25519</span>, then <b>Test connection</b>.
              YAAP reads your <span class="mono">~/.ssh</span> folder (read-only) and remembers the remote's host key itself.
              <i>Permission denied (publickey)</i> = the key wasn't copied, has a passphrase, or your user id isn't
              1000 (see docker-compose.yml). Jetson: install PyTorch from NVIDIA's JetPack wheels instead of the pip line.</p>
          </div>
        </details>
        <div class="grid2">
          <div><label class="fld">Host</label><input class="input" id="sshHost" placeholder="192.168.1.50 or ssh-config alias"></div>
          <div><label class="fld">User</label><input class="input" id="sshUser"></div>
          <div><label class="fld">Port</label><input class="input" id="sshPort" type="number" value="22"></div>
          <div><label class="fld">Identity file (optional)</label><input class="input" id="sshKey" placeholder="~/.ssh/id_ed25519"></div>
          <div><label class="fld">Remote python</label><input class="input" id="sshPython" placeholder="~/yaap-env/bin/python"></div>
          <div><label class="fld">Remote work dir</label><input class="input" id="sshWorkdir" placeholder="~/yaap_jobs"></div>
        </div>
        <label class="fld" style="display:flex;gap:8px;align-items:center"><input type="checkbox" id="sshCleanup">
          Delete remote job folder after download</label>
        <div class="row" style="margin-top:10px">
          <button class="btn small" id="sshTest">Test connection</button>
          <span class="mono" id="sshTestResult" style="font-size:12px"></span>
        </div>
        <h3 class="sect">Training options</h3>
        <div class="grid2">
          <div><label class="fld">Dataset version</label><select class="input" id="sshVer">${verOpts}</select></div>
          <div><label class="fld">Architecture / starting weights</label>
            <select class="input" id="sshArch">
              ${models.pretrained.map(m => `<option ${m === "yolo11n.pt" ? "selected" : ""}>${m}</option>`).join("")}
              ${(models.rtdetr || []).map(m => `<option value="${m}">${m} (RT-DETR)</option>`).join("")}
              ${models.weights.map(w => `<option value="weight:${w.id}">★ ${esc(w.name)}</option>`).join("")}
            </select></div>
          <div><label class="fld">Epochs</label><input class="input" id="sshEpochs" type="number" value="100"></div>
          <div><label class="fld">Image size</label><input class="input" id="sshImgsz" type="number" value="640"></div>
          <div><label class="fld">Batch</label><input class="input" id="sshBatch" type="number" value="16"></div>
          <div><label class="fld">Patience</label><input class="input" id="sshPatience" type="number" value="10" min="0"></div>
          <div><label class="fld">Device</label>
            <select class="input" id="sshDevice"><option value="auto">auto (GPU if available)</option>
              <option value="cpu">cpu</option><option value="cuda:0">cuda:0</option></select></div>
        </div>
        <details class="hp-details" id="sshHpDetails">
          <summary>Optional hyperparameters &amp; augmentations (ultralytics <span class="mono">train()</span> settings)</summary>
          <div class="hp-body">
            <p class="sub" style="margin:4px 0 12px">Everything here is opt-in — leave a row untouched and
              ultralytics uses its own default. If you already augmented this version in <b>Generate</b>,
              turn the matching rows below off to avoid double-augmenting.</p>
            <h3 class="sect" style="margin-top:0">Hyperparameters</h3>
            <div class="hp-grid">${TRAIN_HYPERPARAMS.map(renderHpRow).join("")}</div>
            <h3 class="sect">Built-in augmentation</h3>
            <div class="hp-grid">${TRAIN_AUG_DEFS.map(renderHpRow).join("")}</div>
          </div>
        </details>

        <div class="row" style="margin-top:16px">
          <button class="btn primary" id="sshGo" ${ready.length ? "" : "disabled"}>▶ Start training on SSH host</button>
          ${ready.length ? "" : `<span class="chip warn">Generate a dataset version first</span>`}
        </div>
      </div>
    </div>

    <div id="trainColabPane" hidden>
      <div class="card train-colab">
        <h3 class="sect" style="margin-top:0;color:var(--red)">☁ Not local — runs on Google's servers</h3>
        <p class="sub" style="margin-bottom:14px">This path uploads your dataset to Google Colab and trains
          on Google's GPU, not this machine. Everything else in YAAP stays local by design — this is the
          one deliberate exception, so it's marked clearly instead of blending in.</p>
        <label class="fld" style="margin-top:0">Model</label>
        <div class="row" id="colabModelToggle" style="margin-bottom:14px">
          ${Object.entries(COLAB_MODELS).map(([k, m]) => `
            <button class="btn small ${k === "yolo" ? "primary" : "ghost"}" data-fam="${k}">${m.label}</button>`).join("")}
        </div>
        <label class="fld" style="margin-top:0">Dataset version — download its zip from the Versions tab
          first, then upload/extract it in Colab</label>
        <select class="input" id="colabVer" style="max-width:320px">${verOpts}</select>
        <div class="row" style="justify-content:space-between;margin:16px 0 6px;flex-wrap:wrap;gap:8px">
          <span style="font-weight:600;color:var(--muted)">Notebook template</span>
          <div class="row">
            <a class="btn small" id="colabGuideLink" target="_blank" rel="noopener"></a>
            <button class="btn small" id="colabCopy">Copy</button>
          </div>
        </div>
        <pre class="logbox" id="colabSnippet" style="max-height:none"></pre>
        <p class="sub" style="margin-top:10px;margin-bottom:0">🚧 Placeholder, based on the guide linked
          above — swap it for your own notebook code whenever you're ready to share it.</p>
      </div>
    </div>

    <h3 class="sect">Jobs</h3>
      <div id="jobList"></div>
      <div class="joblog-head" id="jobLogHead">
        <span class="mono" style="font-size:11px;color:var(--muted)" id="jobLogTitle"></span>
        <button class="btn small" id="jobLogFull">⛶ Full screen</button>
      </div>
      <div class="logbox" id="jobLog" style="display:none"></div>
      <div class="row job-plots" id="jobPlots" style="display:none">
        <div style="flex:1;min-width:260px">
          <p class="sub" style="margin:12px 0 4px">Results <span class="plot-hint">· click to open full screen</span></p>
          <img id="jobPlotResults" alt="results.png" style="display:none">
        </div>
        <div style="flex:1;min-width:260px">
          <p class="sub" style="margin:12px 0 4px">Confusion matrix <span class="plot-hint">· click to open full screen</span></p>
          <img id="jobPlotConfusion" alt="confusion_matrix.png" style="display:none">
        </div>
      </div>
  </div>`;

  function setTrainTab(tab) {
    $$("#trainTabs [data-tab]").forEach(b => {
      const active = b.dataset.tab === tab;
      b.classList.toggle("primary", active);
      b.classList.toggle("ghost", !active);
    });
    $("#trainLocalPane").hidden = tab !== "local";
    $("#trainSshPane").hidden = tab !== "ssh";
    $("#trainColabPane").hidden = tab !== "colab";
  }
  $$("#trainTabs [data-tab]").forEach(b => b.onclick = () => setTrainTab(b.dataset.tab));

  let colabFamily = "yolo";
  function buildColabSnippet() {
    const fam = COLAB_MODELS[colabFamily];
    const v = ready.find(x => x.id === +$("#colabVer").value);
    const stem = (v ? v.name : "dataset").trim().replace(/\s+/g, "_") || "dataset";
    return `# Colab notebook template — see ${fam.guideUrl}
# 🚧 placeholder — replace with your own notebook code when ready.

!pip install ultralytics

from ultralytics import ${fam.importClass}

# Download this version's zip from YAAP's Versions tab, upload/extract it in
# Colab, then point this at the extracted data.yaml
DATA_YAML = "/content/${stem}/data.yaml"

model = ${fam.importClass}("${fam.weights}")
results = model.train(
    data=DATA_YAML,
    epochs=100,
    batch=8,
    patience=6,
    imgsz=640,
    project="runs",
    name="${stem}",
)`;
  }
  function renderColabSnippet() {
    const fam = COLAB_MODELS[colabFamily];
    $("#colabSnippet").textContent = buildColabSnippet();
    $("#colabGuideLink").href = fam.guideUrl;
    $("#colabGuideLink").textContent = fam.guideLabel;
  }
  $$("#colabModelToggle [data-fam]").forEach(b => b.onclick = () => {
    colabFamily = b.dataset.fam;
    $$("#colabModelToggle [data-fam]").forEach(x => {
      const active = x.dataset.fam === colabFamily;
      x.classList.toggle("primary", active);
      x.classList.toggle("ghost", !active);
    });
    renderColabSnippet();
  });
  $("#colabVer") && ($("#colabVer").onchange = renderColabSnippet);
  $("#colabCopy") && ($("#colabCopy").onclick = () => {
    navigator.clipboard.writeText($("#colabSnippet").textContent);
    toast("Snippet copied.", "ok");
  });
  renderColabSnippet();

  wireHpRows($("#trHpDetails"));
  wireHpRows($("#sshHpDetails"));

  $("#trGo").onclick = async () => {
    try {
      await API.train(p.id, {
        version_id: +$("#trVer").value, model_arch: $("#trArch").value,
        epochs: +$("#trEpochs").value, imgsz: +$("#trImgsz").value,
        batch: +$("#trBatch").value, patience: +$("#trPatience").value,
        device: $("#trDevice").value,
        extra: collectTrainExtra($("#trHpDetails")),
      });
      toast("Training started.", "ok"); renderJobs();
    } catch (e) { err(e); }
  };

  const sshFields = { host: "#sshHost", user: "#sshUser", identity_file: "#sshKey",
    python: "#sshPython", workdir: "#sshWorkdir" };
  const readSsh = () => ({
    ...Object.fromEntries(Object.entries(sshFields).map(([k, s]) => [k, $(s).value.trim()])),
    port: +$("#sshPort").value || 22, cleanup: $("#sshCleanup").checked });
  API.sshSettings().then(s => {
    Object.entries(sshFields).forEach(([k, sel]) => { $(sel).value = s[k] || ""; });
    $("#sshPort").value = s.port; $("#sshCleanup").checked = !!s.cleanup;
  }).catch(() => {});
  $("#sshTest").onclick = async () => {
    const out = $("#sshTestResult");
    out.style.color = "var(--muted)"; out.textContent = "connecting…";
    try {
      const r = await API.sshTest(readSsh());
      out.style.color = r.ok ? "var(--teal)" : "var(--red)";
      out.textContent = r.ok
        ? `✓ torch ${r.torch} · ultralytics ${r.ultralytics} · ` +
          (r.cuda ? `CUDA: ${r.gpus.join(", ")}` : "⚠ CUDA not available")
        : `✗ ${r.error}`;
    } catch (e) { out.style.color = "var(--red)"; out.textContent = `✗ ${e.message || e}`; }
  };
  $("#sshGo").onclick = async () => {
    try {
      await API.saveSshSettings(readSsh());
      await API.train(p.id, {
        mode: "ssh", version_id: +$("#sshVer").value, model_arch: $("#sshArch").value,
        epochs: +$("#sshEpochs").value, imgsz: +$("#sshImgsz").value,
        batch: +$("#sshBatch").value, patience: +$("#sshPatience").value,
        device: $("#sshDevice").value,
        extra: collectTrainExtra($("#sshHpDetails")),
      });
      toast("SSH training started.", "ok"); renderJobs();
    } catch (e) { err(e); }
  };

  let watching = null, plotsKey = null;
  async function renderJobs() {
    let jobs = [];
    try { jobs = await API.jobs(p.id); } catch (e) { return; }
    $("#jobList").innerHTML = jobs.map(j => `
      <div class="v-row">
        <span class="vname mono">#${j.id}</span>
        <span class="pill ${j.status}">${j.status}</span>
        <span class="meta">${esc(j.model_arch)} · ${j.bootstrap_round ? `bootstrap round ${j.bootstrap_round}` : `version ${j.version_id}`}</span>
        ${j.ssh_host ? `<span class="pill ssh-host" title="Trained over SSH">🔌 ${esc(j.ssh_host)}</span>` : ""}
        <button class="btn small" data-log="${j.id}">log</button>
        ${j.status === "running" ? `<button class="btn small danger" data-stop="${j.id}">stop</button>` : ""}
        <button class="btn ghost small" data-deljob="${j.id}" title="Delete job">✕</button>
      </div>`).join("") || `<div class="empty">No training jobs yet.</div>`;
    $$("[data-log]").forEach(b => b.onclick = () => { watching = +b.dataset.log; pollLog(); });
    $$("[data-stop]").forEach(b => b.onclick = async () => {
      try { await API.stopJob(p.id, +b.dataset.stop); renderJobs(); } catch (e) { err(e); }
    });
    $$("[data-deljob]").forEach(b => b.onclick = async () => {
      const jid = +b.dataset.deljob;
      if (!confirm(`Delete job #${jid}? This also deletes its training data on disk — weights, log, results.png, confusion_matrix.png — permanently.`)) return;
      const job = jobs.find(x => x.id === jid);
      const remote = !!(job && job.ssh_host) &&
        confirm(`Also delete job #${jid}'s folder on ${job.ssh_host}?`);
      try {
        await API.deleteJob(p.id, jid, remote);
        if (watching === jid) {
          watching = null;
          $("#jobLog").style.display = "none";
          $("#jobLogHead").classList.remove("show");
          $("#jobPlots").style.display = "none";
          plotsKey = null;
          closeViewer();
        }
        renderJobs();
      } catch (e) { err(e); }
    });
  }
  // only follow the tail if the user hasn't scrolled away from the bottom —
  // otherwise every 3.5s refresh yanks them back down mid-read
  function writeLog(box, text) {
    const wasAtBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
    box.textContent = text;
    if (wasAtBottom) box.scrollTop = box.scrollHeight;
    return wasAtBottom;
  }
  async function pollLog() {
    if (!watching) return;
    const full = $("#viewerLog");
    try {
      const r = await API.jobLog(p.id, watching, full ? 5000 : 200);
      const text = r.log || "(no output yet)";
      const box = $("#jobLog");
      box.style.display = "block";
      $("#jobLogHead").classList.add("show");
      const following = writeLog(box, text);
      $("#jobLogTitle").textContent = `job #${watching} · ${r.status}` +
        (following ? "" : " · scrolled up — jump to bottom to resume auto-follow");
      if (full) {
        writeLog(full, text);
        $("#viewerTitle").textContent = `Training log · job #${watching} · ${r.status}`;
      }
      showPlots(watching, r.status);
    } catch (_) {}
  }
  function showPlots(jid, status) {
    // a finished job's plots never change — load them once instead of
    // re-fetching (and flickering) on every poll
    const key = `${jid}:${status}`;
    if (key === plotsKey && status !== "running") return;
    plotsKey = key;
    const r = $("#jobPlotResults"), c = $("#jobPlotConfusion");
    $("#jobPlots").style.display = "flex";
    r.onload = () => { r.style.display = "block"; };
    r.onerror = () => { r.style.display = "none"; };
    c.onload = () => { c.style.display = "block"; };
    c.onerror = () => { c.style.display = "none"; };
    // cache-bust — results.png updates live as ultralytics trains, so a plain
    // reload while still "running" would otherwise keep showing a stale copy
    const t = Date.now();
    r.src = API.jobPlotUrl(p.id, jid, "results") + `?t=${t}`;
    c.src = API.jobPlotUrl(p.id, jid, "confusion_matrix") + `?t=${t}`;
  }
  $("#jobLogFull").onclick = () => {
    openViewer(`Training log · job #${watching}`, `<pre class="logbox viewer-log" id="viewerLog"></pre>`,
      { hint: "updates live while the job runs" });
    pollLog();
  };
  $("#jobPlotResults").onclick = () => openImageViewer(`job #${watching} · results.png`, $("#jobPlotResults").src);
  $("#jobPlotConfusion").onclick = () => openImageViewer(`job #${watching} · confusion_matrix.png`, $("#jobPlotConfusion").src);
  await renderJobs();
  S.jobPoll = setInterval(() => { renderJobs(); pollLog(); }, 3500);
}

/* ── test model: run inference over a version's test-split images ──── */
async function viewTestModel() {
  const seq = S.navSeq;
  const p = S.project;
  let versions = [], models;
  try { [versions, models] = await Promise.all([API.versions(p.id), API.models(p.id, p.task_type)]); }
  catch (e) { return err(e); }
  if (seq !== S.navSeq) return;
  const ready = versions.filter(v => v.status === "ready");
  const verOpts = ready.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("")
    || `<option value="">No versions yet — use Generate</option>`;
  const modelOpts = [
    ...models.weights.map(w => `<option value="weight:${w.id}">★ ${esc(w.name)} (${w.source})</option>`),
    ...models.pretrained.map(m => `<option value="${m}">${m}</option>`),
    ...(models.rtdetr || []).map(m => `<option value="${m}">${m} (RT-DETR)</option>`),
    ...(models.rfdetr_available ? models.rfdetr : []).map(m => `<option value="${m}">${m} (RF-DETR)</option>`),
  ].join("");

  $("#stage").innerHTML = `<div class="stage-pad" style="max-width:980px">
    ${groupTabs(TRAIN_TABS, "testmodel")}
    <h1 class="page">Test model</h1>
    <p class="sub">Pick a dataset version and a model — its own trained job, an uploaded
      weights file, or a pretrained alias — and run it over that version's test-split
      images to eyeball how it's doing. Nothing here is saved; it's pure visualization.</p>
    <div class="card">
      <div class="grid2">
        <div><label class="fld">Dataset version (uses its test split)</label>
          <select class="input" id="tmVer">${verOpts}</select></div>
        <div><label class="fld">Model</label>
          <select class="input" id="tmModel">${modelOpts}</select></div>
        <div><label class="fld">Confidence threshold</label>
          <input class="input" id="tmConf" type="number" min="0.05" max="0.95" step="0.05" value="0.4"></div>
        <div><label class="fld">IoU threshold</label>
          <input class="input" id="tmIou" type="number" min="0.05" max="0.95" step="0.05" value="0.5"></div>
        <div><label class="fld">Images to test</label>
          <input class="input" id="tmLimit" type="number" min="1" max="100" value="50"></div>
      </div>
      <div class="row" style="margin-top:16px">
        <button class="btn primary" id="tmGo" ${ready.length ? "" : "disabled"}>▶ Run test</button>
        ${ready.length ? "" : `<span class="chip warn">Generate a dataset version first</span>`}
        <span class="chip mono" id="tmStatus"></span>
      </div>
    </div>
    <h3 class="sect">Bring your own weights</h3>
    <div class="card row">
      <input type="file" id="wtFile" accept=".pt" class="input" style="flex:1">
      <button class="btn" id="wtGo">Upload .pt</button>
    </div>

    <div class="row" id="tmToggles" style="margin-top:20px;display:none">
      <label class="fld" style="margin:0"><input type="checkbox" id="tmShowBoxes" checked> Show boxes</label>
      <label class="fld" style="margin:0"><input type="checkbox" id="tmShowLabels" checked> Show labels</label>
    </div>
    <div class="al-grid" id="tmPreview" style="margin-top:12px"></div>
    <div class="row" style="justify-content:center;margin-top:14px">
      <button class="btn" id="tmLoadMore" hidden>Load more</button>
    </div>

    <div class="tm-powered">
      <img src="/static/img/cvaih-logo.png" alt="ComputerVisionAIHub">
      <span>Powered by ComputerVisionAIHub</span>
    </div>
  </div>`;

  $("#wtGo").onclick = async () => {
    const f = $("#wtFile").files[0];
    if (!f) return;
    try { await API.uploadWeight(f, p.task_type, p.id); toast("Weights uploaded.", "ok"); viewTestModel(); }
    catch (e) { err(e); }
  };

  $("#tmShowBoxes").onchange = () => $("#tmPreview").classList.toggle("hide-boxes", !$("#tmShowBoxes").checked);
  $("#tmShowLabels").onchange = () => $("#tmPreview").classList.toggle("hide-labels", !$("#tmShowLabels").checked);
  enableFrameViewer($("#tmPreview"));

  let total = 0, shownSoFar = 0;
  function card(im) {
    const shapes = annotationShapesSvg(im.predictions, p.classes, im.width);
    return `<div class="al-card" data-id="${im.id}">
      <div class="al-frame"><svg viewBox="0 0 ${im.width} ${im.height}" preserveAspectRatio="xMidYMid meet">
        <image href="${API.imageUrl(p.id, im.id)}" width="${im.width}" height="${im.height}"></image>
        ${shapes}
      </svg></div>
      <div class="al-meta">
        <span class="mono" title="${esc(im.filename)}">${esc(im.filename)}</span>
        <span class="mono">${im.predictions.length} pred.</span>
      </div>
    </div>`;
  }

  async function runPage(offset) {
    const body = {
      version_id: +$("#tmVer").value, model_name: $("#tmModel").value,
      conf: +$("#tmConf").value, iou: +$("#tmIou").value,
      limit: +$("#tmLimit").value, offset,
    };
    const r = await API.testModel(p.id, body);
    total = r.test_split_total;
    shownSoFar = offset + r.shown;
    const host = $("#tmPreview");
    if (offset === 0) host.innerHTML = "";
    host.insertAdjacentHTML("beforeend", r.images.map(card).join(""));
    $("#tmToggles").style.display = r.images.length ? "flex" : "none";
    $("#tmLoadMore").hidden = shownSoFar >= total;
    if (!r.images.length && offset === 0) {
      host.innerHTML = `<div class="empty" style="grid-column:1/-1">
        ${r.skipped.length ? "Every image in this batch failed to run — check the model/weights." : "Nothing to show."}</div>`;
    }
    if (r.skipped.length) toast(`${r.skipped.length} image(s) skipped (missing file or inference error).`, "");
  }

  $("#tmGo").onclick = async () => {
    if (!$("#tmVer").value) return toast("Generate a dataset version first.", "err");
    const btn = $("#tmGo"); btn.disabled = true;
    $("#tmStatus").textContent = "running…";
    try { await runPage(0); }
    catch (e) { err(e); }
    $("#tmStatus").textContent = ""; btn.disabled = false;
  };
  $("#tmLoadMore").onclick = async () => {
    const btn = $("#tmLoadMore"); btn.disabled = true;
    try { await runPage(shownSoFar); } catch (e) { err(e); }
    btn.disabled = false;
  };
}
