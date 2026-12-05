/* YAAP shell — shared helpers ($, esc, toast), the state object S, routing, the projects page, dialogs and the
   full-screen viewer. Each page lives in js/views/<page>.js; shared drawing and paging in js/shared/. All files are
   plain scripts loaded in order by index.html (no build step), so their top-level functions are globals. */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const S = { project: null, images: [], curImage: -1, editor: null, saveTimer: null,
            activeClassId: null, jobPoll: null, verPoll: null,
            // what one page tells the next page it opens — see openView() / takeHandoff() below
            handoff: null,
            // set by viewAnnotate() while it's the active view; lets the Home button
            // (and reaching the last image) run the same save+push-to-review confirm
            // as the editor's own Exit button, instead of just jumping away silently
            onLeaveAnnotate: null,
            // route() bumps navSeq; a view that awaited data checks it so it doesn't paint over a newer view
            navSeq: 0,
            // set by viewAnnotate(): save before route() swaps the view / flush on tab close
            beforeLeave: null, flushSave: null };

/* ── MODE: what differs between main's browser and a team member's ────────────────────────────────────────────
   Everything the two share is plain code; everything that differs is a field here, with main's behaviour as the
   default. A team member's browser (the members' app serves index.html with member.js injected) sets
   window.YAAP_MODE in member.js — that file is the one place that says what is different for a member:
     boot()          start the app          home()        the page at #/             view(name)   the function for a page
     topbar(project) the breadcrumb         activeRail(view)  which rail item is lit
     editor          the annotate page's differences (filterImages, hideApproved, loadFailed, emptyText, showReject, canDelete, approveText,
                     approveTitle, approveLabel(im), doneToast(im), teamNote(im), beforeDone(A)) */
const MODE = (() => {
  const main = {
    boot() {
      loadDevice();
      loadTeamStatus();
      route();
      const here = () => fetch(`/api/system/here?tab=${TAB_ID}`, { method: "POST" }).catch(() => {});
      here();
      setInterval(here, 20000);          // heartbeat: the server shuts down only when no tab is left
    },
    home: () => viewHome(),
    topbar: p => `
      <span class="proj-crumb">${esc(p.name)}</span>
      <span class="task-badge ${p.task_type}">${p.task_type}</span>
      <span class="chip mono" title="labeled = done or checked by a person; predicted = model output nobody has reviewed yet">${p.image_count} imgs · ${p.annotated_count} labeled${p.predicted_count ? ` · ${p.predicted_count} predicted` : ""}</span>`,
    activeRail: view => RAIL_OF[view] || view,
    view: name => ({ overview: viewOverview, upload: viewImages, images: viewImages, annotate: viewAnnotate, review: viewReviewQueue,
      quickreview: viewQuickReview, classes: viewClasses, autolabel: viewAutolabel,
      generate: viewGenerate, versions: viewVersions, train: viewTrain,
      testmodel: viewTestModel, activity: viewActivity, team: viewTeam, distribute: viewDistribute }[name] || viewOverview),
    editor: {
      filterImages: images => images,
      hideApproved: true,           // Annotate walks what is not approved yet (a member's editor has its own filter)
      loadFailed: e => err(e),
      emptyText: "Upload images first.",
      showReject: true,
      canDelete: true,              // 🗑 Delete image (a member can't delete main's images)
      approveText: "Approve",
      approveTitle: "Mark this image as QC-approved",
      approveLabel: im => im.status === "approved" ? "✓ Approved" : "✓ Approve",
      doneToast: im => im.status === "approved" ? "Marked as approved." : "Approval cleared.",
      // main sees who has the image (team mode); the editor is read-only for it until they press Done or main takes it back
      teamNote: im => {
        const asg = im.assigned;
        return asg && ["assigned", "rejected"].includes(asg.state)
          ? `Assigned to ${asg.member} — read-only until they press Done or you take it back` : "";
      },
      beforeDone: async () => {},
    },
  };
  const over = window.YAAP_MODE || {};                  // set by member.js, in a team member's browser only
  return { ...main, ...over, editor: { ...main.editor, ...(over.editor || {}) } };
})();

/* ── plumbing ─────────────────────────────────────────────────────── */
function toast(msg, kind = "", ms = 4200) {
  const el = document.createElement("div");
  el.className = `toast ${kind}`; el.textContent = msg;
  $("#toastHost").append(el);
  setTimeout(() => el.remove(), ms);
}
const err = e => toast(e.message || String(e), "err");

function nav(view) { location.hash = S.project ? `#/p/${S.project.id}/${view}` : "#/"; }

/* ── hand-offs: how one page tells the next which image to open first, and what to show.
   The opening page calls openView(view, hints); the opened page calls takeHandoff(view) once, at its start.
   A hand-off is for exactly one page: route() drops it if the user ends up anywhere else, so a stale hint
   can never open the wrong image later.
     "annotate"  { imageId, scope (a QC filter: confine Prev/Next to it), warnIfAnnotated }
     "review"    { mode ("review" | "approved"), imageId (start here), only (image ids), member (team member's name) }
   (the Review rail item and the quickreview screen share the key "review"). */
const handoffKey = view => RAIL_OF[view] || view;
function setHandoff(view, hints = {}) { S.handoff = { ...hints, view: handoffKey(view) }; }
function openView(view, hints = {}) { setHandoff(view, hints); nav(view); }
function takeHandoff(view) {
  const h = S.handoff && S.handoff.view === handoffKey(view) ? S.handoff : {};
  S.handoff = null;
  return h;
}

// rail buttons that cover several views (the view's tab bar switches between them)
const RAIL_OF = { quickreview: "review", versions: "generate", testmodel: "train", distribute: "team" };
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
  MODE.boot();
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
  if (S.handoff && (!m || S.handoff.view !== handoffKey(m[2]))) S.handoff = null;   // meant for another page
  if (!m) {
    S.project = null; $("#rail").hidden = true; $("#topbarMid").innerHTML = "";
    return MODE.home();
  }
  const [, pid, view] = m;
  try {
    S.project = await API.project(+pid);
  } catch (e) { if (e.status !== 401) { err(e); location.hash = "#/"; } return; }
  if (seq !== S.navSeq) return;
  $("#rail").hidden = false;
  $$(".rail-btn").forEach(b => b.classList.toggle("active", b.dataset.view === MODE.activeRail(view)));
  $("#topbarMid").innerHTML = MODE.topbar(S.project);
  MODE.view(view)();
}

// the image counts in the top bar, after images were added or deleted on this page
async function refreshProjectBar() {
  try { S.project = await API.project(S.project.id); } catch (_) { return; }
  $("#topbarMid").innerHTML = MODE.topbar(S.project);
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
          <div class="mt-12"><span class="task-badge ${p.task_type}">${p.task_type}</span></div>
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
    <h1 class="page fs-19">New project</h1>
    <label class="fld">Name</label><input class="input" id="npName" placeholder="e.g. Ultrasound nerves">
    <label class="fld">Description</label><input class="input" id="npDesc" placeholder="optional">
    <label class="fld">Task type — this decides annotation tools and export format</label>
    <select class="input" id="npTask">
      <option value="detect">Object detection · bounding boxes → YOLO txt</option>
      <option value="segment">Instance segmentation · polygons → YOLO-seg txt</option>
      <option value="classify">Classification · one label per image → folders</option>
    </select>
    <div class="row mt-20 justify-flex-end">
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
