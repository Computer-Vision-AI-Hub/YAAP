/* YAAP team mode — the member's browser. Loaded only by the members' app (port 8812), right after api.js. This file
   is the one place that says what is different for a member: it points the API client at the /team/* routes (so the
   same editor works on the images a member was given), adds the key page, "Your work" and "My images", and sets
   window.YAAP_MODE — the overrides app.js merges into its MODE object (see MODE in app.js). */
(() => {
  // the same request, retry and error shape as main's (api.js), plus the members' header
  API._j = async (url, opts = {}) => {
    try { return await API.request(url, opts, { "X-YAAP-Team": "1" }); }
    catch (e) {
      // not signed in (first visit: no message), or the session ended (say why)
      if (e.status === 401 && !url.endsWith("/team/login")) memberLogin(url.endsWith("/team/me") ? "" : e.message);
      throw e;
    }
  };
  const post = (url, b) => API._j(url, { method: "POST", body: JSON.stringify(b || {}) });
  const no = () => Promise.reject(new Error("Not available in a team session."));
  for (const k of Object.keys(API)) if (typeof API[k] === "function" && !["_j", "request"].includes(k)) API[k] = no;   // nothing of main's API, unless listed below
  Object.assign(API, {
    me:          ()         => API._j("/team/me"),
    login:       key        => post("/team/login", { key }),
    logout:      ()         => post("/team/logout"),
    projects:    ()         => API._j("/team/projects"),
    project:     id         => API._j(`/team/projects/${id}`),
    images:      pid        => API._j(`/team/projects/${pid}/images`),
    imageUrl:    (pid, iid) => `/team/images/${iid}/file`,
    thumbUrl:    (pid, iid) => `/team/images/${iid}/thumb`,
    annotations: (pid, iid) => API._j(`/team/images/${iid}/annotations`),
    saveAnnotations: (pid, iid, anns, expectIds = null) => API._j(`/team/images/${iid}/annotations`,
      { method: "PUT", body: JSON.stringify({ annotations: anns, expect_ids: expectIds }) }),
    // the editor's Approve button is the member's Done; clearing it takes the image back
    patchImage:  (pid, iid, b) => post(`/team/images/${iid}/${b.status === "approved" ? "done" : "undone"}`),
    samModels:   ()          => API._j("/team/sam/models"),
    samWarmup:   ()          => post("/team/sam/warmup"),
    samPredict:  (pid, iid, b) => post(`/team/images/${iid}/sam`, { model_name: b.model_name, prompt: b.prompt, simplify: b.simplify }),
    proposals:      async () => [],
    clearProposals: async () => ({ ok: true }),
    teamStatus:     async () => ({ enabled: false }),
  });
})();

const MEMBER_FILTERS = [
  ["todo", "To do", im => im.assigned.state === "assigned"],
  ["fix", "Needs fix", im => im.assigned.state === "rejected"],
  ["sent", "Sent", im => im.assigned.state === "submitted"],
  ["accepted", "Accepted", im => im.assigned.state === "approved"],
];

function memberLogin(message = "") {
  $("#rail").hidden = true;
  $("#topbarMid").innerHTML = "";
  $("#memberChip")?.remove();
  $("#stage").innerHTML = `<div class="stage-pad max-width-460 m-8vh-auto-0">
    <h1 class="page">Join the session</h1>
    <p class="sub">Paste the key you were given. It works only for the images handed to you.</p>
    <div class="card">
      <input class="input mono" id="mKey" placeholder="YAAP-XXXX-XXXX-XXXX-XXXX-XXXX" autocomplete="off" spellcheck="false">
      <div class="sub m-10-0-0" id="mErr" style="color:var(--lred)" ${message ? "" : "hidden"}>${esc(message)}</div>
      <div class="row mt-14"><span class="flex-1"></span><button class="btn primary" id="mGo">Join</button></div>
    </div></div>`;
  const go = async () => {
    try { await API.login($("#mKey").value); memberBoot(); }
    catch (e) { const el = $("#mErr"); el.hidden = false; el.textContent = e.message; }
  };
  $("#mGo").onclick = go;
  $("#mKey").onkeydown = e => { if (e.key === "Enter") go(); };
  $("#mKey").focus();
}

async function memberBoot() {
  document.body.classList.add("member");
  $$("#rail > *").forEach(el => { el.hidden = !(el.id === "homeBtn" || ["images", "annotate"].includes(el.dataset?.view)); });
  let me;
  try { me = await API.me(); } catch (_) { return; }          // 401 → the login page is already showing
  S.member = me;
  $("#memberChip")?.remove();
  const chip = document.createElement("span");
  chip.id = "memberChip"; chip.className = "row";
  chip.innerHTML = `<span class="chip"><span class="member-dot" style="background:${esc(me.color)}"></span>${esc(me.name)}</span>
    <button class="btn small ghost" id="mOut">Sign out</button>`;
  $(".topbar-right").prepend(chip);
  $("#mOut").onclick = async () => { try { await API.logout(); } catch (_) {} location.hash = "#/"; memberLogin(); };
  route();
}

async function viewMemberHome() {
  const seq = S.navSeq;
  let projects;
  try { projects = await API.projects(); } catch (e) { return; }
  if (seq !== S.navSeq) return;
  $("#stage").innerHTML = `<div class="stage-pad">
    <h1 class="page">Your work</h1>
    <p class="sub">Projects with images handed to you. Open one, annotate, and press <b>Done</b> on each finished image.</p>
    <div class="proj-grid">${projects.map(p => `
      <div class="proj-card" data-id="${p.id}">
        <h2>${esc(p.name)}</h2>
        <div class="proj-stats"><span><b>${p.counts.assigned}</b> to do</span><span><b>${p.counts.rejected}</b> need a fix</span>
          <span><b>${p.counts.submitted}</b> sent</span><span><b>${p.counts.approved}</b> accepted</span></div>
        <span class="task-badge ${p.task_type} mt-12 display-inline-block">${p.task_type}</span>
      </div>`).join("") || `<div class="empty gridcol-1--1">Nothing has been handed to you yet. Ask the person running the session.</div>`}
    </div></div>`;
  $$(".proj-card").forEach(c => c.onclick = () => { location.hash = `#/p/${c.dataset.id}/images`; });
}

async function viewMemberImages() {
  const seq = S.navSeq, p = S.project;
  let images;
  try { images = await API.images(p.id); } catch (e) { return; }
  if (seq !== S.navSeq) return;
  if (!MEMBER_FILTERS.some(([k]) => k === S.mFilter)) S.mFilter = images.some(MEMBER_FILTERS[1][2]) ? "fix" : "todo";
  function render() {
    const match = MEMBER_FILTERS.find(([k]) => k === S.mFilter)[2];
    const list = images.filter(match);
    S.mPage = Math.min(S.mPage || 0, pageCount(list.length) - 1);
    $("#stage").innerHTML = `<div class="stage-pad max-width-none">
      <h1 class="page">My images</h1>
      <p class="sub">${p.guidelines ? esc(p.guidelines) : "Open an image, annotate it, and press Done. Images that come back under “Needs fix” carry a note."}</p>
      <div class="row mb-16" id="mFilters">${MEMBER_FILTERS.map(([k, label, f]) => `
        <button class="btn small ${k === S.mFilter ? "primary" : "ghost"}" data-f="${k}">${label} <span class="mono">${images.filter(f).length}</span></button>`).join("")}</div>
      <div id="mPagerTop"></div>
      <div class="img-grid" id="mGrid" style="--tile:180px"></div>
      <div id="mPagerBot"></div></div>`;
    const gotoPage = n => { S.mPage = n; render(); $("#stage").scrollTop = 0; };
    mountPager($("#mPagerTop"), list.length, S.mPage, gotoPage);
    mountPager($("#mPagerBot"), list.length, S.mPage, gotoPage);
    $$("#mFilters [data-f]").forEach(b => b.onclick = () => { S.mFilter = b.dataset.f; S.mPage = 0; render(); });
    const host = $("#mGrid");
    if (!list.length) { host.innerHTML = `<div class="empty gridcol-1--1">Nothing here.</div>`; return; }
    host.innerHTML = pageSlice(list, S.mPage).map(im => `
      <div class="img-tile" data-id="${im.id}" title="${esc(im.filename)}${im.assigned.note ? "\n" + esc(im.assigned.note) : ""}">
        <img loading="lazy" src="${API.thumbUrl(p.id, im.id)}" alt="">
        ${im.assigned.state === "rejected" && im.assigned.note ? `<div class="qc-flags"><span class="flag-chip note">✎ ${esc(im.assigned.note)}</span></div>` : ""}
        <span class="nm">${esc(im.filename)} · ${im.annotation_count} ann.</span>
      </div>`).join("");
    $$(".img-tile", host).forEach(t => t.onclick = () => {
      const im = images.find(x => x.id === +t.dataset.id);
      if (im.assigned.state === "approved") return openImageViewer(im.filename, API.imageUrl(p.id, im.id));   // read-only
      openView("annotate", { imageId: im.id });
    });
  }
  render();
}

// what app.js asks (MODE in app.js); anything not listed here is main's behaviour
window.YAAP_MODE = {
  boot: () => memberBoot(),
  home: () => viewMemberHome(),
  topbar: p => `<span class="proj-crumb">${esc(p.name)}</span>
    <span class="task-badge ${p.task_type}">${p.task_type}</span>
    <span class="chip mono">${p.counts.assigned + p.counts.rejected} to do · ${p.annotated_count} sent</span>`,
  activeRail: view => view === "annotate" ? "annotate" : "images",
  view: name => name === "annotate" ? viewAnnotate : viewMemberImages,
  editor: {
    filterImages: images => images.filter(im => im.assigned.state !== "approved"),   // accepted ones are read-only
    hideApproved: false,                       // what a member sees is decided by the assignment (filterImages), not the status
    loadFailed: () => undefined,               // a 401 already showed the key page
    emptyText: "Nothing left to annotate.",
    showReject: false,
    canDelete: false,
    approveText: "Done",
    approveTitle: "Send this image to review",
    approveLabel: im => im.status === "approved" ? "✓ Sent — take back" : "✓ Done",
    doneToast: im => im.status === "approved" ? "Sent to review." : "Taken back — keep working on it.",
    teamNote: im => im.assigned.state === "rejected" && im.assigned.note ? `✎ Sent back: ${im.assigned.note}` : "",
    beforeDone: async A => { if (!(await A.saver.save())) throw new Error("Couldn't save this image yet — try Done again in a moment."); },
  },
};
