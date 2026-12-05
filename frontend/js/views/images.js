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
  openModal(`<h2 class="m-0-0-12">Dataset in / out</h2>
    <div class="row items-flex-start gap-22 flex-wrap-wrap">
      <div>
        <div class="fw-600 mb-6">Download</div>
        <p class="sub mb-8 max-width-260">Every current image + annotation,
          as-is — no split, no version, no augmentation.</p>
        <label class="fld m-0-0-8"><input type="checkbox" id="rawApproved"> Approved images only</label>
        <button class="btn" id="rawGo">⬇ Download dataset (zip)</button>
      </div>
      <div>
        <div class="fw-600 mb-6">Import</div>
        <p class="sub mb-8 max-width-260">Load a dataset zip — YOLO
          detect/segment layout, a classify folder-per-class layout, or plain images.</p>
        <input type="file" id="impFile" accept=".zip" class="input mb-8">
        <button class="btn" id="impGo">Import zip</button>
      </div>
      <div>
        <div class="fw-600 mb-6">Merge</div>
        <p class="sub mb-8 max-width-260">Copy another project's images,
          classes and annotations into this one.</p>
        <select class="input mb-8" id="mrgProject"></select>
        <button class="btn" id="mrgGo">Merge in</button>
      </div>
    </div>
    <div class="row mt-16"><span class="flex-1"></span><button class="btn ghost" id="dsClose">Close</button></div>`);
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
  // Select mode: tick images (shift-click for a run of them), then delete the ticked ones
  let selecting = false, lastPicked = -1;
  const sel = new Set();
  // the images of the current filter, in the grid's order
  function shownList() {
    const list = images.filter(im => qcMatch(im, S.qcFilter));
    if (S.qcByPriority) list.sort((a, b) => (b.review_priority || 0) - (a.review_priority || 0) || a.id - b.id);
    return list;
  }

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
    const list = shownList();
    const flagged = images.filter(im => (im.review_flags || []).length).length;
    S.qcPage = Math.min(S.qcPage || 0, pageCount(list.length) - 1);

    $("#stage").innerHTML = `<div class="stage-pad max-width-none">
      <h1 class="page">Images</h1>
      <p class="sub">Add images, then filter by state, open one to fix a label, approve it, send it back with ✕, or
        erase its annotations (🗑). To remove unusable images, press <b>Select</b>. To go through what is waiting for a
        decision, use <a href="#/p/${p.id}/review">Review</a>.</p>
      ${dropZoneHtml(false)}
      <div class="row mb-16" id="qcFilters">
        ${QC_FILTERS.map(([k, label]) => `
          <button class="btn small ${k === S.qcFilter ? "primary" : "ghost"}" data-f="${k}">${label} <span class="mono">${counts[k] ?? 0}</span></button>`).join("")}
        <span class="flex-1"></span>
        <label class="qr-slider" title="How big the pictures in the grid are">Size
          <input type="range" id="qcTile" min="120" max="320" step="20" value="${S.qcTile}"></label>
        <label class="chk" title="Images with the most doubtful labels first — flags come from Check labels and from agents"><input type="checkbox" id="qcPrio" ${S.qcByPriority ? "checked" : ""}> Most doubtful first</label>
        <button class="btn small ${selecting ? "primary" : "ghost"}" id="qcSelect" title="Tick images to delete them — shift-click ticks a run">${selecting ? "✓ Done selecting" : "☐ Select"}</button>
        <button class="btn small ghost" id="qcValidate" title="Look for geometry problems, duplicates, low confidence and outliers; flags the images concerned">Check labels${flagged ? ` <span class="mono">${flagged} flagged</span>` : ""}</button>
      </div>
      ${selecting ? `<div class="row mb-16 sel-bar" id="qcSelBar">
        <span class="mono" id="qcSelCount">${sel.size} selected</span>
        <button class="btn small ghost" id="qcSelPage">Select this page</button>
        <button class="btn small ghost" id="qcSelAll">Select all ${list.length} in “${esc(QC_FILTERS.find(([k]) => k === S.qcFilter)?.[1] || S.qcFilter)}”</button>
        <button class="btn small ghost" id="qcSelNone" ${sel.size ? "" : "disabled"}>Clear</button>
        <span class="flex-1"></span>
        <button class="btn small danger" id="qcDelete" ${sel.size ? "" : "disabled"}>🗑 Delete ${sel.size} image${sel.size === 1 ? "" : "s"}…</button>
      </div>` : ""}
      <div id="qcPagerTop"></div>
      <div class="img-grid${selecting ? " selecting" : ""}" id="qcGrid" style="--tile:${S.qcTile}px"></div>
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
    $("#qcSelect").onclick = () => { selecting = !selecting; sel.clear(); lastPicked = -1; render(); };
    if (selecting) {
      $("#qcSelPage").onclick = () => { pageSlice(list, S.qcPage).forEach(im => sel.add(im.id)); render(); };
      $("#qcSelAll").onclick = () => { list.forEach(im => sel.add(im.id)); render(); };
      $("#qcSelNone").onclick = () => { sel.clear(); render(); };
      $("#qcDelete").onclick = deleteSelected;
    }
    $$("#qcFilters [data-f]").forEach(b => b.onclick = () => {
      S.qcFilter = b.dataset.f; S.qcPage = 0;
      render();
    });

    const host = $("#qcGrid");
    if (!list.length) { host.innerHTML = `<div class="empty gridcol-1--1">No images in this state.</div>`; return; }
    host.innerHTML = pageSlice(list, S.qcPage).map(im => `
      <div class="img-tile qc-tile${sel.has(im.id) ? " selected" : ""}" data-id="${im.id}" title="${esc(im.filename)}${im.review_note ? "\n" + esc(im.review_note) : ""}">
        <img loading="lazy" src="${API.thumbUrl(p.id, im.id)}" alt="">
        <span class="st ${im.status}"></span>
        ${selecting ? `<span class="qc-check">${sel.has(im.id) ? "✓" : ""}</span>` : ""}
        ${im.assigned ? `<span class="tile-member" title="${esc(im.assigned.member)}: ${{ assigned: "working on it", rejected: "sent back for a fix", submitted: "handed over — waiting for your review" }[im.assigned.state]}"><span class="member-dot" style="background:${esc(im.assigned.color)}"></span>${esc(im.assigned.member)}</span>` : ""}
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
      if (selecting) return pick(+t.dataset.id, e.shiftKey);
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
      // a sent-back image holds a complaint: approving it from the grid skips the fix
      if (im.status === "fix" && !confirm(`“${im.filename}” was sent back for a fix${im.review_note ? ` (“${im.review_note}”)` : ""}. Approve it as it is, without fixing it?`)) return;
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

  function pick(id, range) {
    const list = shownList();
    const i = list.findIndex(im => im.id === id);
    if (range && lastPicked >= 0) {                     // shift-click: the whole run takes the clicked tile's new state
      const on = !sel.has(id);
      for (const im of list.slice(Math.min(i, lastPicked), Math.max(i, lastPicked) + 1)) on ? sel.add(im.id) : sel.delete(im.id);
    } else sel.has(id) ? sel.delete(id) : sel.add(id);
    lastPicked = i;
    render();
  }

  async function deleteSelected() {
    const ids = [...sel];
    const chosen = images.filter(im => sel.has(im.id));
    const withAnns = chosen.filter(im => im.annotation_count).length;
    if (!confirm(`Delete ${ids.length} image(s) from this project for good?` +
                 (withAnns ? ` ${withAnns} of them have annotations, which go too.` : "") +
                 " This can't be undone. Dataset versions you already built keep their copies.")) return;
    let r;
    try { r = await API.deleteImages(p.id, ids); } catch (e) { return err(e); }
    const gone = new Set(r.deleted);
    images = images.filter(im => !gone.has(im.id));
    r.deleted.forEach(id => sel.delete(id));
    if (!sel.size) { selecting = false; lastPicked = -1; }
    render();
    refreshProjectBar();
    const why = [...new Set(r.skipped.map(s => s.reason))].join("; ");
    toast(`Deleted ${r.deleted.length} image(s).` + (r.skipped.length ? ` ${r.skipped.length} kept: ${why}.` : ""),
          r.skipped.length ? "" : "ok", r.skipped.length ? 9000 : 4200);
  }

  function openReviewImage(imgId) {
    // Prev/Next and the counter stay within this section's images
    openView("annotate", { imageId: imgId, scope: S.qcFilter, warnIfAnnotated: S.qcFilter === "new" });
  }

  render();
}
