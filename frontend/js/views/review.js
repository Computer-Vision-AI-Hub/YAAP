/* ── review: the queue of what waits for a decision, and the one-image review screen ─── */
// The rail's Review item: the queue of everything waiting for a decision (auto, labeled, ready), one image at a time.
function viewReviewQueue() {
  return viewQuickReview();
}

// Open the review screen on one image (or the start of the queue). extra: { only, member } — see openView().
function startQuickReview(imgId, mode = "review", extra = {}) {
  openView("quickreview", { ...extra, imageId: imgId ?? null, mode });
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
  const h = takeHandoff("review");
  const mode = h.mode || "review";
  let images;
  try { images = await API.images(p.id); } catch (e) { return err(e); }
  if (seq !== S.navSeq) return;

  let queue = images.filter(im => qcMatch(im, mode === "approved" ? "approved" : "reviewable"));
  // team mode: what members handed over, and optionally only one member's images
  const fromMember = {};
  if (mode !== "approved") for (const im of queue) {
    if (im.assigned?.state === "submitted") fromMember[im.assigned.member] = (fromMember[im.assigned.member] || 0) + 1;
  }
  const onlyMember = fromMember[h.member] ? h.member : null;
  if (onlyMember) queue = queue.filter(im => im.assigned?.state === "submitted" && im.assigned.member === onlyMember);
  if (h.only) {
    const only = new Set(h.only);
    queue = queue.filter(im => only.has(im.id));
  }
  if (h.imageId != null) {
    const i = queue.findIndex(x => x.id === h.imageId);
    if (i > 0) queue = queue.slice(i);
  }
  if (!queue.length) {
    toast(mode === "approved" ? "No approved images yet." : "Nothing left to review.", "ok");
    nav("overview");
    return;
  }

  // the session: what the parts share. The entry owns the data (queue, idx, im, anns, shownAnnIds);
  // R.viewer owns the picture's zoom, pan, selection and drawing prefs; R.decide the verdict buttons.
  const R = { p, mode, queue, fromMember, onlyMember, idx: 0, im: null, anns: [], shownAnnIds: [],
              render: () => renderCurrent() };
  R.viewer = createReviewViewer(R);
  R.decide = createReviewDecisions(R);

  function go(d) {
    const n = R.idx + d;
    if (n < 0 || n >= queue.length) return;
    R.idx = n; renderCurrent();
  }
  function openEditor() {
    openView("annotate", { imageId: R.im.id, scope: mode === "approved" ? "approved" : "reviewable" });
  }
  function onKey(e) {
    if (e.target.matches("input,textarea,select")) return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const V = R.viewer;
    if (k === "Escape") { if (V.selectedId() != null) { V.select(null); return V.draw(); } return $("#qrExit")?.click(); }
    if (k === "h") return V.peek(true);
    if (k === "b") { V.prefs.boxes = !V.prefs.boxes; return V.applyPrefs(); }
    if (k === "l") { V.prefs.labels = !V.prefs.labels; return V.applyPrefs(); }
    if (k === "f" || k === "0") return V.fit();
    if (k === "+" || k === "=") return V.zoomAt(1.25);
    if (k === "-") return V.zoomAt(0.8);
    if (k === "e") return openEditor();
    if (k === "Delete" || k === "Backspace") { e.preventDefault(); return R.decide.removeSelected(); }
    if (k === "ArrowLeft") return go(-1);
    if (k === "ArrowRight") return go(1);
    if (mode === "review") {
      if (k === "a") $("#qrAccept")?.click();
      else if (k === "r") $("#qrReject")?.click();
    }
  }
  function onKeyUp(e) { if (e.key.toLowerCase() === "h") R.viewer.peek(false); }
  const onResize = () => R.viewer.redrawIfScaled();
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
    const idx = R.idx, im = R.im = queue[idx];
    R.anns = [];
    try { R.anns = await API.annotations(p.id, im.id); } catch (e) { /* show image without overlays */ }
    const anns = R.anns;
    R.shownAnnIds = anns.map(a => a.id);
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
        ${im.assigned ? `<span class="chip" id="qrBy"><span class="member-dot" style="background:${esc(im.assigned.color)}"></span>${esc(im.assigned.member)}</span>` : ""}
        ${Object.keys(fromMember).length ? `<span class="row qr-members" id="qrMembers">
          <button class="btn small ${onlyMember ? "ghost" : "primary"}" data-member="">All</button>
          ${Object.entries(fromMember).map(([name, c]) => `<button class="btn small ${name === onlyMember ? "primary" : "ghost"}" data-member="${esc(name)}">${esc(name)} <span class="mono">${c}</span></button>`).join("")}
          ${onlyMember ? `<button class="btn small" id="qrApproveAll" title="Approve every image ${esc(onlyMember)} handed over">Approve all from ${esc(onlyMember)}</button>` : ""}</span>` : ""}
        <span class="flex-1"></span>
        <button class="btn small qr-toggle" id="qrBoxes" title="Show / hide boxes and outlines (B)">Boxes <span class="kbd">B</span></button>
        <button class="btn small qr-toggle" id="qrLabels" title="Show / hide the name tags (L). Hover a box to see its tag while they are hidden.">Labels <span class="kbd">L</span></button>
        <button class="btn small" id="qrPeek" title="Hold to see the bare image (hold H)">Hold: bare image <span class="kbd">H</span></button>
        <label class="qr-slider" title="How strongly shapes are filled — 0 leaves only the outline">Fill
          <input type="range" id="qrFill" min="0" max="0.5" step="0.05" value="${R.viewer.prefs.fill}"></label>
        <label class="qr-slider" title="Size of the name tags — the same on screen at any zoom">Label size
          <input type="range" id="qrLabelPx" min="8" max="24" step="1" value="${R.viewer.prefs.labelPx}"></label>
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
        <span class="qr-side justify-flex-end">
          <button class="btn small" id="qrDelete" disabled title="${mode === "review"
            ? "Remove the selected box (Del)" : "Removing a box would un-approve the image — open the editor instead"}">🗑 Remove box <span class="kbd">Del</span></button>
          <button class="btn small" id="qrEdit" title="Open this image in the editor (E)">✎ Edit <span class="kbd">E</span></button>
        </span>
      </div>
    </div>`;

    R.viewer.showImage();

    $("#qrExit").onclick = () => nav("overview");
    $("#qrEdit").onclick = openEditor;
    $("#qrPrev").onclick = () => go(-1);
    $("#qrNext").onclick = () => go(1);
    R.viewer.wire();
    R.decide.wire();
  }

  await renderCurrent();
}
