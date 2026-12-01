/* ── the review screen's viewer: one image filling the window, zoom and pan, overlays you can switch ──────────
   createReviewViewer(R) owns: the view box (`view`), what was last drawn (`drawnScale`), the selected box (`selId`),
   the classes switched off with the chips (`hidden`, kept from image to image) and the drawing prefs.
   It reads from the session R: R.p, R.mode, R.im, R.anns (set by viewQuickReview's render()). */
function createReviewViewer(R) {
  const prefs = qrLoadPrefs();
  const hidden = new Set();            // class ids switched off with the chips — kept from image to image
  let view = null, selId = null, drawnScale = 0;

  const svg = () => $(".qr-frame svg");
  // image pixels per screen pixel at the current zoom
  function pxScale() {
    const s = svg(); if (!s) return 1;
    const m = s.getScreenCTM && s.getScreenCTM();
    return m && m.a ? 1 / m.a : R.im.width / (s.clientWidth || R.im.width);
  }
  function draw() {
    const g = $("#qrAnns"); if (!g) return;
    drawnScale = pxScale();
    g.innerHTML = annotationShapesSvg(R.anns, R.p.classes, R.im.width, {
      fontSize: prefs.labelPx * drawnScale, strokePx: 2, hidden, selected: selId, smallOnTop: true });
    const del = $("#qrDelete"); if (del) del.disabled = selId == null || R.mode !== "review";
  }
  // labels are sized in image pixels, so they are redrawn when the zoom (not the position) changes
  function redrawIfScaled() { if (Math.abs(pxScale() - drawnScale) > drawnScale * 0.01) draw(); }
  function applyView() {
    const s = svg(); if (!s) return;
    s.setAttribute("viewBox", `${view.x} ${view.y} ${view.w} ${view.h}`);
    const lvl = $("#qrZoomLevel"); if (lvl) lvl.textContent = Math.round(R.im.width / view.w * 100) + "%";
    redrawIfScaled();
  }
  function fit() { view = { x: 0, y: 0, w: R.im.width, h: R.im.height }; applyView(); }
  function zoomAt(f, cx = view.x + view.w / 2, cy = view.y + view.h / 2) {
    const w = Math.min(R.im.width, Math.max(R.im.width / 40, view.w / f));
    if (w >= R.im.width) return fit();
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
    for (const a of R.anns) n[a.class_id] = (n[a.class_id] || 0) + 1;
    host.innerHTML = R.p.classes.filter(c => n[c.id]).map(c => `
      <button class="qr-chip ${hidden.has(c.id) ? "off" : ""}" data-c="${c.id}" title="Show / hide this class">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)} <span class="mono">${n[c.id]}</span></button>`).join("")
      || `<span class="faint">No annotations on this image.</span>`;
    $$("[data-c]", host).forEach(b => b.onclick = () => {
      const id = +b.dataset.c;
      hidden.has(id) ? hidden.delete(id) : hidden.add(id);
      renderChips(); draw();
    });
  }

  // a new image is in the page (render() just set R.im and R.anns): start from the whole picture, nothing selected
  function showImage() {
    selId = null;
    view = { x: 0, y: 0, w: R.im.width, h: R.im.height };
    applyPrefs();
    renderChips();
    applyView();
    draw();
  }

  // the toolbar's own controls, and zoom / pan / select on the picture
  function wire() {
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
      view.x = Math.min(R.im.width - view.w * 0.2, Math.max(-view.w * 0.8, drag.vx - dx * drag.k));
      view.y = Math.min(R.im.height - view.h * 0.2, Math.max(-view.h * 0.8, drag.vy - dy * drag.k));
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
  }

  return {
    prefs, draw, redrawIfScaled, fit, zoomAt, applyPrefs, peek, renderChips, showImage, wire,
    selectedId: () => selId,
    select: id => { selId = id; },
    viewBox: () => ({ ...view }),         // (for tests)
  };
}
