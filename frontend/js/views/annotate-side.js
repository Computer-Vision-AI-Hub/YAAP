/* ── the side panel: the class list, the annotation list (with relabel and remove) and, for a classification
   project, the one-tag panel. createAnnotateSide(A) owns nothing — it draws what A.editor holds.
   */
function createAnnotateSide(A) {
  const { p, isCls } = A;
  function renderSide() {
    if (isCls) return renderClsPanel();
    $("#edClasses").innerHTML = p.classes.map((c, i) => `
      <button class="ed-class ${c.id === S.activeClassId ? "active" : ""}" data-id="${c.id}">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)}
        <span class="key">${i < 10 ? (i + 1) % 10 : ""}</span>
      </button>`).join("");
    $$(".ed-class").forEach(b => b.onclick = () => {
      S.activeClassId = +b.dataset.id;
      if (A.editor.pendingShape) A.editor.assignPendingClass(S.activeClassId);     // labels the box waiting for a class
      else relabelSelected(S.activeClassId);
      renderSide();
    });
    renderAnnList();
  }

  // the selected shape gets this class (a class button or a number key) → whether anything changed
  function relabelSelected(classId) {
    const a = A.editor.anns[A.editor.sel];
    if (!a || a.class_id === classId) return false;
    A.editor.checkpoint(); a.class_id = classId;
    A.saver.markDirty(); A.editor.draw();
    return true;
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
    host.innerHTML = A.editor.anns.map((a, i) => {
      const c = byId.get(a.class_id) || {};
      return `<div class="ed-ann ${i === A.editor.sel ? "sel" : ""}" data-i="${i}">
        <span class="swatch" style="background:${c.color || "#888"}"></span>
        <button class="relabel" data-i="${i}" title="Change label">${esc(c.name || "?")} ▾</button>
        <span class="kind">${a.kind === "bbox" ? "box" : "poly"}</span>
        ${a.source === "model" ? `<span class="src-model" title="${esc(a.source_model || "")}">model ${Math.round(a.confidence * 100)}%</span>` : ""}
        ${a.source === "agent" ? `<span class="src-agent" title="${esc(a.source_model ? "first drawn by " + a.source_model : "")}">${esc(a.source_agent || "agent")}</span>` : ""}
        <button class="rm" title="Remove">✕</button></div>`;
    }).join("") || `<div class="empty p-16 border-none">Draw with <span class="kbd">B</span>${p.task_type !== "detect" ? " or <span class='kbd'>P</span>" : ""}</div>`;
    host.onclick = e => {
      const row = e.target.closest(".ed-ann"); if (!row) return;
      const i = +row.dataset.i;
      if (e.target.matches(".rm")) {
        A.editor.checkpoint(); A.editor.anns.splice(i, 1); A.editor.select(-1); A.saver.markDirty(); A.editor.draw(); renderAnnList(); return;
      }
      if (e.target.matches("button.relabel")) return openRelabel(e.target, i);
      if (e.target.matches("select")) return;           // handled by its own onchange
      A.editor.select(i);
      A.editor.draw();
    };
  }
  function openRelabel(btn, i) {
    const sel = document.createElement("select");
    sel.className = "relabel";
    sel.innerHTML = p.classes.map(cl =>
      `<option value="${cl.id}" ${cl.id === A.editor.anns[i]?.class_id ? "selected" : ""}>${esc(cl.name)}</option>`).join("");
    btn.replaceWith(sel);
    sel.focus();
    try { sel.showPicker(); } catch (_) {}
    sel.onchange = () => {
      A.editor.checkpoint();
      A.editor.anns[i].class_id = +sel.value;
      A.saver.markDirty(); A.editor.draw(); renderAnnList();
    };
    sel.onblur = () => { if (sel.isConnected) renderAnnList(); };
  }

  function renderClsPanel() {
    const host = $("#clsPanel"); if (!host) return;
    const cur = A.editor.anns.find(a => a.kind === "classification");
    host.innerHTML = p.classes.map(c => `
      <button class="cls-big ${cur && cur.class_id === c.id ? "active" : ""}" data-id="${c.id}">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)}
        ${p.classes.indexOf(c) < 10 ? `<span class="kbd">${(p.classes.indexOf(c) + 1) % 10}</span>` : ""}</button>`).join("");
    $$(".cls-big", host).forEach(b => b.onclick = () => tagImage(+b.dataset.id));
  }
  // classification: one tag per image — a click or a key (1–9, 0) sets it, replacing the previous one
  function tagImage(classId) {
    const cur = A.editor.anns.find(a => a.kind === "classification");
    if (cur && cur.class_id === classId && cur.source === "manual") return;
    A.editor.checkpoint();
    A.editor.anns = [{ class_id: classId, kind: "classification", data: {}, source: "manual", confidence: 1 }];
    A.saver.markDirty(); renderClsPanel();
  }

  return { renderSide, renderAnnList, markSelectedRow, renderClsPanel, tagImage, relabelSelected };
}
