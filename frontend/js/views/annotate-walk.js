/* ── the class picker next to a fresh shape, and the class-by-class walkthrough of a "find all" result.
   createFindAllWalk(A) owns `walk` (null, or { i: the box being labeled, proposals }); A.walk.active() tells the others.
   Each match is highlighted in turn; you pick its class (click or 1–9) or delete it; Done keeps what is labeled.
   Also the "label found objects" (proposals) flow, which ends in this walkthrough.
   */
function createFindAllWalk(A) {
  const { p } = A;
  let walk = null;
  /* class-by-class walkthrough of a "find all" result: each match is highlighted in turn,
     you pick its class (click or 1–9) or delete it if it's wrong; Done keeps what's labeled. */
  function startWalk(fromProposals = false) {
    if (!A.editor.samPending.length) return;
    if (!p.classes.length) return toast("Add at least one class first.", "err");
    A.editor.samPending.forEach(r => { r.cls = null; r.cur = false; r.off = false; delete r.color; delete r.label; });
    walk = { i: 0, proposals: fromProposals };
    focusWalk(0);
  }
  function walkLabeled() { return A.editor.samPending.filter(r => r.cls); }
  function focusWalk(i) {
    const pend = A.editor.samPending;
    walk.i = Math.max(0, Math.min(pend.length - 1, i));
    pend.forEach((r, k) => { r.cur = k === walk.i; });
    A.sam.hint(`label ${shapeWord(p.task_type)} ${walk.i + 1}/${pend.length} — pick a class (1–9) · Del removes it`);
    renderLabelPick();
    revealBox(pend[walk.i].bbox);
    A.editor.draw();
  }
  // bring the object to the middle of the free area (left of the class panel) with a short glide, so the eye can follow it;
  // a tiny object is zoomed in (up to 6× the fitted view), one bigger than the view is zoomed out to fit — never further out
  let glide = 0;
  function revealBox(b) {
    const ed = A.editor, v = ed.view, cw = ed.cv.clientWidth, ch = ed.cv.clientHeight;
    if (!ed.img || !cw || !ch) return;
    const panel = $("#samLabelPick");
    const freeW = Math.max(200, cw - (panel && !panel.hidden ? panel.offsetWidth + 28 : 0)), freeH = ch;
    const fitS = Math.min(cw / ed.img.width, ch / ed.img.height) * 0.94;
    const big = Math.max(b.w, b.h) * v.s;
    let s = v.s;
    if (big < 90) s = Math.min(v.s * 140 / Math.max(big, 1), fitS * 6);
    else if (b.w * v.s > freeW * 0.85 || b.h * v.s > freeH * 0.85) s = Math.max(fitS, Math.min(freeW * 0.8 / b.w, freeH * 0.8 / b.h));
    const tx = freeW / 2 - (b.x + b.w / 2) * s, ty = freeH / 2 - (b.y + b.h / 2) * s;
    const from = { s: v.s, tx: v.tx, ty: v.ty }, id = ++glide;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) { Object.assign(v, { s, tx, ty }); return ed.draw(); }
    const t0 = performance.now(), ms = 240;
    const step = now => {
      if (id !== glide) return;                                  // a newer move took over
      const k = Math.min(1, (now - t0) / ms), e = 1 - Math.pow(1 - k, 3);
      v.s = from.s + (s - from.s) * e; v.tx = from.tx + (tx - from.tx) * e; v.ty = from.ty + (ty - from.ty) * e;
      ed.draw();
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
    setTimeout(() => { if (id === glide) { Object.assign(v, { s, tx, ty }); ed.draw(); } }, ms + 60);   // a background tab gets no frames
  }
  function walkNextUnlabeled(from) {
    const pend = A.editor.samPending, n = pend.length;
    for (let k = 1; k <= n; k++) { const j = (from + k) % n; if (!pend[j].cls) return j; }
    return -1;
  }
  function walkAssign(cid) {
    const r = A.editor.samPending[walk.i], c = p.classes.find(x => x.id === cid);
    if (!r || !c) return;
    r.cls = cid; r.color = c.color; r.label = c.name;
    const nx = walkNextUnlabeled(walk.i);
    if (nx < 0) return finishWalk();
    focusWalk(nx);
  }
  function walkDelete() {
    A.editor.samPending.splice(walk.i, 1);
    if (!A.editor.samPending.length) { walk = null; A.editor.clearSam(); return; }
    const nx = walkNextUnlabeled(walk.i - 1);
    if (nx < 0) return finishWalk();
    focusWalk(nx);
  }
  function finishWalk(jump = true) {
    if (!walk) return;                      // already finished (the last class pick ends it)
    const done = walkLabeled(), fromProposals = walk.proposals && jump;
    if (done.length) A.editor.checkpoint();
    for (const r of done) A.sam.pushAnn(r, p.classes.find(c => c.id === r.cls));
    const dropped = A.editor.samPending.length - done.length;
    if (done.length || jump) toast(`Added ${done.length} labeled ${shapeWord(p.task_type)}(s)` +
          (dropped ? ` · ${dropped} unlabeled left out` : "") + (done.length ? " — Ctrl+Z takes them back" : ""), "ok");
    walk = null;
    A.editor.clearSam(false);
    A.saver.markDirty(); A.side.renderAnnList(); A.editor.draw();
    if (fromProposals) afterProposalWalk();
  }
  // Esc / ✕: stop the walk-through — what is labelled is kept (it used to ask, then throw it all away)
  function cancelWalk() { finishWalk(); }
  // leaving mid-walk (another image, another tool, Exit, closing the tab): keep what is labelled, never jump away
  function commitWalk() { if (walk) finishWalk(false); }
  function renderWalkPanel(box) {
    const pend = A.editor.samPending, r = pend[walk.i];
    const b = r.bbox;
    box.className = "sam-label-pick walk";
    box.innerHTML = `
      <div class="sam-walk-head">${shapeWord(p.task_type) === "box" ? "Box" : "Outline"} ${walk.i + 1} / ${pend.length} · ${Math.round(r.score * 100)}% · ${walkLabeled().length} labeled</div>
      ${p.classes.map((c, i) => `<button class="sam-label-chip" data-id="${c.id}">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)}${i < 10 ? ` <span class="kbd">${(i + 1) % 10}</span>` : ""}</button>`).join("")}
      <div class="sam-walk-actions">
        <button class="btn small danger" id="walkDel" title="This ${shapeWord(p.task_type)} is wrong — erase it (Del / X)">🗑 Erase ${shapeWord(p.task_type)}</button>
        <button class="btn small" id="walkPrev" title="Previous (←)">←</button>
        <button class="btn small" id="walkNext" title="Skip to next (→)">Skip →</button>
        <button class="btn small primary" id="walkDone" title="Keep the labeled ${shapeWord(p.task_type)}s and finish (Enter)">✓ Done</button>
        <button class="btn small ghost" id="walkCancel" title="Stop — the labeled ones are kept (Esc)">✕</button>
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
    if (walk && !A.editor.samPending.length) walk = null;      // image changed / cleared underneath us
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
    if (walk && A.editor.samPending.length) return renderWalkPanel(box);
    box.className = "sam-label-pick";
    const pending = A.editor.pendingShape, mask = A.editor.samPending[0];
    if (!p.classes.length || (!pending && !mask)) { box.hidden = true; return; }
    box.innerHTML = p.classes.map(c => `
      <button class="sam-label-chip" data-id="${c.id}">
        <span class="swatch" style="background:${c.color}"></span>${esc(c.name)}</button>`).join("");
    if (pending) {
      $$(".sam-label-chip", box).forEach(b => b.onclick = () => { box.hidden = true; A.editor.assignPendingClass(+b.dataset.id); });
    } else {
      $$(".sam-label-chip", box).forEach(b => b.onclick = () => { box.hidden = true; A.sam.accept(+b.dataset.id); });
    }
    const [ix, iy] = pending ? pending.anchor : [mask.bbox.x + mask.bbox.w / 2, mask.bbox.y];
    const [sx, sy] = A.editor.toScr(ix, iy);
    box.hidden = false;
    // above the anchor if it fits, else below it; always inside the canvas (it used to hang off the top edge)
    const wrap = box.parentElement.getBoundingClientRect(), bw = box.offsetWidth, bh = box.offsetHeight;
    const below = sy - bh - 8 < 4;
    box.style.transform = "none";
    box.style.left = `${Math.min(Math.max(4, sx - bw / 2), Math.max(4, wrap.width - bw - 4))}px`;
    box.style.top = `${below ? Math.min(sy + 12, Math.max(4, wrap.height - bh - 4)) : sy - bh - 8}px`;
  }
  function renderProposalsBtn() {
    const b = $("#edProposals"), im = S.images[S.curImage];
    if (b && im) { b.hidden = !(im.proposal_count > 0); b.textContent = `⌖ Label found objects (${im.proposal_count})`; }
  }
  $("#edProposals") && ($("#edProposals").onclick = () => startProposalWalk());
  async function startProposalWalk() {
    const im = A.saver.image();
    let props = [];
    try { props = await API.proposals(p.id, im.id); } catch (e) { return err(e); }
    if (A.saver.image() !== im || !props.length) return;
    A.editor.samPending = props.map(r => ({ polygon: r.polygon, bbox: r.bbox, score: r.score, label: "" }));
    startWalk(true);
  }
  // after a proposal walk: drop the leftover proposals and jump to the next image that still has some
  async function afterProposalWalk() {
    const im = A.saver.image();
    try { await API.clearProposals(p.id, im.id); } catch (e) { return err(e); }
    im.proposal_count = 0; renderProposalsBtn();
    const next = S.images.findIndex((x, i) => i > S.curImage && x.proposal_count > 0);
    if (next >= 0) await A.nav.go(next);
    else toast("All found objects are labeled.", "ok");
  }

  return { active: () => !!walk, clear: () => { walk = null; }, start: startWalk, finish: finishWalk, commit: commitWalk, renderLabelPick,
    startProposalWalk, afterProposalWalk, renderProposalsBtn };
}
