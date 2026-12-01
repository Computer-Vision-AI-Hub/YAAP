/* ── SAM assist: the strip (model, simplify, hint), click / box prompts, "find all like this", accepting a mask.
   createSamAssist(A) owns `samReady`, `samBusy`, `samInfo`, `samAgain`. The model runs on the server (API.samPredict);
   a "find all" answer is handed to the walkthrough (A.walk.start).
   */
function createSamAssist(A) {
  const { p } = A;
  /* ── SAM assist ─────────────────────────────────────────────── */
  let samReady = false, samBusy = false, samInfo = null, warming = false, workingHint = "";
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
        if (A.editor.samPts.length || A.editor.samBox) runSamPrompt(A.editor);   // re-segment with the new value
      };

      if (!samInfo.ultralytics)
        toast("SAM needs ultralytics installed on the server (pip install ultralytics).", "err");
      else {                       // load SAM in the background so the first click / E isn't slow
        warming = true;
        if (!samBusy) samHint("warming up SAM…");                  // (a prompt may already be waiting for it)
        const idle = () => {
          warming = false;
          const t = $("#samHint")?.textContent || "";
          if (samBusy && t.startsWith("loading SAM")) samHint(workingHint);
          else if (t === "warming up SAM…") samHint("click ＋ · shift-click − · drag box");
        };
        API.samWarmup({ model_name: $("#samModel").value }).then(idle, idle);
      }
      samReady = true;
    } catch (e) { err(e); }
  }
  function samHint(t) { const h = $("#samHint"); if (h) h.textContent = t; }
  // how many points the outline has — the slider's effect, in numbers (a segment project only; a box has no points)
  function showPoints(found, exemplar) {
    const el = $("#samPts"); if (!el) return;
    const n = found.map(r => r.polygon?.length || 0);
    el.textContent = p.task_type !== "segment" || !n.length ? "" :
      exemplar || n.length > 1 ? `· ~${Math.round(n.reduce((a, b) => a + b, 0) / n.length)} pts` : `· ${n[0]} pts`;
  }
  function updateSamStrip(ed) {
    const has = ed.samPending.length > 0;
    if (!has) { A.walk.clear(); showPoints([], false); }
    const a = $("#samAccept"), d = $("#samDiscard");
    if (a) { a.hidden = !has; d.hidden = !has && !ed.samPts.length && !ed.samBox; }
    if ($("#samFindAll")) { $("#samFindAll").hidden = !ed.samBox; $("#samConfWrap").hidden = !ed.samBox; }
    if (!has) samHint("click ＋ · shift-click − · drag box");
    A.walk.renderLabelPick();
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
    const b = A.editor.samBox;
    if (!b || samBusy) return toast("Draw a box around one example first.", "err");
    await callSam({ type: "exemplar", box: [b.x0, b.y0, b.x1, b.y1] },
                  { conf: Math.min(0.95, Math.max(0.05, (+$("#samConf").value || 40) / 100)) });
  }
  $("#samFindAll") && ($("#samFindAll").onclick = () => findAllLikeThis());
  let lastHint = "";
  async function callSam(prompt, extra = {}) {
    lastHint = "";
    const im = A.saver.image();
    const exemplar = prompt.type === "exemplar";
    samBusy = true;
    workingHint = exemplar ? "searching for similar objects…" : "segmenting…";
    samHint(warming ? "loading SAM — your answer comes when it is ready (the first time takes 10–20 s)…" : workingHint);
    try {
      const ask = pr => API.samPredict(p.id, im.id,
        { model_name: $("#samModel").value || "sam3.pt",      // a click before the model list loaded
          prompt: pr, simplify: +$("#samSimplify").value || 0.008, ...extra });
      let r = await ask(prompt);
      if (prompt.type === "box" && !(r.results || []).length) {   // a tight box can give nothing: once more with 10 % room
        const [x0, y0, x1, y1] = prompt.box, w = x1 - x0, h = y1 - y0;
        r = await ask({ type: "box", box: [Math.max(0, x0 - w * 0.1), Math.max(0, y0 - h * 0.1),
                                           Math.min(im.width || x1 + w, x1 + w * 0.1), Math.min(im.height || y1 + h, y1 + h * 0.1)] });
      }
      if (im !== A.saver.image() || S.editor !== A.editor) {    // the user went to another image meanwhile
        samBusy = false; samAgain = false; samHint(""); return;
      }
      let found = r.results || [], already = 0;
      const fresh = found.filter(m => !alreadyLabeled(m));      // S and E: leave out objects that already have a shape
      already = found.length - fresh.length;
      found = fresh;
      A.editor.samPending = found;
      showPoints(found, exemplar);
      const note = already ? ` · ${already} already labeled` : "";
      if (already && exemplar) toast(`${already} match(es) already have ${p.task_type === "segment" ? "an outline" : "a box"} — left out.`, "ok");
      lastHint = (A.editor.samPending.length
        ? (exemplar ? `${A.editor.samPending.length} match(es)${note} — ctrl-click one to exclude, then Accept`
                    : `${A.editor.samPending.length} mask(s)${note} — refine with more clicks, then Accept`)
        : already ? (exemplar ? `every match is already labeled (${already})`
                              : `this object already has ${p.task_type === "segment" ? "an outline" : "a box"} — click another one`)
          : "no mask found — click inside the object, or draw a larger box around it");
      samHint(lastHint);
    } catch (e) { samHint(""); err(e); }
    samBusy = false;
    updateSamStrip(A.editor); A.editor.draw();
    if (lastHint && !A.editor.samPending.length) samHint(lastHint);   // "already labeled" / "no mask" outlive the strip reset
    if (samAgain && !exemplar) {                        // clicks / simplify changes made while it ran
      samAgain = false;
      if (A.editor.samPts.length || A.editor.samBox) return runSamPrompt(A.editor);
    }
    samAgain = false;
    if (exemplar && A.editor.samPending.length) A.walk.start();
  }
  /* Does this SAM result duplicate a shape already on the image? Either it overlaps one closely (IoU ≥ 0.7 — outlines
     compared as outlines), or it lies inside one (≥ 90 % of it) AND fills a good part of it (≥ 40 %): a tight SAM mask in
     a person's looser box. The second condition keeps nested objects — a chip inside the board's box is not the board. */
  function alreadyLabeled(m) {
    const mb = m.bbox; if (!mb) return false;
    const area = b => Math.max(0, b.w) * Math.max(0, b.h);
    return A.editor.anns.some(a => {
      const ab = annBox(a); if (!ab) return false;
      const o = boxIou(mb, ab);
      if (o <= 0) return false;
      const iou = a.kind === "polygon" && m.polygon?.length ? polyIou(m.polygon, a.data.points) : o;
      if (iou >= 0.7) return true;
      const ix = Math.max(0, Math.min(mb.x + mb.w, ab.x + ab.w) - Math.max(mb.x, ab.x));
      const iy = Math.max(0, Math.min(mb.y + mb.h, ab.y + ab.h) - Math.max(mb.y, ab.y));
      const inside = area(mb) ? (ix * iy) / area(mb) : 0;
      return inside >= 0.9 && area(ab) > 0 && area(mb) / area(ab) >= 0.4;
    });
  }
  $("#samAccept") && ($("#samAccept").onclick = () => acceptSam());
  $("#samDiscard") && ($("#samDiscard").onclick = () => A.editor.clearSam());
  function pushSamAnn(r, cls) {
    if (p.task_type === "detect")            // segmentation → detection format
      A.editor.anns.push({ class_id: cls.id, kind: "bbox", source: "model", origin: "sam",
        confidence: r.score, data: { ...r.bbox } });
    else                                     // instance segmentation format
      A.editor.anns.push({ class_id: cls.id, kind: "polygon", source: "model", origin: "sam",
        confidence: r.score, data: { points: r.polygon.map(q => [q[0], q[1]]) } });
  }
  function acceptSam(clsId) {
    if (A.walk.active()) return A.walk.finish();
    const kept = A.editor.samPending.filter(r => !r.off);
    if (!kept.length) return;
    const cls = p.classes.find(c => c.id === (clsId ?? S.activeClassId));
    if (!cls) return toast("Pick a class first.", "err");
    A.editor.checkpoint();
    for (const r of kept) pushSamAnn(r, cls);
    toast(`Added ${kept.length} ${shapeWord(p.task_type)}(s) as “${cls.name}”.`, "ok");
    A.editor.clearSam(false);
    A.saver.markDirty(); A.side.renderAnnList(); A.editor.draw();
  }

  return { init: initSam, hint: samHint, updateStrip: updateSamStrip, run: runSamPrompt, findAllLikeThis, accept: acceptSam,
    pushAnn: pushSamAnn, alreadyLabeled };
}
