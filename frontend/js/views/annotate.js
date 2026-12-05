/* ── annotate ─────────────────────────────────────────────────────── */
// the keys of the editor, for the ⌨ Shortcuts card (bottom left) — only what the project's task has
function shortcutRows(task) {
  const tools = task === "classify" ? [] : [
    ["V", "Select · move · resize · edit points"],
    ["B", "Draw a box"],
    ...(task === "segment" ? [["P", "Draw an outline — click points, close on the first point, double-click or Enter"]] : []),
    ["S", "SAM assist — click ＋, shift-click −, or drag a box"],
    ["E", "(SAM tool, a box drawn) find all like this"],
    ["H / Space", "Pan"],
  ];
  return [
    ...tools,
    ["1–9, 0", "Label: the shape waiting for a class, a SAM result, or the selected shape"],
    ["Enter", "Accept a SAM result · close an outline · label with the active class"],
    ["Del / ⌫", "Remove the selected shape"],
    ["Esc", "Cancel · deselect"],
    ["Ctrl+Z", "Undo   (Ctrl+Shift+Z or Ctrl+Y redo)"],
    ["← →", "Previous / next image"],
    ["F", "Fit the image"],
    ["Wheel", "Zoom at the cursor"],
    ["Alt+click", "Pick the shape underneath"],
  ];
}

async function viewAnnotate() {
  const seq = S.navSeq;
  const h = takeHandoff("annotate");
  const p = S.project;
  const E = MODE.editor;               // what differs for a team member (member.js)
  try { S.images = await API.images(p.id); } catch (e) { return E.loadFailed(e); }
  if (seq !== S.navSeq) return;     // the user went to another view meanwhile
  S.images = E.filterImages(S.images);
  if (!S.images.length) {
    $("#stage").innerHTML = `<div class="stage-pad"><div class="empty">${E.emptyText}</div></div>`; return;
  }
  // approved images are finished: Annotate walks the others. One opened on purpose (Images / Review → Approved) still opens,
  // and the "approved" scope of those pages keeps them all.
  if (E.hideApproved && h.scope !== "approved") {
    const total = S.images.length;
    S.images = S.images.filter(im => im.status !== "approved" || im.id === h.imageId);
    if (!S.images.length) {
      $("#stage").innerHTML = `<div class="stage-pad"><div class="empty">All ${total} images are approved — nothing left to annotate.
        <br><br>To change one, open it from <a href="#/p/${p.id}/images">Images</a> (Approved).</div></div>`;
      return;
    }
  }
  if (!p.classes.length && p.task_type !== "detect") { /* classes needed for all tasks actually */ }
  if (!p.classes.length) {
    $("#stage").innerHTML = `<div class="stage-pad"><div class="empty">
      Add at least one class before annotating. <br><br>
      <button class="btn primary" onclick="nav('classes')">Go to classes</button></div></div>`;
    return;
  }
  if (h.scope) {
    // confine Prev/Next and the "N/total" counter to just this QC section's
    // images — a snapshot taken now, not re-filtered as statuses change
    // during the session (so the count doesn't shift under you mid-edit)
    const scoped = S.images.filter(im => qcMatch(im, h.scope));
    if (!scoped.length) {
      $("#stage").innerHTML = `<div class="stage-pad"><div class="empty">
        No images to annotate. <br><br>
        <button class="btn primary" onclick="nav('overview')">Return to Overview</button></div></div>`;
      return;
    }
    S.images = scoped;
  }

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
    if (h.imageId == null) S.curImage = 0;     // the top of the ranking is always the next one to label
  }

  if (h.imageId != null) {
    const i = S.images.findIndex(x => x.id === h.imageId);
    S.curImage = i >= 0 ? i : 0;
  } else if (S.curImage < 0 || S.curImage >= S.images.length) {
    S.curImage = 0;
  }
  const warnIfAnnotated = !!h.warnIfAnnotated;     // used by loadImage() below for this session

  S.activeClassId = S.activeClassId ?? p.classes[0].id;
  if (!p.classes.some(c => c.id === S.activeClassId)) S.activeClassId = p.classes[0].id;

  const isCls = p.task_type === "classify";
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
          <input type="range" id="samSimplify" min="0.001" max="0.015" step="0.001" value="0.008">
          <span class="mono" id="samSimplifyVal">0.008</span><span class="mono" id="samPts" title="Points in the outline SAM drew"></span>
        </label>
        <span class="sam-hint mono" id="samHint">click ＋ · shift-click − · drag box</span>
        <button class="btn small" id="samFindAll" hidden title="Find every object like the boxed one in this image (E) — ctrl-click a match to exclude it">E</button>
        <label class="sam-simplify" id="samConfWrap" hidden title="Minimum match score">min score
          <input class="input" id="samConf" type="number" min="5" max="95" step="5" value="40" style="width:56px;display:inline-block">%</label>
        <button class="btn small primary" id="samAccept" hidden>✓ Accept <span class="kbd">↵</span></button>
        <button class="btn small" id="samDiscard" hidden>✕ <span class="kbd">Esc</span></button>
      </div>
      <div class="sam-label-pick" id="samLabelPick" hidden></div>`}
      <div class="ed-topstrip">
        <span class="fn mono" id="edFn"></span>
        <span class="savestate" id="saveState">saved</span>
        <span class="chip warn" id="edAnnotatedWarn" hidden>⚠ already annotated</span>
        <span class="chip team-note" id="edTeamNote" hidden></span>
        <span class="chip team-note" id="edReviewNote" hidden></span>
        <button class="btn small primary" id="edProposals" hidden title="This image has objects SAM outlined that still need a class">⌖ Label found objects</button>
        <label class="chip" id="edUncWrap" hidden title="Order images by model uncertainty (rank them on the Auto-label page)">
          <input type="checkbox" id="edUnc"> Most uncertain first</label>
        ${E.showReject ? `<button class="btn small" id="edReject" title="Flag this image as needing re-work">✕ Reject</button>` : ""}
        <button class="btn small" id="edApprove" title="${E.approveTitle}">✓ ${E.approveText}</button>
        ${E.canDelete ? `<button class="btn small ghost" id="edDelete" title="This image is unusable — delete it from the project for good">🗑 Delete image</button>` : ""}
        <button class="btn small ghost" id="edExit" title="Save and exit the annotator">⏏ Exit</button>
      </div>
      <div class="ed-hud" id="edHud">—</div>
      <div class="ed-help" tabindex="0" id="edHelp"><span class="ed-help-btn">⌨ Shortcuts</span>
        <div class="ed-help-pop">${shortcutRows(p.task_type).map(([k, d]) => `<div><span class="kbd">${k}</span><span>${d}</span></div>`).join("")}</div></div>
    </div>
    <aside class="ed-side">
      ${isCls ? `<h4>Label this image</h4><div class="cls-panel" id="clsPanel"></div>`
              : `<h4>Classes <span class="kbd">1–9, 0</span></h4><div class="ed-classes" id="edClasses"></div>
                 <h4>Annotations</h4><div class="ed-anns" id="edAnns"></div>
                 <button class="btn small ghost mt-8" id="edMarkEmpty" style="width:100%"
                   title="No objects in this image — approve it as empty, so it counts as checked background">∅ Mark empty</button>`}
      <div class="ed-nav">
        <button class="btn" id="prevImg" title="Previous (←)">←</button>
        <span class="chip mono align-self-center" id="imgPos"></span>
        <button class="btn" id="nextImg" title="Next (→)">→</button>
      </div>
    </aside>
  </div>`;

  // the session: the parts below share it. Each createXxx(A) owns some state and returns what the others may call
  // (see the header of each annotate-*.js); parts reach one another through A, only when a user acts (never while building).
  const A = { p, mode: E, isCls, hasScores, uncOn, warnIfAnnotated, editor: null, syncUndoButtons };
  A.saver = createAnnotateSaver(A);          // annotate-save.js: dirty state, save / merge, leaving the page
  A.side = createAnnotateSide(A);            // annotate-side.js: classes, annotation list, classification tag
  A.decisions = createAnnotateDecisions(A);  // annotate-decisions.js: Approve / Done, Reject, Mark empty
  A.walk = createFindAllWalk(A);             // annotate-walk.js: class picker, find-all walkthrough, proposals
  A.sam = createSamAssist(A);                // annotate-sam.js: SAM strip and prompts
  A.nav = createAnnotateNav(A);              // annotate-nav.js: Prev / Next, loading an image

  S.editor?.destroy();
  const editor = S.editor = A.editor = new Editor($("#edCanvas"), {
    classes: () => S.project.classes,
    getActiveClass: () => S.project.classes.find(c => c.id === S.activeClassId),
    onChange: () => { A.saver.markDirty(); A.side.renderAnnList(); },
    onSelect: i => A.side.markSelectedRow(i),   // just move the highlight — rebuilding 900 rows took 0.2 s
    onToolKey: setTool,
    onClassKey: i => {
      const c = p.classes[i]; if (!c) return;
      if (isCls) return A.side.tagImage(c.id);   // classification: the key IS the label
      S.activeClassId = c.id; A.side.renderSide();
      if (editor.pendingShape) { $("#samLabelPick").hidden = true; editor.assignPendingClass(c.id); }
      else if (!A.walk.active() && editor.samPending.some(r => !r.off)) A.sam.accept(c.id);   // a SAM outline waits: the key labels it
      else A.side.relabelSelected(c.id);                                                      // …or the selected shape gets the class
    },
    onNotice: msg => toast(msg, "err"),
    onSamPrompt: ed => A.sam.run(ed),
    onSamAccept: id => A.sam.accept(id),
    onSamFindAll: () => A.sam.findAllLikeThis(),
    onSamToggle: ed => { A.sam.updateStrip(ed); A.sam.hint(`${ed.samPending.filter(r => !r.off).length}/${ed.samPending.length} match(es) kept — ctrl-click to toggle, then Accept`); },
    onSamState: ed => A.sam.updateStrip(ed),
    onSamClear: () => A.walk && A.walk.commit(),        // another tool / Esc mid-walk: the labelled ones stay
    onPendingShape: () => A.walk.renderLabelPick(),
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
    if (t === "polygon" && p.task_type === "detect") return;        // a detect project has no polygon tool (and no P key)
    editor.setTool(t);
    $$(".tool-btn").forEach(b => b.classList.toggle("active", b.dataset.tool === t));
    const strip = $("#samStrip");
    if (strip) { strip.hidden = t !== "sam"; if (t === "sam") A.sam.init(); }
  }

  if (hasScores) {                  // "Most uncertain first" — needs a ranking (Auto-label → Active learning)
    $("#edUncWrap").hidden = false;
    $("#edUnc").checked = uncOn;
    $("#edUnc").onchange = async e => {
      try { localStorage.setItem("yaap.uncertainFirst", e.target.checked ? "1" : "0"); } catch (_) {}
      await A.saver.save();
      // on: start at the top of the ranking; off: stay on the image you're on
      setHandoff("annotate", { imageId: e.target.checked ? null : S.images[S.curImage]?.id ?? null });
      S.curImage = 0;
      route();
    };
  }
  $("#edExit").onclick = A.saver.leave;

  await A.nav.loadImage();
}
