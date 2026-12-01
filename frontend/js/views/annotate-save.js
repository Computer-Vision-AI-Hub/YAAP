/* ── saving: what is on screen reaches the server, and nothing is lost on the way.
   createAnnotateSaver(A) owns the save state — `dirty`, `editingImage`, `editGen`, `saving`, `serverIds`, `baseline` — and
   leaving the page: S.flushSave (closing the tab), S.beforeLeave (rail / link), S.onLeaveAnnotate (Exit, rail while open).
   The protocol: saves never overlap; a save only counts if nothing changed while it ran (editGen); a 409 merges with the
   server and saves once more; a 423 (a team member has the image, or it was already sent) makes it read-only.
   Other parts read the state through image() / isDirty() and change it only through markDirty / loaded / markSaved.
   */
function createAnnotateSaver(A) {
  const { p } = A;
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
    A.decisions.renderMarkEmpty();   // drawing/deleting anything should reset the "empty" flag right away, not after the debounce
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
    const sent = A.editor.anns.slice();
    let r;
    try {
      r = await API.saveAnnotations(p.id, im.id, sent.map(toBody), serverIds);
    } catch (e) {
      if (e.status === 409 && !merged && im === editingImage) {   // changed elsewhere: merge, then save again
        try { await mergeRemote(im); } catch (e2) { err(e2); setSaveState("unsaved", "dirty"); return "failed"; }
        return doSave(im, editGen, true);
      }
      if (e.status === 423 && im === editingImage) {    // a team member has it, or it was already sent: read-only
        err(e);
        dirty = false; editGen++;
        try { const cur = await API.annotations(p.id, im.id); setBaseline(cur); A.editor.load(A.editor.img, cur, im.id); A.side.renderAnnList(); } catch (_) {}
        setSaveState("read-only", "dirty");
        return "locked";
      }
      err(e);
      if (e.status === 422) {                           // the server refuses this shape: sending it again changes nothing
        setSaveState("not saved — fix the shape named in the message", "dirty");
        return "failed";
      }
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
        if (s.kind !== a.kind || JSON.stringify(s.data) !== JSON.stringify(a.data)) { a.kind = s.kind; a.data = s.data; }   // clipped / converted by the server
      });
    }
    if (r?.dropped_unknown_class) await classDeletedElsewhere(im, r.dropped_unknown_class);
    im.annotation_count = saved ? saved.length : sent.length;
    im.status = r?.status || (sent.length ? "labeled" : "new");
    if (r && r.review_note !== undefined && im === A.saver.image()) { im.review_note = r.review_note; A.nav.showReviewNote(im); }
    if (gen !== editGen) return "stale";
    dirty = false; setSaveState("saved", "saved");
    return "saved";
  }
  // someone else wrote this image (a job's predictions, another tab): keep their new annotations, keep the
  // user's edits, and accept their deletions only for annotations the user hasn't touched
  async function mergeRemote(im) {
    const current = await API.annotations(p.id, im.id);
    const curIds = new Set(current.map(a => a.id));
    const localIds = new Set(A.editor.anns.map(a => a.id).filter(x => x != null));
    const kept = A.editor.anns.filter(a => !(a.id != null && baseline.has(a.id) && !curIds.has(a.id)
                                           && baseline.get(a.id) === annKey(a)));
    const added = current.filter(a => !baseline.has(a.id) && !localIds.has(a.id));
    A.editor.checkpoint();
    A.editor.anns = [...kept, ...added.map(a => ({ ...a }))];
    setBaseline(current);
    dirty = true; editGen++;
    A.editor.select(-1); A.editor.draw(); A.side.renderAnnList();
    toast(`This image was changed elsewhere (a job or another tab) — merged` +
          (added.length ? `, ${added.length} new annotation(s) kept` : "") + ".", "ok", 8000);
  }
  async function classDeletedElsewhere(im, n) {
    toast(`${n} annotation(s) of a class deleted elsewhere were dropped.`, "err", 8000);
    try { S.project = await API.project(p.id); p.classes = S.project.classes; } catch (_) { return; }
    if (im !== editingImage) return;
    const ok = new Set(p.classes.map(c => c.id));
    A.editor.anns = A.editor.anns.filter(a => ok.has(a.class_id));
    A.editor.draw(); A.side.renderSide();
  }
  // a freshly drawn box still waiting for its class: give it the active class instead of dropping it
  function labelPendingShape() {
    A.walk && A.walk.commit();               // a walk-through in progress: keep what is labelled before saving / moving on
    if (!A.editor.pendingShape) return true;
    const c = p.classes.find(x => x.id === S.activeClassId);
    if (!c) { toast("Pick a class for the new box first (Esc drops it).", "err"); return false; }
    A.editor.assignPendingClass(c.id);
    return true;
  }
  // closing the tab: send what's unsaved (keepalive outlives the page), and ask first when that may fail
  S.flushSave = () => {
    A.walk && A.walk.commit();
    if (!dirty || !editingImage) return;
    const body = JSON.stringify({ annotations: A.editor.anns.map(toBody), expect_ids: serverIds });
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

  return { save, markDirty, labelPendingShape, leave: leaveAnnotator, setSaveState,
    image: () => editingImage, setImage: im => { editingImage = im; }, isDirty: () => dirty,
    idle: async () => { while (saving) await saving; },
    loaded: anns => { setBaseline(anns); dirty = false; },
    markSaved: anns => { setBaseline(anns); dirty = false; editGen++; setSaveState("saved", "saved"); } };
}
