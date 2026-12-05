/* ── the verdict buttons: Approve (a team member's Done), Reject, Mark empty, Delete image — and how they look for the image.
   createAnnotateDecisions(A) owns nothing but the buttons: the status lives on the image (S.images[S.curImage]).
   */
function createAnnotateDecisions(A) {
  const { p, mode } = A;
  function renderApprove() {
    const im = S.images[S.curImage];
    const btn = $("#edApprove"); if (!btn) return;
    btn.textContent = mode.approveLabel(im);
    btn.classList.toggle("primary", im.status === "approved");
  }
  const unflagged = () => A.editor.anns.length ? "labeled" : "new";   // clearing a flag
  $("#edApprove") && ($("#edApprove").onclick = async e => {
    const im = S.images[S.curImage], btn = e.currentTarget;
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      await mode.beforeDone(A);
      const r = await API.patchImage(p.id, im.id, { status: im.status === "approved" ? unflagged() : "approved" });
      im.status = r.status;
      if (r.assigned) im.assigned = r.assigned;
      renderApprove(); renderReject(); renderMarkEmpty();
      toast(mode.doneToast(im), "ok");
    } catch (e2) { err(e2); }
    btn.disabled = false;
  });

  function renderReject() {
    const im = S.images[S.curImage];
    const btn = $("#edReject"); if (!btn) return;
    btn.textContent = im.status === "fix" ? "✕ Rejected" : "✕ Reject";
    btn.classList.toggle("danger", im.status === "fix");
  }
  $("#edReject") && ($("#edReject").onclick = async e => {
    const im = S.images[S.curImage], btn = e.currentTarget;
    if (btn.disabled) return;
    btn.disabled = true;
    try {
      const next = im.status === "fix" ? unflagged() : "fix";
      im.status = (await API.patchImage(p.id, im.id, { status: next })).status;
      renderApprove(); renderReject(); renderMarkEmpty();
      toast(im.status === "fix" ? "Flagged for re-annotation." : "Rejection cleared.", "ok");
    } catch (e2) { err(e2); }
    btn.disabled = false;
  });

  function renderMarkEmpty() {
    const im = S.images[S.curImage];
    const btn = $("#edMarkEmpty"); if (!btn) return;
    // live anns count, not just im.status — the moment something is drawn it's
    // no longer empty, even before the debounced save confirms it server-side
    const isEmpty = im.status === "approved" && A.editor.anns.length === 0;
    btn.textContent = isEmpty ? "∅ Marked empty — undo" : "∅ Mark empty";
    btn.classList.toggle("primary", isEmpty);
  }
  $("#edMarkEmpty") && ($("#edMarkEmpty").onclick = async () => {
    const im = S.images[S.curImage];
    if (im.status === "approved" && A.editor.anns.length === 0) {
      try { await API.patchImage(p.id, im.id, { status: "new" }); }
      catch (e) { return err(e); }
      im.status = "new";
      renderApprove(); renderReject(); renderMarkEmpty();
      toast("Empty mark cleared.", "ok");
      return;
    }
    if (A.editor.anns.length &&
        !confirm(`This image has ${A.editor.anns.length} annotation(s). Clear them and mark it empty (no objects)?`)) return;
    clearTimeout(S.saveTimer);
    A.editor.checkpoint();
    A.editor.anns = [];
    A.editor.select(-1);
    A.editor.draw();
    try {
      await A.saver.idle();
      await API.saveAnnotations(p.id, im.id, []);
      await API.patchImage(p.id, im.id, { status: "approved" });
    } catch (e) { return err(e); }
    A.saver.markSaved([]);
    im.annotation_count = 0; im.status = "approved";
    renderApprove(); renderReject(); renderMarkEmpty(); A.side.renderAnnList();
    toast("Marked as empty — no objects to annotate.", "ok");
  });

  // an unusable image: delete it for good, then show the next one (or leave when none is left)
  $("#edDelete") && ($("#edDelete").onclick = async e => {
    const im = S.images[S.curImage], btn = e.currentTarget;
    if (btn.disabled) return;
    if (!confirm(`Delete “${im.filename}” from this project for good, with its ${A.editor.anns.length} annotation(s)? ` +
                 "This can't be undone. Dataset versions you already built keep their copy.")) return;
    btn.disabled = true;
    clearTimeout(S.saveTimer);
    await A.saver.idle();                        // a save in flight finishes first, so it can't recreate what we delete
    try { await API.deleteImage(p.id, im.id); }
    catch (e2) { btn.disabled = false; return err(e2); }
    A.saver.loaded([]);                          // nothing left to save for it
    S.images.splice(S.curImage, 1);
    toast(`Deleted “${im.filename}”.`, "ok");
    refreshProjectBar();
    btn.disabled = false;
    if (!S.images.length) return A.saver.leave("images");
    S.curImage = Math.min(S.curImage, S.images.length - 1);
    await A.nav.loadImage();
  });

  return { renderApprove, renderReject, renderMarkEmpty,
    renderAll: () => { renderApprove(); renderReject(); renderMarkEmpty(); } };
}
