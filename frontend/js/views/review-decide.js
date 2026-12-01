/* ── the review screen's verdicts: accept, reject (with a note for a team member's image), send an approved image
   back, remove a wrong box in place, approve everything one member handed over.
   createReviewDecisions(R) owns: `deciding` (a second A / R before the next image shows must not act on it).
   It changes the session's data: R.idx, R.queue (revert), R.anns and R.shownAnnIds (removeSelected). */
function createReviewDecisions(R) {
  const { p, mode } = R;
  let deciding = false;

  async function decide(status) {
    if (deciding) return;               // a second A/R before the next image is shown would hit it unseen
    deciding = true;
    try { await decideNow(status); } finally { deciding = false; }
  }
  async function decideNow(status) {
    const cur = R.queue[R.idx];
    // Accept approves what was shown — a Bootstrap round may have replaced it meanwhile
    const body = status === "approved" ? { status, expect_annotations: R.shownAnnIds } : { status };
    if (status === "fix" && cur.assigned?.state === "submitted") {      // goes back to the member: say what to fix
      const note = prompt(`What should ${cur.assigned.member} fix on this image?`, "");
      if (note === null) return;
      body.review_note = note.trim().slice(0, 500);
    }
    try { await API.patchImage(p.id, cur.id, body); }
    catch (e) {
      if (e.status === 409) { toast(e.message); return R.render(); }
      return err(e);
    }
    R.idx++;
    if (R.idx >= R.queue.length) {
      toast("Review queue complete!", "ok");
      nav("overview");
      return;
    }
    await R.render();
  }

  async function revert() {
    const cur = R.queue[R.idx];
    try { await API.patchImage(p.id, cur.id, { status: "fix" }); } catch (e) { return err(e); }
    toast(`"${cur.filename}" sent back for a fix.`, "ok");
    R.queue.splice(R.idx, 1);
    if (!R.queue.length) {
      toast("No more approved images.", "ok");
      nav("overview");
      return;
    }
    if (R.idx >= R.queue.length) R.idx = R.queue.length - 1;
    R.render();
  }

  // remove the selected box right here — the quick fix for an obvious false positive
  async function removeSelected() {
    const selId = R.viewer.selectedId();
    const a = R.anns.find(x => x.id === selId);
    if (!a || mode !== "review") return;
    const rest = R.anns.filter(x => x.id !== selId).map(x => ({ class_id: x.class_id, kind: x.kind, data: x.data,
      source: x.source, confidence: x.confidence, origin: x.origin || "", uid: x.uid || null }));
    try { await API.saveAnnotations(p.id, R.im.id, rest, R.anns.map(x => x.id)); }
    catch (e) {
      if (e.status === 409) { toast(e.message); return R.render(); }
      return err(e);
    }
    try { R.anns = await API.annotations(p.id, R.im.id); } catch (_) { R.anns = R.anns.filter(x => x.id !== selId); }
    R.shownAnnIds = R.anns.map(x => x.id);
    R.viewer.select(null);
    const cnt = $("#qrCount"); if (cnt) cnt.textContent = `${R.anns.length} annotation(s)`;
    R.viewer.renderChips(); R.viewer.draw();
  }

  // the buttons that depend on the mode: review → member filter, approve all, accept, reject; approved → send back
  function wire() {
    $("#qrDelete").onclick = removeSelected;
    if (mode === "review") {
      $$("#qrMembers [data-member]").forEach(b => b.onclick = () => { setHandoff("review", { mode, member: b.dataset.member || null }); viewQuickReview(); });
      $("#qrApproveAll") && ($("#qrApproveAll").onclick = async () => {
        const n = R.fromMember[R.onlyMember];
        if (!confirm(`Approve all ${n} image(s) ${R.onlyMember} handed over, without looking at each one?`)) return;
        try {
          const members = await API.teamMembers();
          const r = await API.teamApproveAll(p.id, { member_id: members.find(m => m.name === R.onlyMember && m.status !== "revoked")?.id
            ?? members.find(m => m.name === R.onlyMember).id });
          toast(`✓ Approved ${r.approved} image(s) from ${R.onlyMember}.`, "ok");
        } catch (e) { return err(e); }
        setHandoff("review", { mode }); viewQuickReview();
      });
      $("#qrAccept").onclick = () => decide("approved");
      $("#qrReject").onclick = () => decide("fix");
    } else {
      $("#qrRevert").onclick = () => revert();
    }
  }

  return { decide, revert, removeSelected, wire };
}
