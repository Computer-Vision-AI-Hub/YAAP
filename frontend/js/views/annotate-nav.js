/* ── moving between images: Prev / Next, ← / →, and loading an image into the editor.
   createAnnotateNav(A) owns nothing — the position is S.curImage, the image being edited is A.saver.image().
   */
function createAnnotateNav(A) {
  const { p, mode, isCls } = A;
  async function go(i) {
    if (!A.saver.labelPendingShape()) return;
    if (!(await A.saver.save())) {      // never walk away from edits the server didn't take
      toast("Couldn't save this image — staying on it. YAAP keeps retrying; check that the server is running.", "err", 8000);
      return;
    }
    if (i < 0) return;
    if (i >= S.images.length) { await A.saver.leave(); return; }
    S.curImage = i;
    await loadImage();
  }

  // the reviewer's (or the rule check's) note on this image — what to fix; a team member's note comes with the assignment
  function showReviewNote(im) {
    const rn = $("#edReviewNote");
    if (!rn) return;
    const text = im.review_note ? `✎ Reviewer's note: ${im.review_note}`
      : im.status === "approved" ? "✓ Approved — any change sends it back to Review" : "";
    rn.hidden = !text; rn.textContent = text; rn.title = text;
  }

  async function loadImage() {
    const im = S.images[S.curImage];
    A.saver.setImage(im);
    $("#edFn").textContent = im.filename;
    $("#imgPos").textContent = `${S.curImage + 1}/${S.images.length}`;
    const tn = $("#edTeamNote");
    if (tn) {
      const text = mode.teamNote(im);
      tn.hidden = !text; tn.textContent = text; tn.title = text;
    }
    showReviewNote(im);
    const warnEl = $("#edAnnotatedWarn");
    if (warnEl) warnEl.hidden = !(A.warnIfAnnotated && im.status !== "new");
    let el, anns;
    try {
      [el, anns] = await Promise.all([
        new Promise((res, rej) => {
          const x = new Image(); x.onload = () => res(x);
          x.onerror = () => rej(new Error(`The browser can't display “${im.filename}” — re-upload it as JPEG or PNG.`));
          x.src = API.imageUrl(p.id, im.id);
        }),
        API.annotations(p.id, im.id),
      ]);
    } catch (e) { return err(e); }
    if (A.saver.image() !== im) return;          // moved on while this one was loading
    A.saver.loaded(anns);
    A.editor.load(el, anns, im.id);             // undo history is kept per image while the editor is open
    A.syncUndoButtons();
    $("#edHud").textContent = `${im.width}×${im.height}px`;
    A.decisions.renderApprove(); A.decisions.renderReject(); A.decisions.renderMarkEmpty();
    A.side.renderSide();
    A.walk.renderProposalsBtn();
    if (im.proposal_count > 0 && !isCls) A.walk.startProposalWalk();     // objects waiting for a class → ask right away
  }

  $("#prevImg").onclick = () => go(S.curImage - 1);
  $("#nextImg").onclick = () => go(S.curImage + 1);
  window.onkeydown = e => {
    if (e.target.matches("input,textarea,[contenteditable]")) return;
    if (e.key === "ArrowLeft") go(S.curImage - 1);
    if (e.key === "ArrowRight") go(S.curImage + 1);
  };

  return { go, loadImage, showReviewNote };
}
