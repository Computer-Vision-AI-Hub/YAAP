/* ── test model: run inference over a version's test-split images ──── */
async function viewTestModel() {
  const seq = S.navSeq;
  const p = S.project;
  let versions = [], models;
  try { [versions, models] = await Promise.all([API.versions(p.id), API.models(p.id, p.task_type)]); }
  catch (e) { return err(e); }
  if (seq !== S.navSeq) return;
  const ready = versions.filter(v => v.status === "ready");
  const verOpts = ready.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("")
    || `<option value="">No versions yet — use Generate</option>`;
  const modelOpts = [
    ...models.weights.map(w => `<option value="weight:${w.id}">★ ${esc(w.name)} (${w.source})</option>`),
    ...models.pretrained.map(m => `<option value="${m}">${modelLabel(m, models.downloaded)}</option>`),
    ...(models.rtdetr || []).map(m => `<option value="${m}">${modelLabel(m, models.downloaded, " (RT-DETR)")}</option>`),
    ...(models.rfdetr_available ? models.rfdetr : []).map(m => `<option value="${m}">${m} (RF-DETR)</option>`),
  ].join("");

  $("#stage").innerHTML = `<div class="stage-pad max-width-980">
    ${groupTabs(TRAIN_TABS, "testmodel")}
    <h1 class="page">Test model</h1>
    <p class="sub">Pick a dataset version and a model — its own trained job, an uploaded
      weights file, or a pretrained alias — and run it over that version's test-split
      images to eyeball how it's doing. Nothing here is saved; it's pure visualization.</p>
    <div class="card">
      <div class="grid2">
        <div><label class="fld">Dataset version (uses its test split)</label>
          <select class="input" id="tmVer">${verOpts}</select></div>
        <div><label class="fld">Model</label>
          <select class="input" id="tmModel">${modelOpts}</select></div>
        <div><label class="fld">Confidence threshold</label>
          <input class="input" id="tmConf" type="number" min="0.05" max="0.95" step="0.05" value="0.4"></div>
        <div><label class="fld">IoU threshold</label>
          <input class="input" id="tmIou" type="number" min="0.05" max="0.95" step="0.05" value="0.5"></div>
        <div><label class="fld">Images to test</label>
          <input class="input" id="tmLimit" type="number" min="1" max="100" value="50"></div>
      </div>
      <div class="row mt-16">
        <button class="btn primary" id="tmGo" ${ready.length ? "" : "disabled"}>▶ Run test</button>
        ${ready.length ? "" : `<span class="chip warn">Generate a dataset version first</span>`}
        <span class="chip mono" id="tmStatus"></span>
      </div>
    </div>
    <h3 class="sect">Bring your own weights</h3>
    <div class="card row">
      <input type="file" id="wtFile" accept=".pt" class="input flex-1">
      <button class="btn" id="wtGo">Upload .pt</button>
    </div>

    <div class="row mt-20" id="tmToggles" style="display:none">
      <label class="fld m-0"><input type="checkbox" id="tmShowBoxes" checked> Show boxes</label>
      <label class="fld m-0"><input type="checkbox" id="tmShowLabels" checked> Show labels</label>
    </div>
    <div class="al-grid mt-12" id="tmPreview"></div>
    <div class="row justify-center mt-14">
      <button class="btn" id="tmLoadMore" hidden>Load more</button>
    </div>

    <div class="tm-powered">
      <img src="/static/img/cvaih-logo.png" alt="ComputerVisionAIHub">
      <span>Powered by ComputerVisionAIHub</span>
    </div>
  </div>`;

  $("#wtGo").onclick = async () => {
    const f = $("#wtFile").files[0];
    if (!f) return;
    try { await API.uploadWeight(f, p.task_type, p.id); toast("Weights uploaded.", "ok"); viewTestModel(); }
    catch (e) { err(e); }
  };

  $("#tmShowBoxes").onchange = () => $("#tmPreview").classList.toggle("hide-boxes", !$("#tmShowBoxes").checked);
  $("#tmShowLabels").onchange = () => $("#tmPreview").classList.toggle("hide-labels", !$("#tmShowLabels").checked);
  enableFrameViewer($("#tmPreview"));

  let total = 0, shownSoFar = 0;
  function card(im) {
    const shapes = annotationShapesSvg(im.predictions, p.classes, im.width);
    return `<div class="al-card" data-id="${im.id}">
      <div class="al-frame"><svg viewBox="0 0 ${im.width} ${im.height}" preserveAspectRatio="xMidYMid meet">
        <image href="${API.imageUrl(p.id, im.id)}" width="${im.width}" height="${im.height}"></image>
        ${shapes}
      </svg></div>
      <div class="al-meta">
        <span class="mono" title="${esc(im.filename)}">${esc(im.filename)}</span>
        <span class="mono">${im.predictions.length} pred.</span>
      </div>
    </div>`;
  }

  async function runPage(offset) {
    const body = {
      version_id: +$("#tmVer").value, model_name: $("#tmModel").value,
      conf: +$("#tmConf").value, iou: +$("#tmIou").value,
      limit: +$("#tmLimit").value, offset,
    };
    const r = await API.testModel(p.id, body);
    total = r.test_split_total;
    shownSoFar = offset + r.shown;
    const host = $("#tmPreview");
    if (offset === 0) host.innerHTML = "";
    host.insertAdjacentHTML("beforeend", r.images.map(card).join(""));
    $("#tmToggles").style.display = r.images.length ? "flex" : "none";
    $("#tmLoadMore").hidden = shownSoFar >= total;
    if (!r.images.length && offset === 0) {
      host.innerHTML = `<div class="empty gridcol-1--1">
        ${r.skipped.length ? "Every image in this batch failed to run — check the model/weights." : "Nothing to show."}</div>`;
    }
    if (r.skipped.length) toast(`${r.skipped.length} image(s) skipped (missing file or inference error).`, "");
  }

  $("#tmGo").onclick = async () => {
    if (!$("#tmVer").value) return toast("Generate a dataset version first.", "err");
    const btn = $("#tmGo"); btn.disabled = true;
    $("#tmStatus").textContent = "running…";
    try { await runPage(0); }
    catch (e) { err(e); }
    $("#tmStatus").textContent = ""; btn.disabled = false;
  };
  $("#tmLoadMore").onclick = async () => {
    const btn = $("#tmLoadMore"); btn.disabled = true;
    try { await runPage(shownSoFar); } catch (e) { err(e); }
    btn.disabled = false;
  };
}
