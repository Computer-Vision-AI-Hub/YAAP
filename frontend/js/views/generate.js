/* ── generate (preprocess + augment + version) ────────────────────── */
const AUG_DEFS = [
  ["hflip", "Horizontal flip", "check"], ["vflip", "Vertical flip", "check"],
  ["rotate90", "Rotate 90°", "check"], ["rotate", "Rotate ±deg", "range", 0, 45, 1],
  ["shear", "Shear ±deg", "range", 0, 25, 1],
  ["brightness", "Brightness", "range", 0, 0.6, 0.05], ["contrast", "Contrast", "range", 0, 0.6, 0.05],
  ["hue", "Hue shift", "range", 0, 0.3, 0.02], ["saturation", "Saturation", "range", 0, 0.6, 0.05],
  ["blur", "Blur", "range", 0, 1, 0.1], ["noise", "Noise", "range", 0, 1, 0.1],
  ["cutout", "Cutout", "range", 0, 1, 0.1], ["clahe", "CLAHE", "check"], ["gray_p", "Random grayscale", "check"],
];

async function viewGenerate() {
  const p = S.project;
  $("#stage").innerHTML = `<div class="stage-pad max-width-760">
    ${groupTabs(DATASET_TABS, "generate")}
    <h1 class="page">Generate dataset version</h1>
    <p class="sub">Creates a frozen, ultralytics-ready snapshot: split into train/val/test,
      preprocessed, augmented (train split only — val/test always stay clean) and packaged
      with a <span class="mono">data.yaml</span> — ready for <span class="mono">yolo train</span>.</p>

    <div class="card">
      <label class="fld mt-0"><input type="checkbox" id="genApproved" checked>
        Only include <span class="color-blue">approved</span> images — verify annotations in
        the Review tab first</label>
      ${p.task_type === "classify" ? "" : `
      <h3 class="sect">Export format</h3>
      <select class="input" id="genFormat" style="max-width:360px">
        <option value="yolo">YOLO — data.yaml + txt labels, for YOLO / RT-DETR via ultralytics</option>
        <option value="coco">YOLO + COCO — adds _annotations.coco.json per split, for RF-DETR / HuggingFace / detectron2 (still trainable in-platform)</option>
      </select>`}
      <h3 class="sect">Split</h3>
      <div class="row">
        <div class="flex-1"><label class="fld">Train %</label><input class="input" id="spTrain" type="number" value="70" min="0" max="100"></div>
        <div class="flex-1"><label class="fld">Valid %</label><input class="input" id="spVal" type="number" value="20" min="0" max="100"></div>
        <div class="flex-1"><label class="fld">Test %</label><input class="input" id="spTest" type="number" value="10" min="0" max="100"></div>
      </div>
      <div id="pinNote" class="sub m-8-0-0" hidden></div>
      <h3 class="sect">Preprocess</h3>
      <div class="row">
        <div class="flex-1"><label class="fld">Resize (px, 0 = keep)</label><input class="input" id="ppSize" type="number" value="640"></div>
        <div class="flex-1"><label class="fld">Fit mode</label>
          <select class="input" id="ppMode"><option value="stretch">Stretch</option><option value="letterbox">Letterbox (pad)</option></select></div>
        <div class="flex-1"><label class="fld">Grayscale</label><select class="input" id="ppGray"><option value="">No</option><option value="1">Yes</option></select></div>
      </div>
      <h3 class="sect">Augmentation — applied to the train split</h3>
      <div class="row"><label class="fld m-0">Outputs per training image</label>
        <input class="input" id="augMult" type="number" value="3" min="1" max="10" style="width:80px"></div>
      <div class="mt-8" id="augOps">
        ${AUG_DEFS.map(d => d[2] === "check"
          ? `<div class="aug-op"><span>${d[1]}</span><span></span><input type="checkbox" data-op="${d[0]}"></div>`
          : `<div class="aug-op"><span>${d[1]}</span>
               <input type="range" data-op="${d[0]}" min="${d[3]}" max="${d[4]}" step="${d[5]}" value="0">
               <span class="val">0</span></div>`).join("")}
      </div>
      <div class="row mt-14">
        <select class="input" id="pvImage" style="max-width:280px"></select>
        <button class="btn" id="pvGo">Preview augmentations</button>
      </div>
      <img id="augPreview" alt="augmentation preview">

      <label class="fld mt-20"><input type="checkbox" id="showSnippet">
        Show a matching <span class="mono">model.train()</span> snippet with ultralytics'
        built-in augmentation disabled for whatever's enabled above — avoids double-augmenting</label>
      <div id="snippetBox" style="display:none">
        <div class="row justify-flex-end mb-6">
          <button class="btn small" id="snippetCopy">Copy</button>
        </div>
        <pre class="logbox" id="snippetText" style="max-height:none"></pre>
      </div>

      <div class="row mt-20">
        <input class="input" id="verName" placeholder="Version name (optional)" style="max-width:220px">
        <button class="btn primary" id="verGo">⚙ Generate version</button>
      </div>
    </div></div>`;

  // Images pinned to a split (an imported train/ valid/ test/ folder) keep it — the ratios only split the
  // rest. An export with only train/ would otherwise give a version without val/test, silently.
  async function renderPins() {
    let ims = [];
    try { ims = await API.images(p.id); } catch (_) { return; }
    const pins = { train: 0, val: 0, test: 0 };
    ims.forEach(im => { if (im.split in pins) pins[im.split]++; });
    const n = pins.train + pins.val + pins.test, note = $("#pinNote");
    if (!note) return;
    note.hidden = !n;
    if (!n) return;
    note.innerHTML = `⚠ ${n} of ${ims.length} image(s) keep the split they were imported with
      (train ${pins.train} · val ${pins.val} · test ${pins.test}) — these % only split the other ${ims.length - n}.
      <button class="btn small ghost" id="pinClear">Re-split everything</button>`;
    $("#pinClear").onclick = async () => {
      if (!confirm(`Forget the imported split of ${n} image(s), so the % above apply to all images?`)) return;
      try { await API.clearSplits(p.id); toast("Imported splits cleared.", "ok"); renderPins(); } catch (e) { err(e); }
    };
  }
  renderPins();

  // Split %s always add up to 100: editing one rebalances the other two,
  // keeping their ratio to each other.
  const spIds = ["#spTrain", "#spVal", "#spTest"];
  spIds.forEach(id => $(id).onchange = () => {
    const el = $(id);
    const v = Math.max(0, Math.min(100, Math.round(+el.value || 0)));
    el.value = v;
    const [a, b] = spIds.filter(o => o !== id).map(o => $(o));
    const rest = 100 - v, oa = +a.value || 0, ob = +b.value || 0;
    const na = oa + ob ? Math.round(rest * oa / (oa + ob)) : Math.round(rest / 2);
    a.value = na;
    b.value = rest - na;
  });

  $$("#augOps input[type=range]").forEach(r =>
    r.oninput = () => { r.parentElement.querySelector(".val").textContent = r.value; renderSnippet(); });
  $$("#augOps input[type=checkbox]").forEach(c => c.onchange = renderSnippet);
  $("#ppSize").oninput = renderSnippet;
  $("#verName").oninput = renderSnippet;
  $("#showSnippet").onchange = renderSnippet;
  $("#snippetCopy").onclick = () => {
    navigator.clipboard.writeText($("#snippetText").textContent);
    toast("Snippet copied.", "ok");
  };

  try {
    S.images = await API.images(p.id);
    $("#pvImage").innerHTML = S.images.map(im => `<option value="${im.id}">${esc(im.filename)}</option>`).join("");
  } catch (e) { err(e); }

  const collectOps = () => {
    const ops = {};
    $$("#augOps [data-op]").forEach(el => {
      const v = el.type === "checkbox" ? el.checked : +el.value;
      if (v) ops[el.dataset.op] = v;
    });
    return ops;
  };

  function buildSnippet() {
    const ops = collectOps();
    const disableKeys = new Set();
    Object.keys(ops).forEach(k => (AUG_OVERLAP[k] || []).forEach(uk => disableKeys.add(uk)));
    const imgsz = +$("#ppSize").value || 640;
    const name = ($("#verName").value || "train").trim().replace(/\s+/g, "_") || "train";

    const lines = ["data=DATA_YAML", "epochs=100", "batch=8", "patience=6",
      `imgsz=${imgsz}`, 'project="runs"', `name="${name}"`];
    if (disableKeys.size) {
      lines.push("# ultralytics' built-in augmentation disabled — already applied by YAAP's Generate step");
      for (const k of disableKeys) lines.push(`${k}=${k === "auto_augment" ? "None" : 0}`);
    }
    const body = lines.map(l => l.startsWith("#") ? `    ${l}` : `    ${l},`).join("\n");
    return `from ultralytics import YOLO\n\n` +
      `DATA_YAML = "<copy the path shown for this version in the Versions tab>"\n\n` +
      `model = YOLO("yolo26s.pt")\nresults = model.train(\n${body}\n)`;
  }

  function renderSnippet() {
    const show = $("#showSnippet").checked;
    $("#snippetBox").style.display = show ? "block" : "none";
    if (show) $("#snippetText").textContent = buildSnippet();
  }

  $("#pvGo").onclick = async () => {
    if (!S.images.length) return toast("Upload images first.", "err");
    try {
      const url = await API.augPreview(p.id, { image_id: +$("#pvImage").value, ops: collectOps(), count: 4 });
      const img = $("#augPreview"); img.src = url; img.style.display = "block";
    } catch (e) { err(e); }
  };

  $("#verGo").onclick = async () => {
    try {
      await API.createVersion(p.id, {
        name: $("#verName").value,
        format: $("#genFormat")?.value || "yolo",
        splits: { train: +$("#spTrain").value, val: +$("#spVal").value, test: +$("#spTest").value },
        preprocess: { resize: +$("#ppSize").value, mode: $("#ppMode").value, grayscale: !!$("#ppGray").value },
        augment: { multiplier: +$("#augMult").value, ops: collectOps() },
        approved_only: $("#genApproved").checked,
      });
      toast("Version is building — check the Versions tab.", "ok");
      nav("versions");
    } catch (e) { err(e); }
  };
}
