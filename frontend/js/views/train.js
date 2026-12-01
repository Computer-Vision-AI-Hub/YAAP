/* ── ultralytics train() hyperparameters + built-in augmentation ─────
   https://docs.ultralytics.com/modes/train/#train-settings
   https://docs.ultralytics.com/modes/train/#augmentation-settings
   Every row is opt-in — unchecked/"(default)" means the key is simply not
   sent, so ultralytics' own default applies. Types:
     num       — checkbox "override" + number input
     opt-select — checkbox "override" + a fixed choice of strings
     bool3     — a single tri-state select: (default) / On / Off           */
const TRAIN_HYPERPARAMS = [
  ["optimizer", "Optimizer", "opt-select", ["auto", "SGD", "Adam", "Adamax", "AdamW", "NAdam", "RAdam", "RMSProp"]],
  ["lr0", "Initial LR (lr0)", "num", 0.01, 0, 1, 0.0001],
  ["lrf", "Final LR fraction (lrf)", "num", 0.01, 0, 1, 0.0001],
  ["momentum", "Momentum", "num", 0.937, 0, 1, 0.001],
  ["weight_decay", "Weight decay", "num", 0.0005, 0, 1, 0.0001],
  ["warmup_epochs", "Warmup epochs", "num", 3.0, 0, 20, 0.5],
  ["warmup_momentum", "Warmup momentum", "num", 0.8, 0, 1, 0.01],
  ["warmup_bias_lr", "Warmup bias LR", "num", 0.1, 0, 1, 0.01],
  ["box", "Box loss gain", "num", 7.5, 0, 20, 0.1],
  ["cls", "Class loss gain", "num", 0.5, 0, 20, 0.1],
  ["dfl", "DFL loss gain", "num", 1.5, 0, 20, 0.1],
  ["label_smoothing", "Label smoothing", "num", 0.0, 0, 1, 0.01],
  ["nbs", "Nominal batch size", "num", 64, 1, 256, 1],
  ["close_mosaic", "Close mosaic — last N epochs", "num", 10, 0, 100, 1],
  ["mask_ratio", "Mask downsample ratio (segment)", "num", 4, 1, 16, 1],
  ["dropout", "Dropout (classify)", "num", 0.0, 0, 1, 0.05],
  ["cos_lr", "Cosine LR schedule", "bool3"],
  ["overlap_mask", "Overlap masks (segment)", "bool3"],
  ["amp", "Automatic mixed precision", "bool3"],
  ["multi_scale", "Multi-scale training", "bool3"],
  ["val", "Validate during training", "bool3"],
];

// Maps a YAAP Generate-step augmentation op to the ultralytics train()
// kwarg(s) it overlaps with — used both to render this box and to build the
// "disable what YAAP already did" snippet in the Generate view.
const AUG_OVERLAP = {
  hflip: ["fliplr"], vflip: ["flipud"], rotate90: ["degrees"], rotate: ["degrees"],
  shear: ["shear"], brightness: ["hsv_v"], contrast: ["hsv_v"], hue: ["hsv_h"],
  saturation: ["hsv_s"], cutout: ["erasing"],
};

// Model families offered on the Google Colab tab — same ultralytics train()
// call shape either way, just a different Model subclass + pretrained alias.
const COLAB_MODELS = {
  yolo: { label: "YOLO", importClass: "YOLO", weights: "yolo26s.pt",
    guideUrl: "https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb",
    guideLabel: "Open Ultralytics' Colab notebook ↗" },
  rtdetr: { label: "RT-DETR", importClass: "RTDETR", weights: "rtdetr-l.pt",
    guideUrl: "https://docs.ultralytics.com/models/rtdetr",
    guideLabel: "Open Ultralytics' RT-DETR guide ↗" },
};

const TRAIN_AUG_DEFS = [
  ["hsv_h", "HSV — Hue", "num", 0.015, 0, 1, 0.001],
  ["hsv_s", "HSV — Saturation", "num", 0.7, 0, 1, 0.01],
  ["hsv_v", "HSV — Value", "num", 0.4, 0, 1, 0.01],
  ["degrees", "Rotation ± deg", "num", 0.0, 0, 180, 1],
  ["translate", "Translate", "num", 0.1, 0, 1, 0.01],
  ["scale", "Scale gain", "num", 0.5, 0, 1, 0.01],
  ["shear", "Shear ± deg", "num", 0.0, 0, 180, 1],
  ["perspective", "Perspective", "num", 0.0, 0, 0.001, 0.0001],
  ["flipud", "Flip up-down probability", "num", 0.0, 0, 1, 0.05],
  ["fliplr", "Flip left-right probability", "num", 0.5, 0, 1, 0.05],
  ["bgr", "BGR channel-swap probability", "num", 0.0, 0, 1, 0.05],
  ["mosaic", "Mosaic probability", "num", 1.0, 0, 1, 0.05],
  ["mixup", "MixUp probability", "num", 0.0, 0, 1, 0.05],
  ["cutmix", "CutMix probability", "num", 0.0, 0, 1, 0.05],
  ["copy_paste", "Copy-paste probability", "num", 0.0, 0, 1, 0.05],
  ["copy_paste_mode", "Copy-paste mode", "opt-select", ["flip", "mixup"]],
  ["auto_augment", "Auto augment (classify)", "opt-select", ["randaugment", "autoaugment", "augmix", "none"]],
  ["erasing", "Random erasing probability", "num", 0.4, 0, 1, 0.05],
  ["crop_fraction", "Crop fraction (classify)", "num", 1.0, 0.1, 1, 0.05],
];

function renderHpRow([key, label, type, ...rest]) {
  if (type === "bool3") {
    return `<div class="hp-op"><span>${label}</span>
      <select class="input" data-hp="${key}">
        <option value="">(default)</option><option value="1">On</option><option value="0">Off</option>
      </select></div>`;
  }
  if (type === "opt-select") {
    const [opts] = rest;
    return `<div class="hp-op"><label><input type="checkbox" data-hpov="${key}">${esc(label)}</label>
      <select class="input" data-hp="${key}" disabled>${opts.map(o => `<option value="${o}">${o}</option>`).join("")}</select></div>`;
  }
  const [def, min, max, step] = rest;
  return `<div class="hp-op"><label><input type="checkbox" data-hpov="${key}">${esc(label)}</label>
    <input class="input" type="number" data-hp="${key}" value="${def}" min="${min}" max="${max}" step="${step}" disabled></div>`;
}

function wireHpRows(host) {
  $$("[data-hpov]", host).forEach(cb => cb.onchange = () => {
    const inp = $(`[data-hp="${cb.dataset.hpov}"]`, host);
    inp.disabled = !cb.checked;
  });
}

function collectTrainExtra(host) {
  const extra = {};
  [...TRAIN_HYPERPARAMS, ...TRAIN_AUG_DEFS].forEach(([key, , type]) => {
    if (type === "bool3") {
      const sel = $(`[data-hp="${key}"]`, host);
      if (sel && sel.value !== "") extra[key] = sel.value === "1";
    } else {
      const cb = $(`[data-hpov="${key}"]`, host);
      if (cb && cb.checked) {
        const el = $(`[data-hp="${key}"]`, host);
        if (key === "auto_augment" && el.value === "none") extra[key] = null;
        else extra[key] = el.tagName === "SELECT" ? el.value : +el.value;
      }
    }
  });
  return extra;
}

/* ── train ────────────────────────────────────────────────────────── */
async function viewTrain() {
  const seq = S.navSeq;
  const p = S.project;
  let versions = [], models;
  try { [versions, models] = await Promise.all([API.versions(p.id), API.models(p.id, p.task_type)]); }
  catch (e) { return err(e); }
  if (seq !== S.navSeq) return;
  const ready = versions.filter(v => v.status === "ready");
  const verOpts = ready.map(v => `<option value="${v.id}">${esc(v.name)}</option>`).join("")
    || `<option value="">No versions yet — use Generate</option>`;

  $("#stage").innerHTML = `<div class="stage-pad max-width-820">
    ${groupTabs(TRAIN_TABS, "train")}
    <h1 class="page">Train</h1>
    <p class="sub">Three ways to train a model from a generated version: locally through this app, on a
      remote GPU machine over SSH, or on Google's free GPUs via Colab.</p>

    <div class="row mb-16" id="trainTabs">
      <button class="btn small primary" data-tab="local">🖥 Local train</button>
      <button class="btn small ghost" data-tab="ssh"><span class="ico-white">🔌</span> SSH</button>
      <button class="btn small ghost" data-tab="colab">☁ Google Colab</button>
    </div>

    <div id="trainLocalPane">
      <div class="card">
        <div class="grid2">
          <div><label class="fld">Dataset version</label>
            <select class="input" id="trVer">${verOpts}</select></div>
          <div><label class="fld">Architecture / starting weights</label>
            <select class="input" id="trArch">
              ${models.pretrained.map(m => `<option value="${m}" ${m === "yolo11n.pt" ? "selected" : ""}>${modelLabel(m, models.downloaded)}</option>`).join("")}
              ${(models.rtdetr || []).map(m => `<option value="${m}">${modelLabel(m, models.downloaded, " (RT-DETR)")}</option>`).join("")}
              ${models.weights.map(w => `<option value="weight:${w.id}">★ ${esc(w.name)}</option>`).join("")}
            </select></div>
          <div><label class="fld">Epochs</label><input class="input" id="trEpochs" type="number" value="100"></div>
          <div><label class="fld">Image size</label><input class="input" id="trImgsz" type="number" value="640"></div>
          <div><label class="fld">Batch</label><input class="input" id="trBatch" type="number" value="16"></div>
          <div><label class="fld" title="Stop early if val loss hasn't improved for this many epochs. 0 disables early stopping.">Patience</label>
            <input class="input" id="trPatience" type="number" value="10" min="0"></div>
          <div><label class="fld">Device</label>
            <select class="input" id="trDevice"><option value="auto">auto (GPU if available)</option>
              <option value="cpu">cpu</option><option value="cuda:0">cuda:0</option></select></div>
        </div>

        <details class="hp-details" id="trHpDetails">
          <summary>Optional hyperparameters &amp; augmentations (ultralytics <span class="mono">train()</span> settings)</summary>
          <div class="hp-body">
            <p class="sub m-4-0-12">Everything here is opt-in — leave a row untouched and
              ultralytics uses its own default. If you already augmented this version in <b>Generate</b>,
              turn the matching rows below off to avoid double-augmenting.</p>
            <h3 class="sect mt-0">Hyperparameters</h3>
            <div class="hp-grid">${TRAIN_HYPERPARAMS.map(renderHpRow).join("")}</div>
            <h3 class="sect">Built-in augmentation</h3>
            <div class="hp-grid">${TRAIN_AUG_DEFS.map(renderHpRow).join("")}</div>
          </div>
        </details>

        <div class="row mt-16">
          <button class="btn primary" id="trGo" ${ready.length ? "" : "disabled"}>▶ Start training</button>
          ${ready.length ? "" : `<span class="chip warn">Generate a dataset version first</span>`}
        </div>
      </div>
    </div>

    <div id="trainSshPane" hidden>
      <div class="card">
        <h3 class="sect mt-0">🔌 Remote GPU over SSH</h3>
        <p class="sub mb-6">Trains on another machine; log, stop and results stay here.
          Key-based auth only (no passwords) — hosts from <span class="mono">~/.ssh/config</span> work too.</p>
        <details class="hp-details" id="sshHowto">
          <summary>First-time setup — remote computer, SSH key, test</summary>
          <div class="hp-body">
            <p class="sub m-4-0-4"><b>1. On the remote (GPU) computer</b> — SSH server, then a Python
              environment with PyTorch (CUDA) and ultralytics, and its IP address:</p>
            <pre class="logbox ssh-howto">sudo apt update
sudo apt install -y openssh-server rsync python3-venv
sudo systemctl enable --now ssh
python3 -m venv ~/yaap-env
~/yaap-env/bin/pip install -U pip
~/yaap-env/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
~/yaap-env/bin/pip install ultralytics
~/yaap-env/bin/python -c "import torch; print(torch.cuda.is_available())"   # must print True
hostname -I                                                                 # its IP address</pre>
            <p class="sub m-10-0-4"><b>2. On this computer</b> (the one running YAAP) — a key
              <i>without</i> a passphrase (YAAP can't type one), copied to the remote once (asks its password one last time):</p>
            <pre class="logbox ssh-howto">ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519
ssh-copy-id -i ~/.ssh/id_ed25519.pub user@192.168.x.x
ssh -o BatchMode=yes user@192.168.x.x true && echo OK                       # must print OK, no password</pre>
            <p class="sub m-10-0-0"><b>3. Here</b> — fill <i>Host</i> (the IP) and <i>User</i>, leave
              <i>Identity file</i> empty for <span class="mono">~/.ssh/id_ed25519</span>, then <b>Test connection</b>.
              YAAP reads your <span class="mono">~/.ssh</span> folder (read-only) and remembers the remote's host key itself.
              <i>Permission denied (publickey)</i> = the key wasn't copied, has a passphrase, or your user id isn't
              1000 (see docker-compose.yml). Jetson: install PyTorch from NVIDIA's JetPack wheels instead of the pip line.</p>
          </div>
        </details>
        <div class="grid2">
          <div><label class="fld">Host</label><input class="input" id="sshHost" placeholder="192.168.1.50 or ssh-config alias"></div>
          <div><label class="fld">User</label><input class="input" id="sshUser"></div>
          <div><label class="fld">Port</label><input class="input" id="sshPort" type="number" value="22"></div>
          <div><label class="fld">Identity file (optional)</label><input class="input" id="sshKey" placeholder="~/.ssh/id_ed25519"></div>
          <div><label class="fld">Remote python</label><input class="input" id="sshPython" placeholder="~/yaap-env/bin/python"></div>
          <div><label class="fld">Remote work dir</label><input class="input" id="sshWorkdir" placeholder="~/yaap_jobs"></div>
        </div>
        <label class="fld display-flex gap-8 items-center"><input type="checkbox" id="sshCleanup">
          Delete remote job folder after download</label>
        <div class="row mt-10">
          <button class="btn small" id="sshTest">Test connection</button>
          <span class="mono fs-12" id="sshTestResult"></span>
        </div>
        <h3 class="sect">Training options</h3>
        <div class="grid2">
          <div><label class="fld">Dataset version</label><select class="input" id="sshVer">${verOpts}</select></div>
          <div><label class="fld">Architecture / starting weights</label>
            <select class="input" id="sshArch">
              ${models.pretrained.map(m => `<option ${m === "yolo11n.pt" ? "selected" : ""}>${m}</option>`).join("")}
              ${(models.rtdetr || []).map(m => `<option value="${m}">${m} (RT-DETR)</option>`).join("")}
              ${models.weights.map(w => `<option value="weight:${w.id}">★ ${esc(w.name)}</option>`).join("")}
            </select></div>
          <div><label class="fld">Epochs</label><input class="input" id="sshEpochs" type="number" value="100"></div>
          <div><label class="fld">Image size</label><input class="input" id="sshImgsz" type="number" value="640"></div>
          <div><label class="fld">Batch</label><input class="input" id="sshBatch" type="number" value="16"></div>
          <div><label class="fld">Patience</label><input class="input" id="sshPatience" type="number" value="10" min="0"></div>
          <div><label class="fld">Device</label>
            <select class="input" id="sshDevice"><option value="auto">auto (GPU if available)</option>
              <option value="cpu">cpu</option><option value="cuda:0">cuda:0</option></select></div>
        </div>
        <details class="hp-details" id="sshHpDetails">
          <summary>Optional hyperparameters &amp; augmentations (ultralytics <span class="mono">train()</span> settings)</summary>
          <div class="hp-body">
            <p class="sub m-4-0-12">Everything here is opt-in — leave a row untouched and
              ultralytics uses its own default. If you already augmented this version in <b>Generate</b>,
              turn the matching rows below off to avoid double-augmenting.</p>
            <h3 class="sect mt-0">Hyperparameters</h3>
            <div class="hp-grid">${TRAIN_HYPERPARAMS.map(renderHpRow).join("")}</div>
            <h3 class="sect">Built-in augmentation</h3>
            <div class="hp-grid">${TRAIN_AUG_DEFS.map(renderHpRow).join("")}</div>
          </div>
        </details>

        <div class="row mt-16">
          <button class="btn primary" id="sshGo" ${ready.length ? "" : "disabled"}>▶ Start training on SSH host</button>
          ${ready.length ? "" : `<span class="chip warn">Generate a dataset version first</span>`}
        </div>
      </div>
    </div>

    <div id="trainColabPane" hidden>
      <div class="card train-colab">
        <h3 class="sect mt-0 color-red">☁ Not local — runs on Google's servers</h3>
        <p class="sub mb-14">This path uploads your dataset to Google Colab and trains
          on Google's GPU, not this machine. Everything else in YAAP stays local by design — this is the
          one deliberate exception, so it's marked clearly instead of blending in.</p>
        <label class="fld mt-0">Model</label>
        <div class="row mb-14" id="colabModelToggle">
          ${Object.entries(COLAB_MODELS).map(([k, m]) => `
            <button class="btn small ${k === "yolo" ? "primary" : "ghost"}" data-fam="${k}">${m.label}</button>`).join("")}
        </div>
        <label class="fld mt-0">Dataset version — download its zip from the Versions tab
          first, then upload/extract it in Colab</label>
        <select class="input" id="colabVer" style="max-width:320px">${verOpts}</select>
        <div class="row justify-space-between m-16-0-6 flex-wrap-wrap gap-8">
          <span class="fw-600 color-muted">Notebook template</span>
          <div class="row">
            <a class="btn small" id="colabGuideLink" target="_blank" rel="noopener"></a>
            <button class="btn small" id="colabCopy">Copy</button>
          </div>
        </div>
        <pre class="logbox" id="colabSnippet" style="max-height:none"></pre>
        <p class="sub mt-10 mb-0">🚧 Placeholder, based on the guide linked
          above — swap it for your own notebook code whenever you're ready to share it.</p>
      </div>
    </div>

    <h3 class="sect">Jobs</h3>
      <div id="jobList"></div>
      <div class="joblog-head" id="jobLogHead">
        <span class="mono fs-11" style="color:var(--muted)" id="jobLogTitle"></span>
        <button class="btn small" id="jobLogFull">⛶ Full screen</button>
      </div>
      <div class="logbox" id="jobLog" style="display:none"></div>
      <div class="row job-plots" id="jobPlots" style="display:none">
        <div class="flex-1 minw-260">
          <p class="sub m-12-0-4">Results <span class="plot-hint">· click to open full screen</span></p>
          <img id="jobPlotResults" alt="results.png" style="display:none">
        </div>
        <div class="flex-1 minw-260">
          <p class="sub m-12-0-4">Confusion matrix <span class="plot-hint">· click to open full screen</span></p>
          <img id="jobPlotConfusion" alt="confusion_matrix.png" style="display:none">
        </div>
      </div>
  </div>`;

  // each part wires itself (the functions below); the job list first — starting a run refreshes it
  const jobList = mountTrainJobs(p);
  wireTrainTabs();
  wireColab(ready);
  wireHpRows($("#trHpDetails"));
  wireHpRows($("#sshHpDetails"));
  wireLocalTrain(p, jobList.refresh);
  wireSshTrain(p, jobList.refresh);
  await jobList.refresh();
  S.jobPoll = setInterval(() => { jobList.refresh(); jobList.pollLog(); }, 3500);
}

// Local / SSH / Colab: one pane at a time.
function wireTrainTabs() {
  function setTrainTab(tab) {
    $$("#trainTabs [data-tab]").forEach(b => {
      const active = b.dataset.tab === tab;
      b.classList.toggle("primary", active);
      b.classList.toggle("ghost", !active);
    });
    $("#trainLocalPane").hidden = tab !== "local";
    $("#trainSshPane").hidden = tab !== "ssh";
    $("#trainColabPane").hidden = tab !== "colab";
  }
  $$("#trainTabs [data-tab]").forEach(b => b.onclick = () => setTrainTab(b.dataset.tab));
}

// Google Colab: a notebook snippet for the chosen version and model family (it uploads the data to Google).
function wireColab(ready) {
  let colabFamily = "yolo";
  function buildColabSnippet() {
    const fam = COLAB_MODELS[colabFamily];
    const v = ready.find(x => x.id === +$("#colabVer").value);
    const stem = (v ? v.name : "dataset").trim().replace(/\s+/g, "_") || "dataset";
    return `# Colab notebook template — see ${fam.guideUrl}
# 🚧 placeholder — replace with your own notebook code when ready.

!pip install ultralytics

from ultralytics import ${fam.importClass}

# Download this version's zip from YAAP's Versions tab, upload/extract it in
# Colab, then point this at the extracted data.yaml
DATA_YAML = "/content/${stem}/data.yaml"

model = ${fam.importClass}("${fam.weights}")
results = model.train(
    data=DATA_YAML,
    epochs=100,
    batch=8,
    patience=6,
    imgsz=640,
    project="runs",
    name="${stem}",
)`;
  }
  function renderColabSnippet() {
    const fam = COLAB_MODELS[colabFamily];
    $("#colabSnippet").textContent = buildColabSnippet();
    $("#colabGuideLink").href = fam.guideUrl;
    $("#colabGuideLink").textContent = fam.guideLabel;
  }
  $$("#colabModelToggle [data-fam]").forEach(b => b.onclick = () => {
    colabFamily = b.dataset.fam;
    $$("#colabModelToggle [data-fam]").forEach(x => {
      const active = x.dataset.fam === colabFamily;
      x.classList.toggle("primary", active);
      x.classList.toggle("ghost", !active);
    });
    renderColabSnippet();
  });
  $("#colabVer") && ($("#colabVer").onchange = renderColabSnippet);
  $("#colabCopy") && ($("#colabCopy").onclick = () => {
    navigator.clipboard.writeText($("#colabSnippet").textContent);
    toast("Snippet copied.", "ok");
  });
  renderColabSnippet();
}

// Local training on this machine.
function wireLocalTrain(p, refreshJobs) {
  $("#trGo").onclick = async () => {
    try {
      await API.train(p.id, {
        version_id: +$("#trVer").value, model_arch: $("#trArch").value,
        epochs: +$("#trEpochs").value, imgsz: +$("#trImgsz").value,
        batch: +$("#trBatch").value, patience: +$("#trPatience").value,
        device: $("#trDevice").value,
        extra: collectTrainExtra($("#trHpDetails")),
      });
      toast("Training started.", "ok"); refreshJobs();
    } catch (e) { err(e); }
  };
}

// Training on another GPU machine over SSH: settings, Test connection, start.
function wireSshTrain(p, refreshJobs) {
  const sshFields = { host: "#sshHost", user: "#sshUser", identity_file: "#sshKey",
    python: "#sshPython", workdir: "#sshWorkdir" };
  const readSsh = () => ({
    ...Object.fromEntries(Object.entries(sshFields).map(([k, s]) => [k, $(s).value.trim()])),
    port: +$("#sshPort").value || 22, cleanup: $("#sshCleanup").checked });
  API.sshSettings().then(s => {
    Object.entries(sshFields).forEach(([k, sel]) => { $(sel).value = s[k] || ""; });
    $("#sshPort").value = s.port; $("#sshCleanup").checked = !!s.cleanup;
  }).catch(() => {});
  $("#sshTest").onclick = async () => {
    const out = $("#sshTestResult");
    out.style.color = "var(--muted)"; out.textContent = "connecting…";
    try {
      const r = await API.sshTest(readSsh());
      out.style.color = r.ok ? "var(--teal)" : "var(--red)";
      out.textContent = r.ok
        ? `✓ torch ${r.torch} · ultralytics ${r.ultralytics} · ` +
          (r.cuda ? `CUDA: ${r.gpus.join(", ")}` : "⚠ CUDA not available")
        : `✗ ${r.error}`;
    } catch (e) { out.style.color = "var(--red)"; out.textContent = `✗ ${e.message || e}`; }
  };
  $("#sshGo").onclick = async () => {
    try {
      await API.saveSshSettings(readSsh());
      await API.train(p.id, {
        mode: "ssh", version_id: +$("#sshVer").value, model_arch: $("#sshArch").value,
        epochs: +$("#sshEpochs").value, imgsz: +$("#sshImgsz").value,
        batch: +$("#sshBatch").value, patience: +$("#sshPatience").value,
        device: $("#sshDevice").value,
        extra: collectTrainExtra($("#sshHpDetails")),
      });
      toast("SSH training started.", "ok"); refreshJobs();
    } catch (e) { err(e); }
  };
}

// The job list under the form: status, live log, result plots. → { refresh, pollLog } for the page's poll.
function mountTrainJobs(p) {
  let watching = null, plotsKey = null;
  async function renderJobs() {
    let jobs = [];
    try { jobs = await API.jobs(p.id); } catch (e) { return; }
    $("#jobList").innerHTML = jobs.map(j => `
      <div class="v-row">
        <span class="vname mono">#${j.id}</span>
        <span class="pill ${j.status}">${j.status}</span>
        <span class="meta">${esc(j.model_arch)} · ${j.bootstrap_round ? `bootstrap round ${j.bootstrap_round}` : `version ${j.version_id}`}</span>
        ${j.ssh_host ? `<span class="pill ssh-host" title="Trained over SSH">🔌 ${esc(j.ssh_host)}</span>` : ""}
        <button class="btn small" data-log="${j.id}">log</button>
        ${j.status === "running" ? `<button class="btn small danger" data-stop="${j.id}">stop</button>` : ""}
        <button class="btn ghost small" data-deljob="${j.id}" title="Delete job">✕</button>
      </div>`).join("") || `<div class="empty">No training jobs yet.</div>`;
    $$("[data-log]").forEach(b => b.onclick = () => { watching = +b.dataset.log; pollLog(); });
    $$("[data-stop]").forEach(b => b.onclick = async () => {
      try { await API.stopJob(p.id, +b.dataset.stop); renderJobs(); } catch (e) { err(e); }
    });
    $$("[data-deljob]").forEach(b => b.onclick = async () => {
      const jid = +b.dataset.deljob;
      if (!confirm(`Delete job #${jid}? This also deletes its training data on disk — weights, log, results.png, confusion_matrix.png — permanently.`)) return;
      const job = jobs.find(x => x.id === jid);
      const remote = !!(job && job.ssh_host) &&
        confirm(`Also delete job #${jid}'s folder on ${job.ssh_host}?`);
      try {
        await API.deleteJob(p.id, jid, remote);
        if (watching === jid) {
          watching = null;
          $("#jobLog").style.display = "none";
          $("#jobLogHead").classList.remove("show");
          $("#jobPlots").style.display = "none";
          plotsKey = null;
          closeViewer();
        }
        renderJobs();
      } catch (e) { err(e); }
    });
  }
  // only follow the tail if the user hasn't scrolled away from the bottom —
  // otherwise every 3.5s refresh yanks them back down mid-read
  function writeLog(box, text) {
    const wasAtBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
    box.textContent = text;
    if (wasAtBottom) box.scrollTop = box.scrollHeight;
    return wasAtBottom;
  }
  async function pollLog() {
    if (!watching) return;
    const full = $("#viewerLog");
    try {
      const r = await API.jobLog(p.id, watching, full ? 5000 : 200);
      const text = r.log || "(no output yet)";
      const box = $("#jobLog");
      box.style.display = "block";
      $("#jobLogHead").classList.add("show");
      const following = writeLog(box, text);
      $("#jobLogTitle").textContent = `job #${watching} · ${r.status}` +
        (following ? "" : " · scrolled up — jump to bottom to resume auto-follow");
      if (full) {
        writeLog(full, text);
        $("#viewerTitle").textContent = `Training log · job #${watching} · ${r.status}`;
      }
      showPlots(watching, r.status);
    } catch (_) {}
  }
  function showPlots(jid, status) {
    // a finished job's plots never change — load them once instead of
    // re-fetching (and flickering) on every poll
    const key = `${jid}:${status}`;
    if (key === plotsKey && status !== "running") return;
    plotsKey = key;
    const r = $("#jobPlotResults"), c = $("#jobPlotConfusion");
    $("#jobPlots").style.display = "flex";
    r.onload = () => { r.style.display = "block"; };
    r.onerror = () => { r.style.display = "none"; };
    c.onload = () => { c.style.display = "block"; };
    c.onerror = () => { c.style.display = "none"; };
    // cache-bust — results.png updates live as ultralytics trains, so a plain
    // reload while still "running" would otherwise keep showing a stale copy
    const t = Date.now();
    r.src = API.jobPlotUrl(p.id, jid, "results") + `?t=${t}`;
    c.src = API.jobPlotUrl(p.id, jid, "confusion_matrix") + `?t=${t}`;
  }
  $("#jobLogFull").onclick = () => {
    openViewer(`Training log · job #${watching}`, `<pre class="logbox viewer-log" id="viewerLog"></pre>`,
      { hint: "updates live while the job runs" });
    pollLog();
  };
  $("#jobPlotResults").onclick = () => openImageViewer(`job #${watching} · results.png`, $("#jobPlotResults").src);
  $("#jobPlotConfusion").onclick = () => openImageViewer(`job #${watching} · confusion_matrix.png`, $("#jobPlotConfusion").src);
  return { refresh: renderJobs, pollLog };
}
