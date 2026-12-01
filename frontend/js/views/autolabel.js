/* ── auto-label ───────────────────────────────────────────────────── */
// A pretrained model's name for a dropdown: the first use of one that is not on this computer yet downloads it (once).
function modelLabel(name, downloaded, suffix = "") {
  return esc(name + suffix + (!downloaded || downloaded.includes(name) ? "" : " — downloads on first use"));
}
async function viewAutolabel() {
  const seq = S.navSeq;
  const p = S.project;
  let models;
  try { models = await API.models(p.id, p.task_type); } catch (e) { return err(e); }
  if (seq !== S.navSeq) return;     // the user went to another view meanwhile
  const opts = [
    ...models.weights.map(w => `<option value="weight:${w.id}">★ ${esc(w.name)} (${w.source})</option>`),
    ...models.pretrained.map(m => `<option value="${m}">${modelLabel(m, models.downloaded)}</option>`),
    ...(models.rtdetr || []).map(m => `<option value="${m}">${modelLabel(m, models.downloaded, " (RT-DETR)")}</option>`),
    ...(models.rfdetr_available ? models.rfdetr : []).map(m => `<option value="${m}">${m} (RF-DETR)</option>`),
  ].join("");

  $("#stage").innerHTML = `<div class="stage-pad max-width-860">
    <h1 class="page">Auto-label</h1>
    <div class="row tab-bar" id="alTabs">
      <button class="btn small" data-tab="bootstrap">⚡ Bootstrap</button>
      <button class="btn small" data-tab="model">▶ Run a model</button>
      <button class="btn small" data-tab="sam">✦ SAM 3</button>
      <button class="btn small" data-tab="active">↕ Active learning</button>
      <button class="btn small" data-tab="weights">⬆ Weights</button>
      <button class="btn small tab-red" data-tab="agent" title="An AI agent may look at your pictures — they can leave this machine">🤖 Agent</button>
    </div>
    <div class="al-pane" data-pane="bootstrap">
    <h3 class="sect">Bootstrap — label a few, YAAP labels the rest</h3>
    <div class="card" id="bsCard">
      <p class="sub mt-0">Label about 10 images by hand. Bootstrap trains a small model on them
        (about a minute on a GPU) and pre-labels every image nobody has labeled yet. Accept or reject its work in
        <b>Review</b>, then run another round — each round learns from everything you labeled or accepted.</p>
      <div class="bs-stats" id="bsStats">…</div>
      <details class="hp-details"><summary>Options</summary><div class="hp-body">
        <div class="grid2">
          <div><label class="fld">Base model</label><select class="input" id="bsModel"></select></div>
          <div><label class="fld">Epochs</label>
            <input class="input" id="bsEpochs" type="number" min="0" max="500" step="10" placeholder="auto"></div>
          <div><label class="fld" title="Training and labeling image size. Small objects (drone / aerial photos) need 1280 or more; classification works at 224.">Image size</label>
            <input class="input" id="bsImgsz" type="number" min="64" max="2048" step="32" placeholder="auto"></div>
          <div><label class="fld">Min confidence</label>
            <input class="input" id="bsConf" type="number" min="0.05" max="0.95" step="0.05" value="0.4"></div>
          <div><label class="fld" title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything.">Duplicate overlap (IoU)</label>
            <input class="input" id="bsOverlap" type="number" min="0.1" max="1" step="0.05" value="0.7"
              title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything."></div>
        </div>
        <label class="fld"><input type="checkbox" id="bsRefresh" checked> Also re-label images whose predictions
          nobody has reviewed yet (<i>auto</i>) with the new model</label>
        <label class="fld"><input type="checkbox" id="bsRejected" checked> Also re-label rejected images
          (<i>Needs fix</i>) with the new model — only boxes a model made are replaced</label>
        <label class="fld" title="For a project SAM 3 Find all has labeled: the model trains on your images only, both are tested on a few of your images the model did not see, and each class keeps the better one. Your own labels are never touched; the round can be rolled back."><input type="checkbox" id="bsCompare"> <b>Compare with SAM 3 per class</b> — after <i>Find all</i>: each class keeps
          whichever labels it better (SAM 3 or the new model), tested on your own labeled images</label>
        <label class="fld"><input type="checkbox" id="bsOther"> Also replace predictions made by SAM
          (<i>Find all</i>) or <i>Run a model</i> — off: a round only replaces its own earlier guesses
          (an early round is often worse than SAM)</label>
      </div></details>
      <div class="row mt-14 items-center gap-10">
        <button class="btn primary" id="bsGo" disabled>⚡ Bootstrap</button>
        <span class="chip" id="bsHint" hidden></span>
      </div>
      <div id="bsProgress"></div>
    </div>
    </div>
    <div class="al-pane" data-pane="model" hidden>
    <h3 class="sect">Run a model</h3>
    <p class="sub">Run a YOLO${(models.rtdetr || []).length ? ", RT-DETR" : ""}${models.rfdetr_available ? " or RF-DETR" : ""} model over your images and
      turn its predictions into editable annotations. Model output is marked
      <span class="color-teal">for review</span> so you can verify each image in the editor.
      ${!models.rfdetr_available && p.task_type === "detect" ? "RF-DETR is not installed (<span class='mono'>pip install rfdetr</span>)." : ""}</p>
    <div class="card">
      <label class="fld">Model — a pretrained one is downloaded the first time you use it (once), then runs fully offline</label>
      <select class="input" id="alModel">${opts}</select>
      <div class="grid2">
        <div><label class="fld">Confidence threshold</label>
          <input class="input" id="alConf" type="number" min="0.05" max="0.95" step="0.05" value="0.4"></div>
        <div><label class="fld">Scope</label>
          <select class="input" id="alScope">
            <option value="all">All images</option>
            <option value="unannotated">Only images without annotations</option>
            <option value="rejected">Rejected images (needs re-annotation)</option>
          </select></div>
        <div><label class="fld" title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything.">Duplicate overlap (IoU)</label>
          <input class="input" id="alOverlap" type="number" min="0.1" max="1" step="0.05" value="0.7"
            title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything."></div>
      </div>
      <label class="fld"><input type="checkbox" id="alReplace"> Replace existing annotations on each image</label>
      <label class="fld" title="Off: only your project's classes are kept — predictions of any other class are dropped"><input type="checkbox" id="alCreate"> Also add new project classes for model classes I don't have (e.g. all 80 COCO classes)</label>
      <div class="row mt-16">
        <button class="btn primary" id="alGo">Run auto-label</button>
        <span class="chip mono" id="alStatus"></span>
      </div>
      <div id="alProgress"></div>
    </div>
    <div id="alPreview"></div>
    ${p.task_type === "classify" ? "" : `
    </div>
    <div class="al-pane" data-pane="sam" hidden>
    <h3 class="sect">Find all by concept — SAM 3</h3>
    <div class="card">
      <p class="sub mt-0">Type what to look for (e.g. “USB port”) and SAM 3 finds every instance across
        your images. Results are saved as model predictions with their scores — check the least confident first in
        <b>Review</b>. (To find look-alikes of one specific object, use <span class="kbd">E</span> in the editor.)</p>
      <div class="row mb-12 gap-8" id="faMode">
        <button class="btn small primary" data-mode="classes" title="SAM looks for each class by its name/phrase and labels matches automatically">By class</button>
        <button class="btn small ghost" data-mode="generic" title="SAM outlines every object without classes; you then give each one a class in the editor">Generic — outline everything, label later</button>
      </div>
      <div id="faGeneric" hidden>
        <label class="fld">Generic phrases — comma-separated nouns naming the kind of thing in your images
          (e.g. “car, truck, bus”; SAM 3 doesn't treat vehicles as an “object”)</label>
        <input class="input" id="faPhrases" value="${esc(p.classes.length ? p.classes.map(c => c.name).join(", ") : "component, part, object")}">
        <p class="sub m-6-0-0">Nothing is labeled automatically: every outlined object waits as a proposal. Open the
          editor on those images and YAAP asks for each object's class, one by one.</p>
      </div>
      <div id="faByClass">
      <div class="row justify-space-between items-center mb-6">
        <label class="fld m-0">Classes to find — tick the ones you want, edit the phrase if the class name isn't descriptive</label>
        <button class="btn small ghost" id="faAll">All / none</button>
      </div>
      <div id="faRows">${p.classes.map(c => `
        <div class="fa-row" data-cid="${c.id}">
          <input type="checkbox" checked>
          <span class="swatch" style="background:${c.color}"></span>
          <span class="fa-name" title="${esc(c.name)}">${esc(c.name)}</span>
          <input class="input" value="${esc(c.name)}" placeholder="phrase to find">
        </div>`).join("")}</div>
      </div>
      <div class="grid2 mt-10">
        <div><label class="fld">Min score</label>
          <input class="input" id="faConf" type="number" min="0.05" max="0.95" step="0.05" value="0.4"></div>
        <div><label class="fld">Scope</label>
          <select class="input" id="faScope"><option value="unannotated">Only images without annotations</option>
            <option value="all">All images</option></select></div>
        <div><label class="fld" title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything.">Duplicate overlap (IoU)</label>
          <input class="input" id="faOverlap" type="number" min="0.1" max="1" step="0.05" value="0.7"
            title="Boxes on the same object are kept once: the same class overlapping by IoU 0.5 or more, or any class overlapping by at least this value. The higher score wins; a box that is already on the image always wins. 1 = keep everything."></div>
      </div>
      <div class="row mt-16">
        <button class="btn primary" id="faGo">⌖ Find in dataset</button>
        <span class="chip warn" id="faNoClass" hidden>Add a class first — or use Generic</span>
      </div>
    </div>`}
    ${p.task_type === "segment" ? `
    <h3 class="sect mt-24">Boxes → outlines</h3>
    <div class="card">
      <p class="sub mt-0">Imported or drawn boxes in this segmentation project become the outline SAM draws for each
        (a box prompt per box). A box SAM can't match to a mask stays a box. The converted images go back to
        “To review” (auto); the run can be rolled back and the boxes come back.</p>
      <div class="row gap-10"><button class="btn primary" id="b2oGo">▭ → ⬠ Convert boxes to outlines</button>
        <span class="chip mono" id="b2oState"></span></div>
    </div>` : ""}
    </div>
    <div class="al-pane" data-pane="active" hidden>
    <h3 class="sect">Active learning — most informative images first</h3>
    <div class="card">
      <p class="sub mt-0">Rank the images you haven't labeled by how unsure a model is about them, then switch
        on <b>“Most uncertain first”</b> in the editor so you label what helps the next training run most.
        Needs a model — train one first, or use a pretrained alias.</p>
      <div class="row gap-10"><button class="btn primary" id="rkGo">Rank unlabeled images</button>
        <span class="chip mono" id="rkState"></span></div>
    </div>
    </div>
    <div class="al-pane" data-pane="weights" hidden>
    <h3 class="sect">Bring your own weights</h3>
    <div class="card row">
      <input type="file" id="wtFile" accept=".pt" class="input flex-1">
      <button class="btn" id="wtGo">Upload .pt</button>
    </div>
    </div>
    <div class="al-pane" data-pane="agent" hidden>
      <div class="card tab-red-card">
        <h3 class="sect mt-0 color-red">🤖 An AI agent runs this — pictures may leave your machine</h3>
        <p class="sub mb-12">An agent (Claude Code or another MCP client) can label, check and route images
          for you: it plans and checks, YAAP executes and records every change, <b>you approve</b>. With a hosted agent,
          every picture it asks to look at is sent to its model provider. Everything else in YAAP stays local, so this
          is marked like Colab training. Limit what it may see under <a href="#/p/${p.id}/classes">Classes → Agents</a>
          (full images, object crops only, or nothing).</p>
        <div id="alAgentNext" class="sub m-0-0-12">Loading where this project stands…</div>
        <div class="ag-step"><span class="ag-n">1</span><div class="flex-1">
          <div class="row items-center gap-10"><b>Allow agents on this computer</b>
            <button class="btn small" id="agSwitch" disabled>…</button></div>
          <div class="sub mt-4" id="agSwitchNote">Off: YAAP refuses every agent call.</div></div></div>
        <div class="ag-step" data-needs-on><span class="ag-n">2</span><div class="flex-1">
          <b>Connect Claude Code</b> <span class="sub">— once, in a terminal on this computer</span>
          <div class="ag-cmd"><code id="agConnectCmd">claude mcp add --transport http yaap http://127.0.0.1:8811/mcp</code>
            <button class="btn small" data-copy-from="agConnectCmd">Copy</button></div>
          <div class="sub mt-4" id="agSeen">No agent has connected since YAAP started.</div></div></div>
        <div class="ag-step" data-needs-on><span class="ag-n">3</span><div class="flex-1">
          <b>Give it a task</b> <span class="sub">— start <code>claude</code> in a terminal and paste one of these</span>
          <div class="ag-tasks" id="agTasks"></div>
          <div class="sub mt-8">Claude Code asks you before each YAAP action — answer <i>“Yes, and don't ask again”</i> for the
            yaap tools to let it work through a task. Nothing it does is final: it never approves images (you do, in Review),
            never changes your own labels, and every job it starts can be rolled back in Activity.</div></div></div>
        <div class="row gap-10 mt-12">
          <a class="btn small" href="#/p/${p.id}/activity">☰ Jobs and activity</a>
          <a class="btn small" href="#/p/${p.id}/review">✓ Review what it did</a>
        </div>
      </div>
    </div></div>`;

  // each pane wires itself (the functions below)
  wireAlTabs(p);
  wireRunModel(p);
  wireFindAll(p);
  wireRanking(p);
  wireWeights(p);
  enableFrameViewer($("#alPreview"));
  mountBootstrap(p);
}


// The tab bar: one pane at a time, the choice remembered in S.alTab; the Agent tab shows the next step.
function wireAlTabs(p) {
  function setAlTab(tab) {
    S.alTab = tab;
    $$("#alTabs [data-tab]").forEach(b => {
      const on = b.dataset.tab === tab;
      b.classList.toggle("primary", on);
      b.classList.toggle("ghost", !on);
    });
    $$(".al-pane").forEach(el => { el.hidden = el.dataset.pane !== tab; });
    if (tab === "agent") { loadAgentNext(); loadAgents(); }
  }
  const TASKS = [
    ["auto_annotate", "Do the next step", "it picks the next stage of the automatic workflow itself — start here", true],
    ["bootstrap_from_few_labels", "Grow my few labels into a dataset", "SAM 3 prompts + a small model from your ~10 labeled images"],
    ["annotate_dataset", "Label the unlabeled images", "auto-label, check a sample, route images to ready / needs fix"],
    ["review_flagged", "Go through the flagged images", "looks at what the checks flagged and leaves notes"],
    ["find_label_errors", "Find mistakes in approved labels", "a second look at what was already approved"],
    ["tune_from_feedback", "Learn from my corrections", "rewrites prompts and class descriptions from what you fixed"],
    ["prepare_training_set", "Prepare a training set", "checks the dataset health and generates a version"],
  ];
  $("#agTasks").innerHTML = TASKS.map(([name, title, what, rec]) => `
    <div class="ag-task"><div class="flex-1"><b>${title}</b>${rec ? ' <span class="chip ok">recommended</span>' : ""}<div class="sub">${what}</div></div>
      <code id="agT_${name}">/mcp__yaap__${name} ${p.id}</code><button class="btn small" data-copy-from="agT_${name}">Copy</button></div>`).join("");
  $$("[data-copy-from]", $(".al-pane[data-pane=agent]")).forEach(b => b.onclick = () => {
    const text = $("#" + b.dataset.copyFrom).textContent.trim();
    (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject())
      .then(() => toast("Copied — paste it into Claude Code.", "ok"), () => toast(`Copy this: ${text}`));
  });
  function renderAgents(st) {
    const on = st.enabled;
    $("#agSwitch").disabled = st.forced;
    $("#agSwitch").textContent = on ? "On — switch off" : "Off — switch on";
    $("#agSwitch").className = `btn small ${on ? "" : "primary"}`;
    $("#agSwitchNote").textContent = st.forced ? "On: YAAP was started with YAAP_MCP=1, so agents stay on."
      : on ? "On: agents on this computer can connect. Switch off to refuse every agent call, at once."
        : "Off: YAAP refuses every agent call.";
    $$("[data-needs-on]", $(".al-pane[data-pane=agent]")).forEach(el => el.classList.toggle("ag-off", !on));
    const sec = st.last_seen_seconds;
    $("#agSeen").innerHTML = sec == null ? "No agent has connected since YAAP started."
      : `<span class="ok">✓ ${esc(st.agent || "An agent")}</span> used YAAP ${sec < 60 ? "just now"
        : sec < 3600 ? `${Math.round(sec / 60)} min ago` : `${Math.round(sec / 3600)} h ago`}.`;
    if (st.token) $("#agConnectCmd").textContent =
      'claude mcp add --transport http yaap http://127.0.0.1:8811/mcp --header "Authorization: Bearer <your YAAP_MCP_TOKEN>"';
  }
  async function loadAgents() {
    try { renderAgents(await API.agents()); } catch (e) { $("#agSwitchNote").textContent = e.message; }
  }
  $("#agSwitch").onclick = async () => {
    const on = $("#agSwitch").textContent.startsWith("Off");
    $("#agSwitch").disabled = true;
    try {
      renderAgents(await API.setAgents(on));
      toast(on ? "Agents switched on." : "Agents switched off — YAAP refuses agent calls now.", "ok");
    } catch (e) { err(e); $("#agSwitch").disabled = false; }
  };
  const agTimer = setInterval(() => {                // the connection line stays live while the Agent tab is open
    if (!document.body.contains($("#agSwitch"))) return clearInterval(agTimer);
    if (S.alTab === "agent") loadAgents();
  }, 10000);
  async function loadAgentNext() {
    try {
      const c = await API.coverage(p.id);
      const who = { agent: "the agent", person: "you", nobody: "nobody" }[c.who] || "";
      $("#alAgentNext").innerHTML = `<b>Next step${who ? ` (${who})` : ""}:</b> ${esc(c.next_step)}`;
    } catch (_) { $("#alAgentNext").textContent = ""; }
  }
  $$("#alTabs [data-tab]").forEach(b => b.onclick = () => setAlTab(b.dataset.tab));
  setAlTab(["bootstrap", "model", "sam", "active", "weights", "agent"].includes(S.alTab) ? S.alTab : "bootstrap");
}

// Run a model: label the chosen images with a YOLO / RT-DETR / RF-DETR model or your own weights.
function wireRunModel(p) {
  $("#alGo").onclick = async () => {
    const btn = $("#alGo"); btn.disabled = true;
    $("#alStatus").textContent = "starting… (first run may download weights)";
    $("#alPreview").innerHTML = "";
    try {
      const imgs = await API.images(p.id), scope = $("#alScope").value;
      const ids = scope === "unannotated" ? imgs.filter(i => !i.annotation_count).map(i => i.id)
        : scope === "rejected" ? imgs.filter(i => i.status === "fix").map(i => i.id) : [];
      if (scope !== "all" && !ids.length) {          // an empty list would mean "all images"
        $("#alStatus").textContent = ""; btn.disabled = false;
        return toast(scope === "rejected" ? "No rejected images." : "Every image already has annotations.");
      }
      const job = await API.autolabel(p.id, {
        model_name: $("#alModel").value, conf: +$("#alConf").value, image_ids: ids,
        replace_existing: $("#alReplace").checked, create_missing_classes: $("#alCreate").checked,
        max_overlap: +$("#alOverlap").value || 0.7,
      });
      $("#alStatus").textContent = "";
      watchAutolabelJob(p, job.id);
    } catch (e) { $("#alStatus").textContent = ""; btn.disabled = false; err(e); }
  };
  // rejected images still hold the boxes that were rejected — the new ones should replace them
  $("#alScope").onchange = () => { if ($("#alScope").value === "rejected") $("#alReplace").checked = true; };
}

// SAM 3 find-all: text phrases per class across the dataset, or outline everything (generic).
function wireFindAll(p) {
  $("#faAll") && ($("#faAll").onclick = () => {
    const boxes = $$("#faRows input[type=checkbox]");
    const on = boxes.some(b => !b.checked);
    boxes.forEach(b => { b.checked = on; });
  });
  let faMode = "classes";
  function setFaMode(mode) {
    faMode = mode;
    $$("#faMode [data-mode]").forEach(x => {
      x.classList.toggle("primary", x.dataset.mode === mode); x.classList.toggle("ghost", x.dataset.mode !== mode);
    });
    $("#faByClass").hidden = mode !== "classes";
    $("#faGeneric").hidden = mode !== "generic";
    const blocked = mode === "classes" && !p.classes.length;     // generic mode needs no classes
    $("#faGo").disabled = blocked;
    $("#faNoClass").hidden = !blocked;
  }
  if ($("#faMode")) {
    $$("#faMode [data-mode]").forEach(b => b.onclick = () => setFaMode(b.dataset.mode));
    setFaMode(p.classes.length ? "classes" : "generic");          // no classes yet: outline everything
  }
  $("#b2oGo") && ($("#b2oGo").onclick = async () => {
    if (!confirm("Turn every box in this project into an outline? The images that change go back to “To review”; you can roll the run back from Activity.")) return;
    const btn = $("#b2oGo"); btn.disabled = true; $("#alGo").disabled = true;
    $("#alPreview").innerHTML = "";
    try {
      const job = await API.samBoxesToOutlines(p.id, {});
      watchAutolabelJob(p, job.id, "find", btn);
    } catch (e) { btn.disabled = false; $("#alGo").disabled = false; err(e); }
  });
  $("#faGo") && ($("#faGo").onclick = async () => {
    const body = { mode: faMode, conf: +$("#faConf").value, only_unannotated: $("#faScope").value === "unannotated",
                   max_overlap: +$("#faOverlap").value || 0.7 };
    if (faMode === "generic") {
      body.phrases = $("#faPhrases").value.split(",").map(s => s.trim()).filter(Boolean);
      if (!body.phrases.length) return toast("Give at least one phrase.", "err");
    } else {
      body.targets = $$("#faRows .fa-row").filter(r => $("input[type=checkbox]", r).checked)
        .map(r => ({ class_id: +r.dataset.cid, text: $("input.input", r).value.trim() }));
      if (!body.targets.length) return toast("Tick at least one class.", "err");
      if (body.targets.some(t => !t.text)) return toast("Every ticked class needs a phrase.", "err");
    }
    if (!body.only_unannotated && faMode !== "generic") {       // new boxes make a checked image unchecked again
      let checked = 0;
      try { checked = (await API.images(p.id)).filter(im => ["approved", "labeled"].includes(im.status)).length; } catch (_) {}
      if (checked && !confirm(`${checked} image(s) you labeled or approved are in scope. Where SAM adds ${shapeWord(p.task_type)}s they go back to “To review” (auto) — your own ${shapeWord(p.task_type)}s stay. Continue?`)) return;
    }
    const btn = $("#faGo"); btn.disabled = true; $("#alGo").disabled = true;
    $("#alPreview").innerHTML = "";
    try {
      const job = await API.samFindAll(p.id, body);
      watchAutolabelJob(p, job.id, faMode === "generic" ? "generic" : "find", btn);
    } catch (e) { btn.disabled = false; $("#alGo").disabled = false; err(e); }
  });
}

// Active learning: rank images by the model's uncertainty.
function wireRanking(p) {
  async function refreshRankState() {
    try {
      const s = await API.alState(p.id);
      $("#rkState").textContent = s.scored
        ? `${s.scored} image(s) ranked · ${s.model_name} · ${new Date(s.scored_at + "Z").toLocaleString()}` : "not ranked yet";
    } catch (_) {}
  }
  refreshRankState();
  $("#rkGo").onclick = async () => {
    const btn = $("#rkGo"); btn.disabled = true; $("#alGo").disabled = true;
    $("#alPreview").innerHTML = "";
    try {
      const job = await API.alScore(p.id, { model_name: $("#alModel").value });
      watchAutolabelJob(p, job.id, "score", btn, refreshRankState);
    } catch (e) { btn.disabled = false; $("#alGo").disabled = false; err(e); }
  };
}

// Bring your own weights: upload a .pt.
function wireWeights(p) {
  $("#wtGo").onclick = async () => {
    const f = $("#wtFile").files[0];
    if (!f) return;
    try { await API.uploadWeight(f, p.task_type, p.id); toast("Weights uploaded.", "ok"); viewAutolabel(); }
    catch (e) { err(e); }
  };
}

// Bootstrap: train on the labeled images → label the rest → review → next round. Keeps its own polling.
function mountBootstrap(p) {
  /* Bootstrap: train on the labeled images → label the rest → review → next round */
  const bsCard = $("#bsCard");
  const bsActive = r => !!r && (r.status === "training" || r.status === "labeling");
  let bs = null, bsGen = 0;
  async function loadBootstrap() {
    try { bs = await API.bootstrapState(p.id); } catch (e) { $("#bsStats").textContent = e.message; return; }
    if (!document.body.contains(bsCard)) return;
    if (!$("#bsModel").options.length)
      $("#bsModel").innerHTML = bs.models.map(m => `<option value="${m}" ${m === bs.default_model ? "selected" : ""}>${modelLabel(m, bs.downloaded)}</option>`).join("");
    $("#bsEpochs").placeholder = `auto (${bs.auto_epochs})`;
    $("#bsImgsz").placeholder = `auto (${bs.default_imgsz || 640})`;
    renderBsState();
    if (bs.last) renderBsRun(bs.last);
    if (bsActive(bs.last)) pollBootstrap(bs.last.id);
  }
  function renderBsState() {
    const refresh = $("#bsRefresh").checked, rejected = $("#bsRejected").checked, last = bs.last;
    const other = $("#bsOther").checked;
    const targets = bs.new + (refresh ? bs.unreviewed + (other ? bs.other_unreviewed || 0 : 0) : 0) +
      (rejected ? bs.rejected + (other ? bs.other_rejected || 0 : 0) : 0);
    const otherN = (bs.other_unreviewed || 0) + (bs.other_rejected || 0);
    $("#bsStats").innerHTML = `
      <span><b>${bs.labeled}</b> labeled image${bs.labeled === 1 ? "" : "s"} to learn from${bs.background ? ` + ${bs.background} empty` : ""}</span>
      <span><b>${bs.new}</b> unlabeled</span>
      ${bs.unreviewed ? `<span><b>${bs.unreviewed}</b> with unreviewed predictions${refresh ? " — get the new model's" : " — kept"}</span>` : ""}
      ${bs.rejected ? `<span><b>${bs.rejected}</b> rejected${rejected ? " — get the new model's" : " — kept for you to fix"}</span>` : ""}
      ${otherN ? `<span><b>${otherN}</b> with predictions from SAM / Run a model${other && (refresh || rejected) ? " — get the new model's" : " — kept"}</span>` : ""}
      ${bs.new_since_last > 0 ? `<span class="ok">+${bs.new_since_last} labeled since the last round</span>` : ""}`;
    let hint = "", warn = false;
    const compare = $("#bsCompare").checked;
    const keptOther = otherN && !other && (refresh || rejected) && !compare;
    if (bs.labeled < bs.min_labeled) { hint = `Label at least ${bs.min_labeled} images first`; warn = true; }
    else if (compare && bs.labeled < 10) { hint = "Comparing with SAM 3 needs 10+ labeled images (2 are kept aside to test on)"; warn = true; }
    else if (compare) hint = "Each class keeps SAM 3's labels or gets the new model's — whichever scores higher on your images";
    else if (!targets && !keptOther) hint = "Nothing left to label";
    else if (keptOther) hint = `${otherN} image${otherN === 1 ? " keeps its" : "s keep their"} SAM / Run-a-model predictions — tick ` +
      "“Also replace predictions made by SAM” under Options to let the new model relabel them (usually better once you corrected some)";
    else if (bs.labeled < bs.recommended) { hint = `Works best with ${bs.recommended}+ labeled images`; warn = true; }
    else if (bs.few_examples?.length) {
      hint = (bs.task === "classify" ? "Classification needs ~20+ labeled images per class — few: " : "Few examples of: ") +
        bs.few_examples.map(c => `${c.name} (${c.count})`).join(", ") +
        " — label a few more, or the model will confuse them";
      warn = true;
    }
    else if (last && last.status === "done" && last.to_review > 0 && !bs.new_since_last)
      hint = `Review round ${last.round} first — what you accept trains the next round (fix or reject the doubtful ones too: only easy images teach little)`;
    $("#bsHint").hidden = !hint;
    $("#bsHint").textContent = hint;
    $("#bsHint").className = warn ? "chip warn" : "chip";
    $("#bsGo").disabled = bsActive(last) || bs.labeled < bs.min_labeled || (!targets && !compare) || (compare && bs.labeled < 10);
    $("#bsGo").textContent = bs.next_round > 1 ? `⚡ Run round ${bs.next_round}` : "⚡ Bootstrap";
  }
  // built once per run + status; polls only update the moving parts, so the log can be
  // scrolled and the Stop button doesn't get swapped out under the pointer
  function renderBsRun(r) {
    const host = $("#bsProgress"), active = bsActive(r), al = r.autolabel;
    const pct = r.status === "training" ? r.epoch / Math.max(1, r.epochs)
      : al ? al.processed / Math.max(1, al.total) : 0;
    const msg = r.status === "failed" ? r.error : r.message;
    const key = `${r.id}:${r.status}:${!!(al && al.log)}`;
    if (host.dataset.key === key) {
      $(".bs-msg", host).textContent = msg;
      const bar = $(".bs-bar i", host); if (bar) bar.style.width = `${Math.round(pct * 100)}%`;
      const lb = $(".logbox", host);
      if (lb && al) {
        const follow = lb.scrollHeight - lb.scrollTop - lb.clientHeight < 30;
        if (lb.textContent !== al.log) { lb.textContent = al.log; if (follow) lb.scrollTop = lb.scrollHeight; }
      }
      return;
    }
    host.dataset.key = key;
    const phase = { training: "step 1/2 · training", labeling: "step 2/2 · labeling" }[r.status] || r.status;
    host.innerHTML = `
      <div class="row bs-head">
        <span class="pill ${active ? "running" : r.status}">round ${r.round} · ${phase}</span>
        <span class="mono bs-msg ${r.status === "failed" ? "wrap" : ""}" title="${esc(msg)}">${esc(msg)}</span>
        ${active ? `<button class="btn small danger" id="bsStop">Stop</button>` : ""}
      </div>
      ${active ? `<span class="hl-bar bs-bar"><i style="width:${Math.round(pct * 100)}%"></i></span>` : ""}
      ${r.status === "training" ? `<p class="sub bs-note">${esc(r.model_arch)} on ${r.train_images} labeled image(s) ·
        full log under Train → job #${r.train_job_id}</p>` : ""}
      ${al && al.log ? (active ? `<div class="logbox">${esc(al.log)}</div>`
        : `<details class="bs-log"><summary>Labeling log</summary><div class="logbox">${esc(al.log)}</div></details>`) : ""}
      ${r.status === "done" && r.to_review ? `
        <div class="row mt-12 items-center gap-12">
          <button class="btn primary" id="bsReview">Review round ${r.round} → <span class="mono">${r.to_review}</span></button>
          <span class="sub m-0">Accept (<span class="kbd">A</span>) what's right, reject
            (<span class="kbd">R</span>) what's wrong — accepted images train the next round.</span>
        </div>` : ""}`;
    const lb = $(".logbox", host);
    if (lb && active) lb.scrollTop = lb.scrollHeight;
    $("#bsStop") && ($("#bsStop").onclick = async () => {
      if (!confirm(`Stop bootstrap round ${r.round}? Images it already labeled keep their predictions.`)) return;
      try { renderBsRun(await API.stopBootstrap(p.id, r.id)); } catch (e) { err(e); }
      loadBootstrap();
    });
    $("#bsReview") && ($("#bsReview").onclick = () => {
      startQuickReview(null, "review", { only: r.labeled_image_ids });
    });
  }
  function pollBootstrap(bid) {
    const gen = ++bsGen;            // a newer poll (or leaving the page) ends this one
    let watched = false;
    const tick = async () => {
      if (gen !== bsGen || !document.body.contains(bsCard)) return;
      let r;
      try { r = await API.bootstrapRun(p.id, bid); } catch (_) { setTimeout(tick, 4000); return; }
      if (gen !== bsGen || !document.body.contains(bsCard)) return;
      if (bs) bs.last = r;
      renderBsRun(r);
      if (bsActive(r)) {
        if (!watched && bs) renderBsState();   // disable ⚡ while it runs
        watched = true; setTimeout(tick, 1500); return;
      }
      if (watched && r.status === "done") {
        toast(`Bootstrap round ${r.round}: ${r.message}`, "ok", 8000);
        refreshModelPicker();
      } else if (watched && r.status === "failed") toast(`Bootstrap round ${r.round} failed: ${r.error}`, "err");
      loadBootstrap();
    };
    tick();
  }
  async function refreshModelPicker() {        // the new "Bootstrap rN" weights for Run a model / Rank
    try {
      const m = await API.models(p.id, p.task_type), sel = $("#alModel"), keep = sel.value;
      const have = new Set([...sel.options].map(o => o.value));
      m.weights.filter(w => !have.has(`weight:${w.id}`)).reverse().forEach(w => {
        sel.insertAdjacentHTML("afterbegin", `<option value="weight:${w.id}">★ ${esc(w.name)} (${w.source})</option>`);
      });
      sel.value = keep;
    } catch (_) {}
  }
  $("#bsRefresh").onchange = $("#bsRejected").onchange = $("#bsOther").onchange = $("#bsCompare").onchange =
    () => { if (bs) renderBsState(); };
  $("#bsGo").onclick = async () => {
    const btn = $("#bsGo");
    btn.disabled = true;
    try {
      const compare = $("#bsCompare").checked;
      const r = await API.bootstrap(p.id, {
        model_arch: $("#bsModel").value, epochs: +$("#bsEpochs").value || 0, imgsz: +$("#bsImgsz").value || 0,
        conf: +$("#bsConf").value || 0.4, refresh_unreviewed: $("#bsRefresh").checked,
        relabel_rejected: $("#bsRejected").checked, relabel_other_tools: $("#bsOther").checked,
        max_overlap: +$("#bsOverlap").value || 0.7,
        ...(compare ? { mode: "fill_missing", pick_route: true } : {}),
      });
      toast(`Bootstrap round ${r.round} started — training on ${r.train_images} labeled image(s).`, "ok");
      if (bs) bs.last = r;
      renderBsRun(r);
      pollBootstrap(r.id);
    } catch (e) { btn.disabled = false; err(e); }
  };
  loadBootstrap();
}

function renderAlProgress(job) {
  const pct = Math.round(100 * job.processed / Math.max(1, job.total));
  const host = $("#alProgress");
  // keep the log's scroll position while it updates every second
  const lb = $(".logbox", host), follow = !lb || lb.scrollHeight - lb.scrollTop - lb.clientHeight < 30;
  host.innerHTML = `
    <div class="row items-center gap-10 mt-14">
      <span class="pill ${job.status}">${job.status}</span>
      <span class="mono fs-12 color-muted">${job.processed}/${job.total} images · ${pct}%
        · ${job.images_labeled} labeled · +${job.annotations_added} annotations${job.skipped.length ? ` · ${job.skipped.length} skipped` : ""}</span>
    </div>
    <span class="hl-bar al-bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></span>
    <div class="logbox">${esc(job.log || "starting…")}</div>`;
  const nb = $(".logbox", host);
  if (follow) nb.scrollTop = nb.scrollHeight; else nb.scrollTop = lb.scrollTop;
}

// kind: "label" (auto-label), "find" (SAM concept search) → both end in the preview grid;
// "score" (active-learning ranking) writes no annotations, so no grid.
async function watchAutolabelJob(p, jid, kind = "label", btn = null, onDone = null) {
  const done = () => { $("#alGo").disabled = false; if (btn) btn.disabled = false; if (onDone) onDone(); };
  const job = await API.autolabelJob(p.id, jid).catch(err);
  if (!$("#alProgress")) return;          // left the Auto-label page: stop polling
  if (!job) { done(); return; }
  renderAlProgress(job);
  if (job.status === "running") { setTimeout(() => watchAutolabelJob(p, jid, kind, btn, onDone), 1200); return; }

  done();
  if (job.job_status === "cancelled") {            // stopped by the user: what was done stays and can be rolled back
    toast(`Cancelled — ${job.processed}/${job.total} images processed, ${job.images_labeled} labeled.`, "ok", 8000);
    if (kind === "label" || kind === "find") await renderAlPreviewGrid(p, jid);
    return;
  }
  if (job.status === "failed") { toast(`${kind === "score" ? "Ranking" : "Auto-label"} failed: ${job.error}`, "err"); return; }
  if (kind === "generic") {
    toast(`Outlined objects in ${job.images_labeled}/${job.total} images (${job.annotations_added} proposals).`, "ok", 8000);
    const noClasses = !p.classes.length;
    $("#alPreview").innerHTML = job.images_labeled
      ? `<div class="card mt-16"><p class="sub mt-0">${job.annotations_added} object(s) outlined in
           ${job.images_labeled} image(s). They have no class yet — ${noClasses ? "add your classes, then " : ""}the editor
           walks through them and asks for each class.</p>
         <button class="btn primary" id="goLabel">${noClasses ? "Add classes →" : "Label the found objects →"}</button></div>`
      : `<p class="sub mt-16">Nothing found — try other phrases or a lower min score.</p>`;
    $("#goLabel") && ($("#goLabel").onclick = () => {
      if (noClasses) return nav("classes");
      openView("annotate", { scope: "proposals" });
    });
    return;
  }
  if (kind === "score") { toast(`Ranked ${job.images_labeled}/${job.total} images by uncertainty.`, "ok", 8000); return; }
  toast(`${kind === "find" ? "Found objects in" : "Labeled"} ${job.images_labeled}/${job.total} images · +${job.annotations_added} annotations`, "ok", 8000);
  await renderAlPreviewGrid(p, jid);
}

async function renderAlPreviewGrid(p, jid) {
  let data;
  try { data = await API.autolabelPreview(p.id, jid); } catch (e) { return err(e); }
  if (!data.images.length) {
    $("#alPreview").innerHTML = `<p class="sub mt-16">Nothing was labeled — try a lower confidence threshold.</p>`;
    return;
  }

  const card = im => {
    const shapes = annotationShapesSvg(im.annotations, p.classes, im.width);
    const approved = im.status === "ready";
    return `<div class="al-card ${approved ? "approved" : ""}" data-id="${im.id}">
      <div class="al-frame"><svg viewBox="0 0 ${im.width} ${im.height}" preserveAspectRatio="xMidYMid meet">
        <image href="${API.imageUrl(p.id, im.id)}" width="${im.width}" height="${im.height}"></image>
        ${shapes}
      </svg></div>
      <div class="al-meta">
        <span class="mono" title="${esc(im.filename)}">${esc(im.filename)}</span>
        <span class="mono">${im.annotations.length} obj</span>
      </div>
      <div class="row p-0-10-10">
        <button class="btn small ${approved ? "primary" : ""}" data-approve="${im.id}" ${approved ? "disabled" : ""}>
          ${approved ? "✓ Approved" : "✓ Approve → To review"}</button>
        <a class="btn small ghost" href="#/p/${p.id}/annotate" data-open="${im.id}">Open</a>
      </div>
    </div>`;
  };

  let page = Math.min(S.alPage || 0, pageCount(data.images.length) - 1);
  const draw = () => {
    S.alPage = page;
    $("#alPreview").innerHTML = `
      <div class="row items-center justify-space-between mt-20">
        <h3 class="sect m-0">Review auto-labeled images (${data.images.length})</h3>
        <button class="btn primary small" id="alApproveAll">✓ Approve all → To review</button>
      </div>
      <div id="alPagerTop"></div>
      <div class="al-grid">${pageSlice(data.images, page).map(card).join("")}</div>
      <div id="alPagerBot"></div>`;
    const gotoPage = n => { page = n; draw(); $("#alPreview").scrollIntoView(); };
    mountPager($("#alPagerTop"), data.images.length, page, gotoPage);
    mountPager($("#alPagerBot"), data.images.length, page, gotoPage);

    $$("[data-approve]", $("#alPreview")).forEach(btn => btn.onclick = async () => {
      const iid = +btn.dataset.approve;
      try { await API.patchImage(p.id, iid, { status: "ready" }); } catch (e) { return err(e); }
      const im = data.images.find(x => x.id === iid);
      if (im) im.status = "ready";
      btn.closest(".al-card").classList.add("approved");
      btn.textContent = "✓ Approved"; btn.classList.add("primary"); btn.disabled = true;
      toast("Approved — moved to the To review queue.", "ok");
    });

    $$("[data-open]", $("#alPreview")).forEach(a => a.onclick = () => setHandoff("annotate", { imageId: +a.dataset.open }));

    $("#alApproveAll").onclick = async () => {
      const pending = data.images.filter(im => im.status !== "ready");
      if (!pending.length) return toast("Everything here is already approved.", "");
      if (!confirm(`Approve all ${pending.length} remaining auto-labeled image(s)? They'll move to the To review queue.`)) return;
      try { await Promise.all(pending.map(im => API.patchImage(p.id, im.id, { status: "ready" }))); }
      catch (e) { return err(e); }
      pending.forEach(im => { im.status = "ready"; });
      await renderAlPreviewGrid(p, jid);
      toast(`Approved ${pending.length} image(s).`, "ok");
    };
  };
  draw();
}
