/* ── classes ──────────────────────────────────────────────────────── */
async function viewClasses() {
  const p = S.project;
  $("#stage").innerHTML = `<div class="stage-pad max-width-640">
    <h1 class="page">Classes</h1>
    <p class="sub">The class order here becomes the class index in exported YOLO labels —
      keep it stable once you start training.</p>
    <div class="row mb-16">
      <input class="input flex-1" id="clsName" placeholder="New class name">
      <button class="btn primary" id="clsAdd">Add class</button>
    </div>
    <div id="clsList"></div>
    <div class="card mt-16" id="clsProposals" hidden></div>
    <h2 class="page mt-28 fs-16">Labeling guidelines</h2>
    <p class="sub">Rules that apply to every class — occlusion, truncation, crowds, reflections. Agents read
      them before every run.</p>
    <textarea class="input" id="projGuidelines" rows="4" style="width:100%"
      placeholder="e.g. Label an object if at least a third of it is visible. Don't label reflections.">${esc(p.guidelines || "")}</textarea>
    <h2 class="page mt-28 fs-16">Agents</h2>
    <p class="sub">What an AI agent connected over MCP may do in this project. Nothing an agent or a model
      produced is final until it is approved.</p>
    <div class="card" id="agentPolicy">
      <label class="field-row">Review
        <select class="input" data-set="review_mode">
          <option value="full_review">Agent triages, a person approves</option>
          <option value="agent_review">Agent triages</option>
          <option value="model_only">Structural checks only</option></select></label>
      <label class="field-row" title="With a hosted agent, pictures it looks at are sent to its model provider">What the agent may see
        <select class="input" data-set="agent_visual_access">
          <option value="full">Full images</option>
          <option value="crops_only">Object crops only</option>
          <option value="off">Nothing — statistics and geometry only</option></select></label>
      <label class="chk"><input type="checkbox" data-set="agent_can_approve"> Agent may approve images</label>
      <label class="chk mt-6" title="An agent labels or fixes images and sample-checks them, then marks them “review”. Off: Bootstrap learns only from what you labeled or approved.">
        <input type="checkbox" data-set="bootstrap_uses_reviewed"> Bootstrap also learns from images an agent marked “review”</label>
    </div></div>`;
  $("#projGuidelines").onchange = async e => {
    try { S.project = await API.updateProject(p.id, { guidelines: e.target.value }); toast("Guidelines saved.", "ok"); }
    catch (e2) { err(e2); }
  };
  $$("#agentPolicy [data-set]").forEach(el => {
    const key = el.dataset.set, cur = (p.settings || {})[key];
    if (el.type === "checkbox") el.checked = !!cur; else el.value = cur;
    el.onchange = async () => {
      const value = el.type === "checkbox" ? el.checked : el.value;
      if (key === "agent_can_approve" && value &&
          !confirm("Let an agent approve images? Approved images go into dataset versions without a person looking at them.")) {
        el.checked = false; return;
      }
      try { S.project = await API.updateProject(p.id, { settings: { [key]: value } }); toast("Saved.", "ok"); }
      catch (e2) { err(e2); }
    };
  });
  let waiting = 0;                       // images with SAM-outlined objects that still need a class
  API.images(p.id).then(ims => { waiting = ims.filter(im => im.proposal_count > 0).length; render(); }).catch(() => {});

  function render() {
    $("#clsList").innerHTML = S.project.classes.map((c, i) => `
      <div class="class-row" data-id="${c.id}">
        <input type="color" value="${c.color}" title="Class color">
        <span class="swatch" style="background:${c.color}"></span>
        <span class="nm" contenteditable spellcheck="false">${esc(c.name)}</span>
        <span class="idx">idx ${i} · key ${i < 9 ? i + 1 : i === 9 ? 0 : "—"}</span>
        <button class="btn ghost small">✕</button>
        <textarea class="input cls-desc" rows="1" placeholder="What counts as “${esc(c.name)}”, and what doesn't — for annotators and agents">${esc(c.description || "")}</textarea>
      </div>`).join("") || `<div class="empty">No classes yet — add one above.</div>`;
    const box = $("#clsProposals");
    box.hidden = !(waiting && S.project.classes.length);
    if (!box.hidden) {
      box.innerHTML = `<div class="row items-center justify-space-between gap-12">
        <span class="sub m-0">SAM outlined objects in <b>${waiting}</b> image(s) — they're waiting for a class.</span>
        <button class="btn primary" id="clsLabelFound">Label them →</button></div>`;
      $("#clsLabelFound").onclick = () => openView("annotate", { scope: "proposals" });
    }
    $$(".class-row").forEach(row => {
      const cid = +row.dataset.id;
      $("input[type=color]", row).onchange = async e => {
        try { await API.updateClass(p.id, cid, { color: e.target.value }); refresh(); } catch (e2) { err(e2); }
      };
      $(".nm", row).onblur = async e => {
        try { await API.updateClass(p.id, cid, { name: e.target.textContent.trim() }); refresh(); } catch (e2) { err(e2); }
      };
      $(".cls-desc", row).onchange = async e => {
        try { await API.updateClass(p.id, cid, { description: e.target.value }); toast("Description saved.", "ok"); }
        catch (e2) { err(e2); }
      };
      $("button", row).onclick = async () => {
        if (!confirm("Delete class and all of its annotations?")) return;
        try { await API.deleteClass(p.id, cid); refresh(); } catch (e2) { err(e2); }
      };
    });
  }
  async function refresh() { S.project = await API.project(p.id); render(); }
  $("#clsAdd").onclick = async () => {
    const name = $("#clsName").value.trim();
    if (!name) return;
    try { await API.addClass(p.id, { name }); $("#clsName").value = ""; refresh(); } catch (e) { err(e); }
  };
  $("#clsName").onkeydown = e => { if (e.key === "Enter") $("#clsAdd").click(); };
  render();
}
