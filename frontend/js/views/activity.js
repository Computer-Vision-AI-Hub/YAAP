/* ── activity: jobs + feed ────────────────────────────────────────── */
const FLAG_HELP = {
  invalid_geometry: "A shape is outside the image or has no size",
  agent_doubt: "An agent was unsure — see its note",
  overlap_dup: "Two shapes of one class on the same object",
  low_conf: "A prediction with low confidence",
  count_outlier: "Far more or fewer objects than usual",
  size_outlier: "An object far larger or smaller than usual for its class",
  below_min_size: "An object smaller than its class's size floor",
  edge_truncated: "A shape touches the image border",
  model_disagree: "Two models disagreed",
  box_mask_mismatch: "The box and the mask disagree",
};
const JOB_LABEL = { autolabel: "Auto-label", find_all: "Find all", find_proposals: "Find all (outlines)", boxes_to_outlines: "Boxes → outlines",
                    bootstrap: "Bootstrap", score: "Uncertainty ranking", train: "Training" };
async function viewActivity() {
  const seq = S.navSeq, p = S.project;
  const when = t => t ? new Date(t + "Z").toLocaleString() : "";
  async function load() {
    let jobs, events;
    try { [jobs, events] = await Promise.all([API.allJobs(p.id), API.activity(p.id)]); } catch (e) { return err(e); }
    if (seq !== S.navSeq) return;
    const open = new Set($$("#jobList details[open]").map(d => d.dataset.id));
    $("#actBody").innerHTML = `<div id="jobList">${jobs.jobs.map(j => `
        <details class="card job-row" data-id="${j.id}" ${open.has(String(j.id)) ? "open" : ""}>
          <summary>
            <span class="job-st ${j.status}">${j.status.replace("_", " ")}</span>
            <b>${esc(JOB_LABEL[j.type] || j.type)}</b> <span class="mono">#${j.id}</span>
            <span class="chip mono">${j.processed}/${j.total}</span>
            ${j.actor === "agent" ? `<span class="src-agent">${esc(j.agent || "agent")}</span>` : ""}
            <span class="sub m-0-0-0-auto">${when(j.created_at)}</span>
            ${["queued", "running"].includes(j.status) ? `<button class="btn small" data-cancel="${j.id}">Cancel</button>` : ""}
            ${j.can_rollback ? `<button class="btn small ghost" data-rollback="${j.id}" title="Undo this run's annotations">Roll back</button>` : ""}
          </summary>
          ${j.error ? `<div class="sub color-var--dangerE5484D">${esc(j.error)}</div>` : ""}
          <pre class="mono job-detail">${esc(JSON.stringify({ params: j.params, result: { ...j.result, labeled_image_ids: undefined } }, null, 1))}</pre>
        </details>`).join("") || `<div class="empty">No jobs yet — run Auto-label, or connect an agent.</div>`}</div>
      <h2 class="page mt-28 fs-16">Feed</h2>
      <div class="card" id="evList">${events.events.map(e => `
        <div class="ev-row"><span class="mono sub m-0">${when(e.created_at)}</span>
          <span class="ev-actor ${e.actor}">${e.actor}</span> ${esc(e.message)}</div>`).join("")
        || `<div class="empty">Nothing yet.</div>`}</div>`;
    $$("[data-cancel]").forEach(b => b.onclick = async ev => {
      ev.preventDefault();
      try { await API.cancelJob(p.id, +b.dataset.cancel); load(); } catch (e) { err(e); }
    });
    $$("[data-rollback]").forEach(b => b.onclick = async ev => {
      ev.preventDefault();
      if (!confirm(`Roll back job #${b.dataset.rollback}? Its annotations are removed; edits made since are kept.`)) return;
      try {
        const r = await API.rollbackJob(p.id, +b.dataset.rollback);
        toast(`Rolled back: ${r.removed} removed, ${r.restored} restored` +
              (r.kept_later_edits ? `, ${r.kept_later_edits} kept (edited since)` : "") + ".", "ok", 8000);
        load();
      } catch (e) { err(e); }
    });
  }
  $("#stage").innerHTML = `<div class="stage-pad max-width-900">
    <h1 class="page">Activity</h1>
    <p class="sub">Every model run in this project — started by you or by an agent — and what happened.
      A finished run can be rolled back: the annotations it added are removed, the ones it replaced
      come back, and anything edited since is kept.</p>
    <div class="card mb-12" id="covCard">
      <b>Where this project stands</b>
      <div id="covBody" class="sub m-6-0-0">Loading…</div></div>
    <div class="card" id="fbCard">
      <b>Tell the agent what's wrong</b>
      <p class="sub m-4-0-8">Short remarks about labels you had to fix — it tunes prompts, class
        descriptions and the next Bootstrap round from these and from your corrections.</p>
      <div class="row gap-8 items-flex-start">
        <select class="input" id="fbClass" style="max-width:170px"><option value="">Any class</option>
          ${p.classes.map(c => `<option value="${c.id}">${esc(c.name)}</option>`).join("")}</select>
        <textarea class="input flex-1" id="fbText" rows="2" maxlength="500"
          placeholder="e.g. USB boxes should include the sticker · misses 40_pins when the board is rotated"></textarea>
        <button class="btn primary" id="fbSend">Send</button></div>
      <div id="fbStats" class="sub m-10-0-0"></div></div>
    <div class="mt-20" id="actBody"></div></div>`;
  async function loadCoverage() {
    try {
      const c = await API.coverage(p.id);
      const who = { agent: "agent", person: "you", nobody: "" }[c.who] || "";
      $("#covBody").innerHTML = `<div class="mb-8"><b>${who ? who + ": " : ""}</b>${esc(c.next_step)}</div>
        <table class="fb-table"><tr><th>Class</th><th>Labeled by</th><th>Your images</th><th>Machine objects</th>
        <th>Missing on</th></tr>${c.classes.map(x => `<tr><td>${esc(x.class)}</td>
          <td>${x.state === "needs_your_labels" ? "<b>you only — needs your labels</b>" : esc(x.labeled_by)}</td>
          <td>${x.your_images}</td><td>${Object.values(x.machine_objects).reduce((a, b) => a + b, 0)}</td>
          <td>${x.images_missing_it == null ? "–" : x.images_missing_it + " image(s)"}</td></tr>`).join("")}</table>`;
    } catch (_) { $("#covBody").textContent = ""; }
  }
  async function loadFeedback() {
    try {
      const f = await API.feedback(p.id);
      const rows = f.classes.filter(c => c.machine_objects || c.missed_by_machine);
      $("#fbStats").innerHTML = (rows.length ? `<table class="fb-table"><tr><th>Class</th><th>Machine objects</th>
        <th>Kept</th><th>Adjusted</th><th>Other class</th><th>Deleted</th><th>Missed</th></tr>${rows.map(c => `
        <tr><td>${esc(c.class)}</td><td>${c.machine_objects}</td><td>${c.kept}</td><td>${c.adjusted}</td>
        <td>${c.relabeled}</td><td>${c.deleted}</td><td>${c.missed_by_machine}</td></tr>`).join("")}</table>`
        : "Corrections show up here once you've reviewed images a model or agent labeled.") +
        (f.remarks.length ? `<div class="mt-8">${f.remarks.slice(0, 5).map(r =>
          `<div class="ev-row"><span class="ev-actor ${r.actor}">${r.actor}</span>${r.class ? `<b>${esc(r.class)}</b> ` : ""}${esc(r.text)}</div>`).join("")}</div>` : "");
    } catch (_) {}
  }
  $("#fbSend").onclick = async () => {
    const text = $("#fbText").value.trim();
    if (!text) return;
    try {
      await API.sendRemark(p.id, { text, class_id: $("#fbClass").value ? +$("#fbClass").value : null });
      $("#fbText").value = ""; toast("Sent — the agent reads it next time it runs.", "ok");
      loadFeedback(); loadCoverage(); load();
    } catch (e) { err(e); }
  };
  loadFeedback();
  loadCoverage();
  await load();
  S.jobPoll = setInterval(load, 4000);
}
