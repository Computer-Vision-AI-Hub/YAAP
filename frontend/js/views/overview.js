/* ── overview: where the project stands and what to do next ──────── */
const STATUS_LABEL = { new: "New", auto: "Auto", labeled: "Labeled", ready: "Ready", fix: "Needs fix", approved: "Approved" };
const STATUS_HELP = {
  new: "nothing on it yet", auto: "a model labeled it, nobody has looked", labeled: "a person labeled it",
  ready: "passed the checks, waiting for you", fix: "sent back — the note says what", approved: "approved: training data",
};
// Overview's team table: a member's "to review" count opens the Review queue on that member's images
document.addEventListener("click", e => {
  const a = e.target.closest?.("[data-review-member]");
  if (a) setHandoff("review", { member: a.dataset.reviewMember });
});
async function viewOverview() {
  const seq = S.navSeq;
  const p = S.project;
  let health, cover, events = [];
  try {
    [health, cover] = await Promise.all([API.health(p.id), API.coverage(p.id)]);
    const feed = await API.activity(p.id);
    events = (feed.events || feed).slice(0, 6);
  } catch (e) { if (!health) return err(e); }
  let board = null;                                   // team mode: what is with each member
  if (S.team?.enabled) { try { board = await API.teamProgress(p.id); } catch (_) {} }
  if (seq !== S.navSeq) return;
  const by = health.by_status || {};
  const total = health.images || 0;
  const n = k => by[k] || 0;
  const waiting = n("auto") + n("labeled") + n("ready");
  const who = { agent: "agent", person: "you", nobody: "" }[cover?.who] || "";
  const next = cover && cover.stage !== "done" ? cover.next_step : "Every image is approved — generate a dataset version.";
  const act = [];                                               // the buttons that fit the next step
  if (!total) act.push(["Upload images", "images", true]);
  else {
    if (cover?.who === "person" && ["label_examples", "label_missing"].includes(cover.stage)) act.push(["Label images", "annotate", true]);
    if (waiting) act.push([`Review ${waiting} image${waiting === 1 ? "" : "s"}`, "review", cover?.who === "person" && cover.stage === "review"]);
    if (cover?.who === "agent") act.push(["Let an agent do this", "autolabel", true]);
    if (n("new")) act.push(["Auto-label", "autolabel", false]);
    if (n("approved")) act.push(["Generate a dataset", "generate", false]);
  }
  $("#stage").innerHTML = `<div class="stage-pad max-width-none">
    <h1 class="page">${esc(p.name)}</h1>
    <p class="sub">${esc(p.description || "")}${p.description ? " · " : ""}${p.task_type} · ${p.classes.length} class${p.classes.length === 1 ? "" : "es"}</p>

    <div class="card ov-next">
      <div class="ov-next-head">What's next${who ? ` <span class="chip mono ov-who ${cover.who}">${who}</span>` : ""}</div>
      <div class="ov-next-body">${esc(next)}</div>
      <div class="row gap-8 mt-12">${act.map(([label, view, primary]) =>
        `<a class="btn ${primary ? "primary" : ""}" href="#/p/${p.id}/${view}">${esc(label)}</a>`).join("")}</div>
    </div>

    <h3 class="sect">Images <span class="mono faint fs-12">${total}</span></h3>
    ${total ? `<div class="ov-bar" title="images by state">${Object.keys(STATUS_LABEL).filter(k => n(k)).map(k =>
        `<a class="ov-seg st-${k}" style="flex:${n(k)}" href="#/p/${p.id}/images" data-st="${k}"
           title="${STATUS_LABEL[k]}: ${n(k)} — ${STATUS_HELP[k]}">${n(k) / total > 0.06 ? n(k) : ""}</a>`).join("")}</div>
      <div class="ov-legend">${Object.keys(STATUS_LABEL).map(k =>
        `<span title="${STATUS_HELP[k]}"><i class="ov-dot st-${k}"></i>${STATUS_LABEL[k]} <b class="mono">${n(k)}</b></span>`).join("")}</div>`
      : `<div class="empty">No images yet.</div>`}

    ${board?.members.length ? `<h3 class="sect">Team <a class="ov-more" href="#/p/${p.id}/distribute">Distribute →</a></h3>
      <table class="fb-table ov-table" id="ovTeam"><tr><th>Member</th><th>Working</th><th>To review</th><th>Approved</th><th>Sent back</th><th>Last seen</th></tr>
        ${board.members.map(m => `<tr><td><span class="member-dot" style="background:${esc(m.color)}"></span>${esc(m.name)}
            ${m.online ? `<span class="online-dot" title="online now"></span>` : ""}</td>
          <td>${m.assigned + m.rejected}</td>
          <td>${m.submitted ? `<a href="#/p/${p.id}/review" data-review-member="${esc(m.name)}">${m.submitted}</a>` : 0}</td>
          <td>${m.approved}</td>
          <td>${m.sent_back}${m.reject_rate != null ? ` <span class="faint">(${Math.round(m.reject_rate * 100)}%)</span>` : ""}</td>
          <td class="faint">${m.online ? "now" : m.last_seen_at ? new Date(m.last_seen_at + "Z").toLocaleString() : "never"}</td></tr>`).join("")}
      </table>` : ""}

    <div class="ov-cols">
      <div>
        <h3 class="sect">Classes</h3>
        <table class="fb-table ov-table"><tr><th>Class</th><th>Objects</th><th>Images</th><th>Labeled by</th></tr>
          ${(cover?.classes || []).map(c => {
            const hc = (health.classes || []).find(x => x.id === c.class_id) || {};
            return `<tr><td><span class="swatch" style="background:${(p.classes.find(x => x.id === c.class_id) || {}).color || "#999"}"></span>${esc(c.class)}</td>
              <td>${hc.objects ?? 0}</td><td>${hc.images ?? 0}</td>
              <td>${c.state === "needs_your_labels" ? "<b>you only</b>" : esc(c.labeled_by)}${c.state === "partial" ? ` <span class="faint">· missing on ${c.images_missing_it}</span>` : ""}</td></tr>`;
          }).join("") || `<tr><td colspan="4" class="faint">No classes yet — <a href="#/p/${p.id}/classes">add some</a>.</td></tr>`}
        </table>
        ${(health.warnings || []).length ? `<ul class="ov-warn">${health.warnings.slice(0, 4).map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : ""}
      </div>
      <div>
        <h3 class="sect">Recent activity <a class="faint fs-12 ml-8" href="#/p/${p.id}/activity">all →</a></h3>
        <div class="ov-feed">${events.map(e => `<div class="ev-row"><span class="ev-actor ${esc(e.actor)}">${esc(e.actor)}</span>${esc(e.message)}</div>`).join("")
          || `<div class="empty p-16">Nothing yet.</div>`}</div>
      </div>
    </div>
  </div>`;
}
