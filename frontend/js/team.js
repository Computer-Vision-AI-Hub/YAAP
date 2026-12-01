/* YAAP team mode — main's pages: members and keys, handing images out. (YAAP_TEAM=1) */
const TEAM_TABS = [["team", "Members"], ["distribute", "Distribute"]];
const TEAM_STATES = [["new", "New"], ["auto", "Auto"], ["labeled", "Labeled"], ["ready", "Ready"], ["fix", "Needs fix"]];
const teamWhen = t => t ? new Date(t + "Z").toLocaleString() : "—";
const memberDot = m => `<span class="member-dot" style="background:${esc(m.color)}"></span>`;

// The Team rail group only shows on installs started with YAAP_TEAM=1.
async function loadTeamStatus() {
  try { S.team = await API.teamStatus(); } catch (_) { S.team = { enabled: false }; }
  $$(".team-only").forEach(el => { el.hidden = !S.team.enabled; });
}

async function viewTeam() {
  const seq = S.navSeq, p = S.project;
  let members, events, st;
  try { [members, events, st] = await Promise.all([API.teamMembers(), API.teamEvents(), API.teamStatus()]); }
  catch (e) { return err(e); }
  if (seq !== S.navSeq) return;
  const left = m => {
    if (m.status !== "active") return m.status;
    const d = Math.ceil((new Date(m.expires_at + "Z") - Date.now()) / 864e5);
    return d <= 1 ? "expires today" : `${d} days left`;
  };
  $("#stage").innerHTML = `<div class="stage-pad max-width-900">
    ${groupTabs(TEAM_TABS, "team")}
    <h1 class="page">Team</h1>
    <p class="sub">People who annotate on this computer from their own browser. Each gets a key that works only
      for the images you hand them, and stops working when it expires or you revoke it.</p>
    <div class="card ${st.hosting ? "tab-red-card" : ""}" id="tmHost">
      <div class="row">
        <div class="flex-1 minw-260">
          <b>${st.hosting ? "Hosting is on" : "Hosting is off"}</b>
          <div class="sub m-4-0-0">${st.hosting
            ? `Members on your network can reach this computer on port ${st.port}. Switch it off when the session is over.`
            : `Nobody can connect. Switching it on opens port ${st.port} to your local network — only people with a key get in.`}</div>
        </div>
        <button class="btn ${st.hosting ? "" : "danger"}" id="tmHostBtn">${st.hosting ? "Stop hosting" : "Start hosting"}</button>
      </div>
      <div class="row mt-12">
        <label class="chk flex-1">This computer's address
          <input class="input mono flex-1 minw-160" id="tmAddrs" value="${esc(st.addrs.join(", "))}" placeholder="192.168.1.20"></label>
        <button class="btn small" id="tmAddrSave">Save</button>
      </div>
      ${st.addrs.length ? `<div class="sub m-10-0-0">Members open: ${st.addrs.map(a =>
        `<code class="mono team-url">https://${esc(a)}:${st.port}</code>`).join(" ")}</div>` : `<div class="sub m-10-0-0">Enter the address other computers reach this one at (for example 192.168.1.20).</div>`}
      ${st.fingerprint ? `<details class="sub m-8-0-0"><summary>Certificate fingerprint — members compare it before accepting their browser's warning</summary>
        <code class="mono wb-break-all">${esc(st.fingerprint)}</code></details>` : ""}
    </div>
    <div class="card">
      <div class="row">
        <input class="input flex-1 minw-180" id="tmName" placeholder="Name" maxlength="40">
        <label class="chk">Key valid for <input class="input" id="tmDays" type="number" min="1" max="90" value="7" style="width:70px"> days</label>
        <button class="btn primary" id="tmAdd">Add member</button>
      </div>
      <div id="tmKey" hidden></div>
    </div>
    <h3 class="sect">Members</h3>
    <div class="card p-0-0-0-18">${members.map(m => `
      <div class="team-row">
        ${memberDot(m)}<b class="flex-1">${esc(m.name)}</b>
        <span class="chip mono" title="Last 4 characters of the key">…${esc(m.key_hint)}</span>
        <span class="team-st ${m.status}">${left(m)}</span>
        <span class="sub m-0 minw-150">${m.status === "revoked" ? "" : m.online ? "online" : m.last_seen_at ? "seen " + teamWhen(m.last_seen_at) : "not signed in yet"}</span>
        ${m.status !== "revoked" ? `<button class="btn small" data-extend="${m.id}" title="Make the key valid for 7 more days from now">+7 days</button>
          <button class="btn small danger" data-revoke="${m.id}">Revoke</button>` : ""}
      </div>`).join("") || `<div class="empty border-0">No members yet.</div>`}</div>
    <h3 class="sect">Team log</h3>
    <div class="card">${events.map(e => `<div class="ev-row"><span class="mono sub m-0">${teamWhen(e.created_at)}</span>
      ${esc(e.message)}</div>`).join("") || `<div class="empty border-0">Nothing yet.</div>`}</div>
  </div>`;
  const addrs = () => $("#tmAddrs").value.split(/[\s,]+/).filter(Boolean);
  $("#tmHostBtn").onclick = async () => {
    if (!st.hosting && !confirm(`Open port ${st.port} to your local network? Only people with a key can sign in.`)) return;
    try { await API.teamHosting({ on: !st.hosting, addrs: addrs() }); viewTeam(); } catch (e) { err(e); }
  };
  $("#tmAddrSave").onclick = async () => {
    try { await API.teamHosting({ on: st.hosting, addrs: addrs() }); toast("Address saved.", "ok"); viewTeam(); } catch (e) { err(e); }
  };
  $("#tmAdd").onclick = async () => {
    try {
      const m = await API.teamAddMember({ name: $("#tmName").value, days: +$("#tmDays").value || 7 });
      await viewTeam();
      const box = $("#tmKey");
      box.hidden = false;
      box.innerHTML = `<div class="team-key"><div class="sub m-0-0-6">Key for <b>${esc(m.name)}</b> — shown only now. Send it to them.</div>
        <div class="row"><code class="mono" id="tmKeyText">${esc(m.key)}</code><button class="btn small" id="tmCopy">Copy</button></div></div>`;
      $("#tmCopy").onclick = () => navigator.clipboard?.writeText(m.key).then(() => toast("Key copied.", "ok"));
    } catch (e) { err(e); }
  };
  $$("[data-extend]").forEach(b => b.onclick = async () => {
    try { await API.teamExtend(+b.dataset.extend, { days: 7 }); viewTeam(); } catch (e) { err(e); }
  });
  $$("[data-revoke]").forEach(b => b.onclick = async () => {
    const m = members.find(x => x.id === +b.dataset.revoke);
    if (!confirm(`Revoke ${m.name}'s key? It stops working at once, and the images they have not finished come back to you.`)) return;
    try {
      const r = await API.teamRevoke(m.id);
      toast(`Key revoked${r.reclaimed ? ` — ${r.reclaimed} image(s) came back to you` : ""}.`, "ok");
      viewTeam();
    } catch (e) { err(e); }
  });
}

async function viewDistribute() {
  const seq = S.navSeq, p = S.project;
  let members, health, board;
  try { [members, health, board] = await Promise.all([API.teamMembers(), API.health(p.id), API.teamProgress(p.id)]); }
  catch (e) { return err(e); }
  if (seq !== S.navSeq) return;
  const active = members.filter(m => m.status === "active");
  const by = health.by_status || {};
  $("#stage").innerHTML = `<div class="stage-pad max-width-900">
    ${groupTabs(TEAM_TABS, "distribute")}
    <h1 class="page">Distribute</h1>
    <p class="sub">Hand images of <b>${esc(p.name)}</b> to members. While an image is with a member, only they can
      change it; when they press Done it comes to your Review.</p>
    ${active.length ? `<div class="card">
      <h3 class="sect mt-0">Which images</h3>
      <div class="row" id="dsStates">${TEAM_STATES.map(([k, label]) => `
        <label class="chk"><input type="checkbox" value="${k}" ${k === "new" ? "checked" : ""}> ${label} <span class="mono">${by[k] || 0}</span></label>`).join("")}</div>
      <h3 class="sect">Who, and how big a share</h3>
      <div id="dsMembers">${active.map(m => `
        <div class="team-row border-0 minh-40">
          <label class="chk flex-1"><input type="checkbox" data-m="${m.id}" checked> ${memberDot(m)}${esc(m.name)}</label>
          <input class="input width-80" type="number" min="0" step="1" value="1" data-share="${m.id}" title="Share: 2 gets twice as many as 1">
        </div>`).join("")}
        <div class="team-row border-0 minh-40">
          <span class="sub flex-1" title="Images you keep stay unassigned">You keep a share of</span>
          <input class="input" type="number" min="0" step="1" value="0" id="dsMain" style="width:80px">
        </div></div>
      <div class="row mt-10">
        <label class="chk">Order <select class="input" id="dsStrategy" style="width:auto">
          <option value="random">Random</option><option value="sequential">In order</option></select></label>
        <span class="flex-1"></span>
        <button class="btn" id="dsPreview">Preview</button>
        <button class="btn primary" id="dsGo" disabled>Distribute</button>
      </div>
      <div id="dsOut" class="sub m-12-0-0"></div>
    </div>` : `<div class="empty">Add a member first (Members tab).</div>`}
    <h3 class="sect">With members now</h3>
    <div class="card p-0-0-0-18">${board.members.map(m => `
      <div class="team-row">${memberDot(m)}<b class="flex-1">${esc(m.name)}</b>
        <span class="chip mono">${m.assigned + m.rejected} working</span>
        <span class="chip mono">${m.submitted} to review</span>
        <span class="chip mono">${m.approved} approved</span>
        ${m.assigned + m.rejected + m.submitted ? `<button class="btn small" data-reclaim="${m.id}">Take back</button>` : ""}
      </div>`).join("") || `<div class="empty border-0">Nothing handed out yet.</div>`}</div>
  </div>`;
  const body = () => ({
    members: $$("#dsMembers [data-m]:checked").map(c => ({ id: +c.dataset.m, share: +$(`[data-share="${c.dataset.m}"]`).value || 0 })),
    states: $$("#dsStates input:checked").map(c => c.value),
    strategy: $("#dsStrategy").value, main_share: +$("#dsMain").value || 0, seed: S.distSeed,
  });
  if (active.length) {
    S.distSeed = S.distSeed || Math.floor(Math.random() * 1e9);
    $("#dsPreview").onclick = async () => {
      try {
        const r = await API.teamPreview(p.id, body());
        $("#dsOut").innerHTML = `${r.total} image(s): ` + r.members.map(m => `${memberDot(m)}${esc(m.name)} <b>${m.count}</b>`).join(" · ")
          + (r.main ? ` · you keep <b>${r.main}</b>` : "")
          + (r.already_assigned ? ` <span class="faint">(${r.already_assigned} more are already with a member)</span>` : "");
        $("#dsGo").disabled = !r.members.some(m => m.count);
      } catch (e) { $("#dsGo").disabled = true; err(e); }
    };
    $$("#dsStates input, #dsMembers input, #dsMain, #dsStrategy").forEach(el => el.onchange = () => { $("#dsGo").disabled = true; });
    $("#dsGo").onclick = async () => {
      try {
        const r = await API.teamDistribute(p.id, body());
        S.distSeed = 0;
        toast(`✓ Handed out ${r.members.reduce((n, m) => n + m.count, 0)} image(s).`, "ok");
        viewDistribute();
      } catch (e) { err(e); }
    };
  }
  $$("[data-reclaim]").forEach(b => b.onclick = async () => {
    const m = board.members.find(x => x.id === +b.dataset.reclaim);
    if (!confirm(`Take back every image ${m.name} has not had approved yet? Work they saved stays on the images.`)) return;
    try { const r = await API.teamReclaim(p.id, { member_id: m.id }); toast(`${r.reclaimed} image(s) taken back.`, "ok"); viewDistribute(); }
    catch (e) { err(e); }
  });
}
