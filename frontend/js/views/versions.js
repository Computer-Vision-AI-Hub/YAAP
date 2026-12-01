/* ── versions ─────────────────────────────────────────────────────── */
function healthHtml(h, task) {
  const bar = (n, max, color = "var(--teal)") =>
    `<span class="hl-bar"><i style="width:${max ? Math.round(100 * n / max) : 0}%;background:${color}"></i></span>`;
  const sc = h.score >= 80 ? "var(--teal)" : h.score >= 50 ? "var(--amber)" : "var(--red)";
  const imgTotal = h.total_images || 1;
  const splitRows = ["train", "val", "test"].map(s => `
    <div class="hl-row"><span>${s}</span>${bar(h.images[s], imgTotal)}
      <span class="mono">${h.images[s]} img · ${Math.round(100 * h.images[s] / imgTotal)}%${task === "classify" ? "" : ` · ${h.empty_images[s]} empty`}</span></div>`).join("");
  const maxCls = Math.max(1, ...h.classes.map(c => c.total));
  const clsRows = h.classes.map(c => `
    <div class="hl-row"><span title="${esc(c.name)}">${esc(c.name)}</span>
      <span class="hl-stack" style="width:${Math.round(100 * c.total / maxCls)}%">
        <i style="flex:${c.train};background:var(--teal)" title="train ${c.train}"></i>
        <i style="flex:${c.val};background:var(--amber)" title="val ${c.val}"></i>
        <i style="flex:${c.test};background:var(--blue)" title="test ${c.test}"></i></span>
      <span class="mono">${c.total} <span class="color-muted">(${c.train}/${c.val}/${c.test})</span></span></div>`).join("");
  const warn = h.warnings.map(w => `<div class="hl-warn ${w.level}">${w.level === "error" ? "✕" : w.level === "warn" ? "⚠" : "ℹ"} ${esc(w.msg)}</div>`).join("")
    || `<div class="hl-warn ok">✓ No issues found.</div>`;
  const maxH = Math.max(1, ...h.boxes_per_image.hist);
  const hist = h.boxes_per_image.hist.map((n, i) =>
    `<span class="hl-col" title="${i === 10 ? "10+" : i} per image: ${n} image(s)"><i style="height:${Math.round(100 * n / maxH)}%"></i><b>${i === 10 ? "10+" : i}</b></span>`).join("");
  const kv = o => Object.entries(o).map(([k, v]) => `${k} <b>${v}</b>`).join(" · ") || "—";
  return `<div class="health">
    <div class="hl-score" style="color:${sc}">${h.score}<small>/100 health</small></div>
    <div class="hl-warns">${warn}</div>
    <h3 class="sect">Splits</h3>${splitRows}
    <h3 class="sect">Labels per class <span class="sub fs-11">(train / val / test)</span></h3>${clsRows || "—"}
    <p class="sub">${h.labels_total} label(s)${h.imbalance_ratio ? ` · imbalance ${h.imbalance_ratio}:1` : ""}</p>
    ${task === "classify" ? "" : `
    <h3 class="sect">Objects per image · mean ${h.boxes_per_image.mean}, max ${h.boxes_per_image.max}</h3>
    <div class="hl-hist">${hist}</div>
    <h3 class="sect">Object size &amp; shape</h3>
    <p class="sub">size: ${kv(h.box_size)}<br>shape: ${kv(h.aspect)}</p>`}
    <h3 class="sect">Duplicates</h3>
    <p class="sub">within a split <b>${h.duplicates.within_split}</b> · across splits (leakage) <b>${h.duplicates.cross_split}</b></p>
  </div>`;
}

async function viewVersions() {
  const p = S.project;
  $("#stage").innerHTML = `<div class="stage-pad max-width-820">
    ${groupTabs(DATASET_TABS, "versions")}
    <h1 class="page">Versions</h1>
    <p class="sub">Frozen datasets in ultralytics layout. Download the zip or train on it directly
      from the Train tab — the folder path inside <span class="mono">data/</span> is shown per version.</p>
    <div id="verList"></div></div>`;

  async function render() {
    let versions = [];
    try { versions = await API.versions(p.id); } catch (e) { return err(e); }
    $("#verList").innerHTML = versions.map(v => {
      const st = v.stats || {}, src = st.source_images || {}, total = st.source_images_total ?? 0;
      const pct = n => total ? Math.round((n / total) * 100) : 0;
      const meta = v.status === "ready"
        ? `${st.format === "coco" ? "YOLO+COCO" : "YOLO"} · ${total} image(s) · train ${src.train ?? 0} (${pct(src.train ?? 0)}%) · ` +
          `val ${src.val ?? 0} (${pct(src.val ?? 0)}%) · test ${src.test ?? 0} (${pct(src.test ?? 0)}%)` +
          (st.annotations != null ? ` · ${st.annotations} labels` : "") +
          (st.tiny_dropped ? ` · ${st.tiny_dropped} label(s) too small after the resize, left out` : "") : (st.error || "");
      const missing = [...(st.skipped || []), ...(st.bad_annotations || []).map(b => "broken label left out — " + b)];
      return `<div class="v-row">
        <span class="vname">${esc(v.name)}</span>
        <span class="pill ${v.status}">${v.status}</span>
        <span class="meta">${esc(meta)}</span>
        ${missing.length ? `<span class="pill failed" title="${esc(missing.slice(0, 20).join("\n"))}">⚠ ${(st.skipped || []).length} not exported · ${(st.bad_annotations || []).length} broken label(s)</span>` : ""}
        ${v.status === "ready" ? `<button class="btn small" data-health="${v.id}" title="Dataset health statistics">♥ Health</button>` : ""}
        ${v.status === "ready" ? `<a class="btn small" href="${API.versionZip(p.id, v.id)}">⬇ zip</a>` : ""}
        <button class="btn ghost small" data-del="${v.id}">✕</button>
      </div>`;
    }).join("") || `<div class="empty">No versions yet — use Generate.</div>`;
    $$("[data-del]").forEach(b => b.onclick = async () => {
      try { await API.deleteVersion(p.id, +b.dataset.del); render(); } catch (e) { err(e); }
    });
    $$("[data-health]").forEach(b => b.onclick = async () => {
      const v = versions.find(x => x.id === +b.dataset.health);
      b.disabled = true;
      try { openViewer(`Dataset health · ${v.name}`, healthHtml(await API.versionHealth(p.id, v.id), p.task_type),
                       { hint: "computed from the exported files" }); }
      catch (e) { err(e); }
      b.disabled = false;
    });
  }
  await render();
  S.verPoll = setInterval(render, 3000);
}
