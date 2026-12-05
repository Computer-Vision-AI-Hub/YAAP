/* YAAP API client — thin fetch wrappers, and the one place where a request is made, retried and failed.

   Every failure is thrown as an Error with:
     .status   the HTTP status, or 0 when the server could not be reached
     .offline  true when the server could not be reached (no answer at all)
     .message  the server's "detail", or "YAAP isn't answering — is it still running?" when offline
   Pages keep their own handling of specific statuses (the editor merges on 409 and turns read-only on 423;
   a team member's browser goes to the key page on 401) — they see the same error, unchanged.

   Reads are retried: a GET that gets no answer, or a 502 / 503 / 504, is tried again after RETRY_DELAYS ms.
   Writes (POST / PUT / PATCH / DELETE) are NEVER retried — the editor's save protocol (annotate-save.js) decides
   itself when to send again, and a blind second POST could start a second job. */
const RETRY_DELAYS = [500, 1500];
const RETRY_STATUS = [502, 503, 504];
const OFFLINE_MESSAGE = "YAAP isn't answering — is it still running?";

const API = {
  retryDelays: RETRY_DELAYS,          // (tests set this to [0, 0])

  // fetch + JSON + the error shape + read retries. `extraHeaders`: the members' app adds its own.
  async request(url, opts = {}, extraHeaders = {}) {
    const method = (opts.method || "GET").toUpperCase();
    const delays = method === "GET" ? API.retryDelays : [];
    for (let attempt = 0; ; attempt++) {
      let r;
      try {
        r = await fetch(url, { headers: { "Content-Type": "application/json", ...extraHeaders }, ...opts });
      } catch (e) {
        if (!(e instanceof TypeError)) throw e;                       // an abort etc. is not "offline"
        if (attempt < delays.length) { await new Promise(res => setTimeout(res, delays[attempt])); continue; }
        throw Object.assign(new Error(OFFLINE_MESSAGE), { status: 0, offline: true });
      }
      if (r.ok) return r.json();
      if (RETRY_STATUS.includes(r.status) && attempt < delays.length) {
        await new Promise(res => setTimeout(res, delays[attempt]));
        continue;
      }
      let msg = r.statusText;
      try { msg = (await r.json()).detail || msg; } catch (_) {}
      throw Object.assign(new Error(msg), { status: r.status, offline: false });
    }
  },

  _j(url, opts = {}) { return API.request(url, opts); },

  // projects & classes
  projects:      ()            => API._j("/api/projects"),
  createProject: (b)           => API._j("/api/projects", { method: "POST", body: JSON.stringify(b) }),
  project:       (id)          => API._j(`/api/projects/${id}`),
  deleteProject: (id)          => API._j(`/api/projects/${id}`, { method: "DELETE" }),
  updateProject: (id, b)       => API._j(`/api/projects/${id}`, { method: "PATCH", body: JSON.stringify(b) }),
  // jobs, activity, quality (agents and people share these)
  allJobs:     (pid)           => API._j(`/api/projects/${pid}/jobs?limit=100`),
  cancelJob:   (pid, jid)      => API._j(`/api/projects/${pid}/jobs/${jid}/cancel`, { method: "POST" }),
  rollbackJob: (pid, jid)      => API._j(`/api/projects/${pid}/jobs/${jid}/rollback`, { method: "POST" }),
  activity:    (pid, jobId = 0) => API._j(`/api/projects/${pid}/activity?limit=200${jobId ? `&job_id=${jobId}` : ""}`),
  feedback:    (pid)           => API._j(`/api/projects/${pid}/feedback`),
  sendRemark:  (pid, b)        => API._j(`/api/projects/${pid}/feedback`, { method: "POST", body: JSON.stringify(b) }),
  coverage:    (pid)           => API._j(`/api/projects/${pid}/quality/coverage`),
  health:      (pid)           => API._j(`/api/projects/${pid}/quality/health`),
  validate:    (pid, b = {})   => API._j(`/api/projects/${pid}/quality/validate`, { method: "POST", body: JSON.stringify(b) }),
  annHistory:  (pid, iid, uid = "") => API._j(`/api/projects/${pid}/images/${iid}/annotations/history${uid ? `?uid=${uid}` : ""}`),
  annRestore:  (pid, iid, b)   => API._j(`/api/projects/${pid}/images/${iid}/annotations/restore`, { method: "POST", body: JSON.stringify(b) }),
  addClass:      (pid, b)      => API._j(`/api/projects/${pid}/classes`, { method: "POST", body: JSON.stringify(b) }),
  updateClass:   (pid, cid, b) => API._j(`/api/projects/${pid}/classes/${cid}`, { method: "PATCH", body: JSON.stringify(b) }),
  deleteClass:   (pid, cid)    => API._j(`/api/projects/${pid}/classes/${cid}`, { method: "DELETE" }),

  // team mode (main's side)
  teamStatus:     ()         => API._j("/api/team/status"),
  teamMembers:    ()         => API._j("/api/team/members"),
  teamEvents:     ()         => API._j("/api/team/events"),
  teamAddMember:  (b)        => API._j("/api/team/members", { method: "POST", body: JSON.stringify(b) }),
  teamExtend:     (id, b)    => API._j(`/api/team/members/${id}/extend`, { method: "POST", body: JSON.stringify(b) }),
  teamRevoke:     (id)       => API._j(`/api/team/members/${id}`, { method: "DELETE" }),
  teamPreview:    (pid, b)   => API._j(`/api/projects/${pid}/team/distribute/preview`, { method: "POST", body: JSON.stringify(b) }),
  teamDistribute: (pid, b)   => API._j(`/api/projects/${pid}/team/distribute`, { method: "POST", body: JSON.stringify(b) }),
  teamReclaim:    (pid, b)   => API._j(`/api/projects/${pid}/team/reclaim`, { method: "POST", body: JSON.stringify(b) }),
  teamHosting:    (b)        => API._j("/api/team/hosting", { method: "POST", body: JSON.stringify(b) }),
  teamApproveAll: (pid, b)   => API._j(`/api/projects/${pid}/team/approve-all`, { method: "POST", body: JSON.stringify(b) }),
  teamProgress:   (pid)      => API._j(`/api/projects/${pid}/team/progress`),

  // images
  images:      (pid)           => API._j(`/api/projects/${pid}/images`),
  deleteImage: (pid, iid)      => API._j(`/api/projects/${pid}/images/${iid}`, { method: "DELETE" }),
  deleteImages: (pid, ids)     => API._j(`/api/projects/${pid}/images/delete`, { method: "POST", body: JSON.stringify({ ids }) }),
  patchImage:  (pid, iid, b)   => API._j(`/api/projects/${pid}/images/${iid}`, { method: "PATCH", body: JSON.stringify(b) }),
  imageUrl:    (pid, iid)      => `/api/projects/${pid}/images/${iid}/file`,
  thumbUrl:    (pid, iid)      => `/api/projects/${pid}/images/${iid}/thumb`,
  async upload(pid, files, onOne) {
    const out = { created: [], skipped: [] };
    for (const f of files) {                       // sequential: keeps UI progress honest
      const fd = new FormData(); fd.append("files", f);
      const r = await fetch(`/api/projects/${pid}/images`, { method: "POST", body: fd });
      const j = await r.json();
      out.created.push(...(j.created || [])); out.skipped.push(...(j.skipped || []));
      onOne && onOne(f.name, j);
    }
    return out;
  },

  // annotations
  annotations:  (pid, iid)     => API._j(`/api/projects/${pid}/images/${iid}/annotations`),
  clearSplits:  (pid)          => API._j(`/api/projects/${pid}/images/clear-splits`, { method: "POST" }),
  // expectIds: the ids the client last loaded/saved — the server answers 409 if the image holds others
  saveAnnotations: (pid, iid, anns, expectIds = null) =>
    API._j(`/api/projects/${pid}/images/${iid}/annotations`,
      { method: "PUT", body: JSON.stringify({ annotations: anns, expect_ids: expectIds }) }),

  // models / inference
  models:    (pid, task)       => API._j(`/api/models?pid=${pid}&task=${task}`),
  autolabel:        (pid, b)   => API._j(`/api/projects/${pid}/autolabel`, { method: "POST", body: JSON.stringify(b) }),
  proposals:      (pid, iid)   => API._j(`/api/projects/${pid}/images/${iid}/proposals`),
  clearProposals: (pid, iid)   => API._j(`/api/projects/${pid}/images/${iid}/proposals`, { method: "DELETE" }),
  samFindAll:       (pid, b)   => API._j(`/api/projects/${pid}/sam/find-all`, { method: "POST", body: JSON.stringify(b) }),
  alScore:          (pid, b)   => API._j(`/api/projects/${pid}/active-learning/score`, { method: "POST", body: JSON.stringify(b) }),
  alState:          (pid)      => API._j(`/api/projects/${pid}/active-learning`),
  bootstrapState:   (pid)      => API._j(`/api/projects/${pid}/bootstrap`),
  bootstrap:        (pid, b)   => API._j(`/api/projects/${pid}/bootstrap`, { method: "POST", body: JSON.stringify(b) }),
  bootstrapRun:     (pid, bid) => API._j(`/api/projects/${pid}/bootstrap/${bid}`),
  stopBootstrap:    (pid, bid) => API._j(`/api/projects/${pid}/bootstrap/${bid}/stop`, { method: "POST" }),
  autolabelJob:     (pid, jid) => API._j(`/api/projects/${pid}/autolabel/${jid}`),
  autolabelPreview: (pid, jid) => API._j(`/api/projects/${pid}/autolabel/${jid}/preview`),
  testModel: (pid, b)          => API._j(`/api/projects/${pid}/test-model`, { method: "POST", body: JSON.stringify(b) }),
  device:    ()                => API._j("/api/system/device"),
  agents:    ()                => API._j("/api/system/agents"),
  setAgents: (on)              => API._j("/api/system/agents", { method: "PUT", body: JSON.stringify({ enabled: on }) }),
  async uploadWeight(file, task, pid) {
    const fd = new FormData(); fd.append("file", file);
    const r = await fetch(`/api/models/upload?task=${task}&pid=${pid}`, { method: "POST", body: fd });
    if (!r.ok) throw new Error((await r.json()).detail || "upload failed");
    return r.json();
  },

  // SAM
  samModels:  ()               => API._j("/api/sam/models"),
  samBoxesToOutlines: (pid, b) => API._j(`/api/projects/${pid}/sam/boxes-to-outlines`, { method: "POST", body: JSON.stringify(b || {}) }),
  samWarmup:  (b)              => API._j("/api/sam/warmup", { method: "POST", body: JSON.stringify(b || {}) }),
  samPredict: (pid, iid, b)    => API._j(`/api/projects/${pid}/images/${iid}/sam`, { method: "POST", body: JSON.stringify(b) }),

  // datasets
  versions:      (pid)         => API._j(`/api/projects/${pid}/versions`),
  createVersion: (pid, b)      => API._j(`/api/projects/${pid}/versions`, { method: "POST", body: JSON.stringify(b) }),
  deleteVersion: (pid, vid)    => API._j(`/api/projects/${pid}/versions/${vid}`, { method: "DELETE" }),
  versionHealth: (pid, vid)    => API._j(`/api/projects/${pid}/versions/${vid}/health`),
  versionZip:    (pid, vid)    => `/api/projects/${pid}/versions/${vid}/download`,
  exportRawUrl:  (pid, approvedOnly) => `/api/projects/${pid}/export?approved_only=${!!approvedOnly}`,
  async importDataset(pid, file, defaultSplit) {
    const fd = new FormData(); fd.append("file", file);
    const r = await fetch(`/api/projects/${pid}/import?default_split=${defaultSplit || ""}`,
      { method: "POST", body: fd });
    if (!r.ok) throw new Error((await r.json()).detail || "import failed");
    return r.json();
  },
  mergeProject: (pid, b)       => API._j(`/api/projects/${pid}/merge`, { method: "POST", body: JSON.stringify(b) }),
  async augPreview(pid, body) {
    const r = await fetch(`/api/projects/${pid}/augment/preview`,
      { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error((await r.json()).detail || "preview failed");
    return URL.createObjectURL(await r.blob());
  },

  // training
  jobs:     (pid)              => API._j(`/api/projects/${pid}/train`),
  train:    (pid, b)           => API._j(`/api/projects/${pid}/train`, { method: "POST", body: JSON.stringify(b) }),
  jobLog:   (pid, jid, lines)  => API._j(`/api/projects/${pid}/train/${jid}/log${lines ? `?lines=${lines}` : ""}`),
  jobPlotUrl: (pid, jid, name) => `/api/projects/${pid}/train/${jid}/plot/${name}`,
  stopJob:  (pid, jid)         => API._j(`/api/projects/${pid}/train/${jid}/stop`, { method: "POST" }),
  deleteJob: (pid, jid, remote) => API._j(`/api/projects/${pid}/train/${jid}${remote ? "?remote=true" : ""}`, { method: "DELETE" }),
  sshSettings: ()              => API._j(`/api/training/ssh/settings`),
  saveSshSettings: (b)         => API._j(`/api/training/ssh/settings`, { method: "PUT", body: JSON.stringify(b) }),
  sshTest:  (b)                => API._j(`/api/training/ssh/test`, { method: "POST", body: JSON.stringify(b) }),
};
