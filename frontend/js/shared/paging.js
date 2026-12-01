/* ── paging: every long list of images is shown 50 at a time ──────── */
const PAGE_SIZE = 50;
const pageCount = total => Math.max(1, Math.ceil(total / PAGE_SIZE));
const pageSlice = (list, page) => list.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
function pagerHtml(total, page) {
  if (!total) return "";
  const pages = pageCount(total), from = page * PAGE_SIZE + 1, to = Math.min(total, (page + 1) * PAGE_SIZE);
  if (pages === 1) return `<div class="pager"><span class="faint">${total} image${total === 1 ? "" : "s"}</span></div>`;
  const b = (go, label, off, title) => `<button class="btn small" data-pg="${go}" ${off ? "disabled" : ""} title="${title}">${label}</button>`;
  return `<div class="pager">
    ${b("first", "«", page === 0, "First page")}${b("prev", "‹ Previous", page === 0, "Previous 50")}
    <span class="pager-pos">${from}–${to} of ${total} · page
      <input class="input" type="number" min="1" max="${pages}" value="${page + 1}" data-pgjump title="Go to page"> of ${pages}</span>
    ${b("next", "Next ›", page >= pages - 1, "Next 50")}${b("last", "»", page >= pages - 1, "Last page")}
  </div>`;
}
// Fills `host` with the pager and wires it: setPage(n) is called with the new 0-based page.
function mountPager(host, total, page, setPage) {
  if (!host) return;
  host.innerHTML = pagerHtml(total, page);
  const last = pageCount(total) - 1;
  $$("[data-pg]", host).forEach(btn => btn.onclick = () =>
    setPage({ first: 0, prev: page - 1, next: page + 1, last }[btn.dataset.pg]));
  const jump = $("[data-pgjump]", host);
  if (jump) jump.onchange = () => setPage(Math.min(last, Math.max(0, (parseInt(jump.value, 10) || 1) - 1)));
}
