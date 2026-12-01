/* ── annotation geometry and drawing, shared by Review, Annotate, Auto-label and Test model ─── */
// The pixel box an annotation covers (polygons by their bounding box), and box overlap.
function annBox(a) {
  if (a.kind === "bbox") return a.data;
  if (a.kind !== "polygon" || !a.data.points?.length) return null;
  const xs = a.data.points.map(q => q[0]), ys = a.data.points.map(q => q[1]);
  const x = Math.min(...xs), y = Math.min(...ys);
  return { x, y, w: Math.max(...xs) - x, h: Math.max(...ys) - y };
}
// Overlap of two outlines by area (rasterized) — two triangles splitting one square share a box,
// not an object.
function polyIou(p, q) {
  const all = p.concat(q), xs = all.map(v => v[0]), ys = all.map(v => v[1]);
  const x0 = Math.min(...xs), y0 = Math.min(...ys);
  const s = 128 / Math.max(Math.max(...xs) - x0, Math.max(...ys) - y0, 1);
  const W = Math.ceil((Math.max(...xs) - x0) * s) + 2, H = Math.ceil((Math.max(...ys) - y0) * s) + 2;
  const fill = poly => {
    const c = document.createElement("canvas"); c.width = W; c.height = H;
    const g = c.getContext("2d");
    g.beginPath();
    poly.forEach(([x, y], i) => i ? g.lineTo((x - x0) * s, (y - y0) * s) : g.moveTo((x - x0) * s, (y - y0) * s));
    g.closePath(); g.fill();
    return g.getImageData(0, 0, W, H).data;
  };
  const A = fill(p), B = fill(q);
  let inter = 0, union = 0;
  for (let i = 3; i < A.length; i += 4) {
    const a = A[i] > 127, b = B[i] > 127;
    if (a && b) inter++;
    if (a || b) union++;
  }
  return union ? inter / union : 0;
}
// True when two edges that are not neighbours cross (touching at a vertex does not count) — the server refuses such outlines.
function polyCrosses(pts) {
  const n = pts.length;
  if (n < 4 || n > 20000) return false;
  const o = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
  for (let i = 0; i < n - 2; i++) {
    const a = pts[i], b = pts[i + 1];
    for (let j = i + 2; j < (i === 0 ? n - 1 : n); j++) {
      const c = pts[j], d = pts[(j + 1) % n];
      if (o(a, b, c) * o(a, b, d) < 0 && o(c, d, a) * o(c, d, b) < 0) return true;
    }
  }
  return false;
}
// What a shape is called in this project: a box in a detect project, an outline in a segment one.
function shapeWord(task) { return task === "segment" ? "outline" : "box"; }
function boxIou(a, b) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const u = a.w * a.h + b.w * b.h - ix * iy;
  return u > 0 ? ix * iy / u : 0;
}

// Shared by Quick Review, the auto-label preview grid and Test model: annotations -> SVG shapes + labels.
// o.fontSize   label size in image pixels (default: from the image width)
// o.strokePx   outline width in SCREEN pixels, constant at any zoom (default: scales with the image)
// o.hidden     Set of class ids not to draw · o.selected  id of the annotation to highlight
// o.conf       false = no confidence in the label · o.smallOnTop  small shapes drawn last (clickable)
function annotationShapesSvg(anns, classes, imgWidth, o = {}) {
  const strokeW = o.strokePx || Math.max(2, Math.round(imgWidth / 350));
  const fixed = o.strokePx ? ` vector-effect="non-scaling-stroke"` : "";
  const fontSize = o.fontSize || Math.min(42, Math.max(14, Math.round(imgWidth / 40)));
  const pad = fontSize * 0.28;
  let list = anns.filter(a => !(o.hidden && o.hidden.has(a.class_id)));
  if (o.smallOnTop) {
    const area = a => { const b = annBox(a); return b ? b.w * b.h : Infinity; };
    list = list.slice().sort((a, b) => area(b) - area(a));
  }
  return list.map(a => {
    const c = classes.find(x => x.id === a.class_id);
    const color = c ? c.color : (a.color || "#999");
    const name = (c ? c.name : (a.class_name || "?")) +
      (a.source === "model" && o.conf !== false ? ` ·${Math.round(a.confidence * 100)}%` : "");
    const sel = o.selected != null && a.id === o.selected;
    const paint = `fill="${color}" style="fill-opacity:var(--ann-fill,.2)" stroke="${sel ? "#fff" : color}"
      stroke-width="${sel ? strokeW * 1.5 : strokeW}"${fixed}`;
    let shape, lx, ly;
    if (a.kind === "bbox") {
      const d = a.data;
      shape = `<rect x="${d.x}" y="${d.y}" width="${d.w}" height="${d.h}" ${paint}/>`;
      lx = d.x; ly = d.y;
    } else if (a.kind === "polygon") {
      const pts = a.data.points.map(pt => pt.join(",")).join(" ");
      shape = `<polygon points="${pts}" ${paint}/>`;
      [lx, ly] = a.data.points[0];
    } else if (a.kind === "classification") {
      shape = ""; lx = 0; ly = 0;                   // whole-image class: just the tag, top-left
    } else return "";
    // label tag above the shape's corner — clamped so it never sits above the image's own top edge
    const labelY = Math.max(fontSize + pad, ly);
    const labelW = name.length * fontSize * 0.62 + pad * 2;
    const label = `<rect x="${lx}" y="${labelY - fontSize - pad}" width="${labelW}" height="${fontSize + pad * 1.4}" fill="${color}"/>
      <text x="${lx + pad}" y="${labelY - pad * 0.9}" font-size="${fontSize}" font-family="monospace"
        font-weight="600" fill="#0a0a0a">${esc(name)}</text>`;
    return `<g class="ann${sel ? " sel" : ""}" data-ann="${a.id ?? ""}"><g class="ann-box">${shape}</g><g class="ann-label">${label}</g></g>`;
  }).join("");
}

