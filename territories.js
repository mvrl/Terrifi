// Territories, in four stages over Denver (build/export.py's denver/): the Sentinel-2 imagery; the
// HEALPix cells over it; the cells merged into territories (the edges inside each territory fading,
// one territory after another, leaving its border); the territories in their embeddings' colours
// (field.png). A button per stage shows it (and stops the loop); the four play in a loop while the
// section is in view, again from the replay button.

const $ = (id) => document.getElementById(id);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const ease = (p) => { p = Math.min(1, Math.max(0, p)); return p < 0.5 ? 4 * p * p * p : 1 - (-2 * p + 2) ** 3 / 2; };
const STAGES = [
  { name: "Satellite", ms: 720, label: "Sentinel-2, summer 2024",
    text: "Start with satellite imagery. TerriFi learns from embeddings of 21.6 million Sentinel-2 chips worldwide." },
  { name: "Cells", ms: 1200, label: "3 km global grid",
    text: "Tile the Earth with equal-area HEALPix cells (~3 km across): CELLS cells here, and about 50 million worldwide." },
  { name: "Merge", ms: 2100, label: "Coherent territories",
    text: "Merge neighboring cells that look alike into territories. They stay small where the terrain varies and grow wide over uniform plains (TERRITORIES here, 336,742 worldwide)." },
  { name: "Embeddings", ms: 1100, label: "TerriFi embeddings",
    text: "Store one compact code per territory and decode it with a small shared network. Similar colors indicate similar landscapes." },
];

const canvas = $("territory-canvas");
const g = canvas.getContext("2d");
let D = null, stage = 0, start = 0, auto = true, frame = 0, timer = 0, visible = true, waiting = null;

async function image(src) {
  const img = new Image();
  img.src = src;
  await img.decode();
  return img;
}
async function indexOf(src) {
  const img = await image(src);
  const c = Object.assign(document.createElement("canvas"), { width: img.width, height: img.height });
  const cg = c.getContext("2d", { willReadFrequently: true });
  cg.drawImage(img, 0, 0);
  const px = cg.getImageData(0, 0, img.width, img.height).data;
  const out = new Int32Array(img.width * img.height);
  for (let i = 0; i < out.length; i++) out[i] = px[4 * i] | (px[4 * i + 1] << 8);
  return out;
}

async function load() {
  const data = await (await fetch("data/denver/data.json")).json();
  const [imagery, field, territory, cells] = await Promise.all([image("data/denver/imagery.jpg"),
    image("data/denver/field.png"), indexOf("data/denver/territory.png"), indexOf("data/denver/cells.png")]);
  const [h, w] = data.size;
  // every cell-edge pixel: on a territory's border, or inside one (with that territory's turn to merge)
  const count = data.territories.id.length;
  const turn = Array.from({ length: count }, (_, t) => t);
  for (let k = count - 1; k > 0; k--) { const j = Math.floor(((k * 7919) % 104729) / 104729 * (k + 1)); [turn[k], turn[j]] = [turn[j], turn[k]]; }
  const rank = new Float32Array(count);
  turn.forEach((t, k) => { rank[t] = k / count; });
  const edge = new Int8Array(w * h);  // 0 none, 1 inside a territory, 2 on a border
  const owner = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      for (const j of [x + 1 < w ? i + 1 : -1, y + 1 < h ? i + w : -1]) {
        if (j < 0 || cells[i] === cells[j]) continue;
        if (territory[i] !== territory[j]) { edge[i] = 2; if (j === i + 1) edge[j] = 2; else edge[j] = Math.max(edge[j], 2); }
        else if (!edge[i]) { edge[i] = 1; owner[i] = rank[territory[i]]; }
      }
    }
  }
  const overlay = Object.assign(document.createElement("canvas"), { width: w, height: h });
  return { ...data, w, h, imagery, field, edge, owner, overlay, pixels: new ImageData(w, h), cells: new Set(cells).size, count };
}

/** The cell lines: `shown` of them drawn (0-1, top to bottom), the inner ones of territories
 * merged up to `merged` (0-1) gone, the borders `border` strong (0-1). */
function lines(shown, merged, border) {
  const { w, h, edge, owner, pixels } = D;
  const data = pixels.data;
  data.fill(0);
  for (let i = 0; i < w * h; i++) {
    const e = edge[i];
    if (!e) continue;
    const row = Math.floor(i / w) / h;
    const reveal = Math.min(1, Math.max(0, (shown * 1.25 - row) * 6));
    let a = 0.5 * reveal;
    if (e === 1) a *= 1 - Math.min(1, Math.max(0, (merged * 1.15 - owner[i]) * 8));
    else a = Math.max(a, (0.5 + 0.45 * border) * Math.min(reveal, 1));
    if (a > 0) data.set([255, 255, 255, 255 * a], 4 * i);
  }
  D.overlay.getContext("2d").putImageData(pixels, 0, 0);
  return D.overlay;
}

function size() {
  const width = canvas.parentElement.clientWidth, dpr = Math.min(2, devicePixelRatio || 1);
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(((width * D.h) / D.w) * dpr);
  canvas.style.height = `${(width * D.h) / D.w}px`;
  g.setTransform((width * dpr) / D.w, 0, 0, (width * dpr) / D.w, 0, 0);
}

function render(p) {
  const q = ease(p);
  g.imageSmoothingEnabled = true;
  g.drawImage(D.imagery, 0, 0);
  g.imageSmoothingEnabled = false;
  if (stage === 1) g.drawImage(lines(q, 0, 0), 0, 0);
  if (stage === 2) g.drawImage(lines(1, q, q), 0, 0);
  if (stage === 3) {
    g.globalAlpha = q;  // opaque at the end: the imagery does not show through
    g.drawImage(D.field, 0, 0);
    g.globalAlpha = 1;
    g.drawImage(lines(1, 1, 1 - q), 0, 0);
  }
}

function show(k, playing) {
  stage = k; auto = playing; start = performance.now();
  [...$("stages").children].forEach((b, j) => { b.classList.toggle("on", j === k); b.classList.toggle("done", j < k); });
  $("stage-label").textContent = STAGES[k].label;
  $("stage-text").textContent = STAGES[k].text.replace("CELLS", D.cells.toLocaleString()).replace("TERRITORIES", D.count);
  cancelAnimationFrame(frame);
  clearTimeout(timer);
  waiting = null;
  const tick = (now) => {
    const p = reduced ? 1 : Math.min(1, Math.max(0, (now - start) / STAGES[k].ms));
    render(p);
    if (p < 1) { frame = requestAnimationFrame(tick); return; }
    if (!auto) return;
    // playing: the next stage, and after the last the first again (a pause on the finished field)
    const next = (stage + 1) % STAGES.length;
    timer = setTimeout(() => { if (visible) show(next, true); else waiting = next; }, next ? 550 : 2400);
  };
  frame = requestAnimationFrame(tick);
}

let loading = null;
const prepare = () => (loading ??= load());  // once: the data is read ahead of the section

async function begin() {
  D = await prepare();
  $("stages").replaceChildren(...STAGES.map((s, k) => {
    const b = document.createElement("button");
    b.innerHTML = `<span class="n">${k + 1}</span>${s.name}`;
    b.onclick = () => show(k, false);
    return b;
  }));
  $("territory-replay").onclick = () => show(0, true);
  size();
  new ResizeObserver(() => { size(); render(1); }).observe(canvas.parentElement);
  show(0, !reduced);
  new IntersectionObserver((entries) => {  // the loop waits while the section is off screen
    visible = entries.some((e) => e.intersectionRatio >= 0.45);
    if (visible && auto && waiting !== null) show(waiting, true);
  }, { threshold: [0, 0.5] }).observe(canvas);
}

// load about a screen ahead, so the loop starts as soon as half the map is in view
new IntersectionObserver((entries, watcher) => {
  if (entries.some((e) => e.isIntersecting)) { watcher.disconnect(); prepare(); }
}, { rootMargin: "1000px 0px" }).observe(canvas);
new IntersectionObserver((entries, watcher) => {
  if (entries.some((e) => e.intersectionRatio >= 0.45)) { watcher.disconnect(); begin(); }
}, { threshold: 0.5 }).observe(canvas);
