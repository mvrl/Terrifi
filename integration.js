// Area vs adaptive integration, side by side (build/export.py's denver/): the paper's region around
// Denver over Sentinel-2, its land in three kinds (the mountains', the plains', the city's land
// types). On the left every cell counts the same; on the right each territory counts by the
// weight adaptive integration learned for the chosen question. Under each, how much of the
// region's embedding comes from each kind: the region's cells counted by centre, as TerriFi counts.

const $ = (id) => document.getElementById(id);
const KINDS = [
  { name: "Mountain forest", colour: [62, 122, 78] },
  { name: "Plains", colour: [180, 184, 60] },
  { name: "City", colour: [199, 111, 155] },
];
// the three examples: a question about the city, the cropland, the forest (`data.json`'s weights)
const EXAMPLES = [
  { key: "income", focus: "City", icon: "location_city", question: "Median income" },
  { key: "wheat", focus: "Crops", icon: "agriculture", question: "Wheat yield" },
  { key: "forest_ba", focus: "Forest", icon: "forest", question: "Basal area" },
];
const hex = ([r, g, b]) => `rgb(${r},${g},${b})`;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
let D = null, question = "income", shown = null, frame = 0;

async function image(src) {
  const img = new Image();
  img.src = src;
  await img.decode();
  return img;
}
async function indexOf(src) {
  const img = await image(src);
  const c = Object.assign(document.createElement("canvas"), { width: img.width, height: img.height });
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(img, 0, 0);
  const px = g.getImageData(0, 0, img.width, img.height).data;
  const out = new Int32Array(img.width * img.height);
  for (let i = 0; i < out.length; i++) out[i] = px[4 * i] | (px[4 * i + 1] << 8);
  return out;
}
function inside(pts, x, y) {
  let hit = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if ((yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) hit = !hit;
  }
  return hit;
}

async function load() {
  const data = await (await fetch("data/denver/data.json")).json();
  const [imagery, territory] = await Promise.all([image("data/denver/imagery.jpg"), indexOf("data/denver/territory.png")]);
  const kind = data.territories.kind;
  const cells = data.cells.filter(([x, y]) => inside(data.polygon, x, y));  // the region's, by centre
  const count = new Map();
  for (const [, , t] of cells) count.set(t, (count.get(t) || 0) + 1);
  return { ...data, imagery, territory, kind, count };
}

/** Each kind's share of the region's embedding under per-territory weights (none: by area). */
function shares(weights) {
  const out = [0, 0, 0];
  for (const [t, n] of D.count) out[D.kind[t]] += n * (weights ? weights[t] : 1);
  const total = out.reduce((a, b) => a + b, 0) || 1;
  return out.map((v) => v / total);
}
/** Each territory's opacity in the region: its weight against the region's heaviest (none: 1). */
function opacities(weights) {
  if (!weights) return null;
  const held = [...D.count.keys()].map((t) => weights[t]).sort((a, b) => a - b);
  const top = held[Math.floor(0.98 * (held.length - 1))] || 1;
  return D.kind.map((_, t) => 0.12 + 0.88 * Math.min(1, weights[t] / top));
}

/** The region over the imagery, its land coloured by kind at each territory's opacity. */
function draw(canvas, opacity) {
  const [h, w] = D.size;
  const dpr = Math.min(2, devicePixelRatio || 1), width = canvas.parentElement.clientWidth;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(((width * h) / w) * dpr);
  canvas.style.height = `${(width * h) / w}px`;
  const g = canvas.getContext("2d");
  const s = (width * dpr) / w;
  g.setTransform(s, 0, 0, s, 0, 0);
  g.drawImage(D.imagery, 0, 0);
  const land = new ImageData(w, h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x, t = D.territory[i];
      const border = (x + 1 < w && D.territory[i + 1] !== t) || (y + 1 < h && D.territory[i + w] !== t);
      const a = opacity ? opacity[t] : 1;
      const [r, gg, b] = KINDS[D.kind[t]].colour;
      land.data.set(border ? [255, 255, 255, 140 * a] : [r, gg, b, 215 * a], 4 * i);
    }
  }
  const layer = Object.assign(document.createElement("canvas"), { width: w, height: h });
  layer.getContext("2d").putImageData(land, 0, 0);
  const trace = () => { g.moveTo(...D.polygon[0]); for (const q of D.polygon.slice(1)) g.lineTo(...q); g.closePath(); };
  g.save(); g.beginPath(); trace(); g.clip(); g.imageSmoothingEnabled = false; g.drawImage(layer, 0, 0); g.restore();
  g.beginPath(); g.rect(0, 0, w, h); trace(); g.fillStyle = "rgba(11,15,20,0.55)"; g.fill("evenodd");
  g.beginPath(); trace(); g.lineJoin = "round";
  g.lineWidth = 5 / (s / dpr); g.strokeStyle = "rgba(0,0,0,0.45)"; g.stroke();
  g.lineWidth = 2.5 / (s / dpr); g.strokeStyle = "#fff"; g.stroke();
}

function summary(element, parts, words) {
  const top = parts.indexOf(Math.max(...parts));
  element.innerHTML = `<div class="headline"><b style="color:${hex(KINDS[top].colour)}">${Math.round(100 * parts[top])}%</b>
      <span>${words(KINDS[top].name.toLowerCase())}</span></div>
    <div class="stack tall">${parts.map((p, k) => `<div style="flex-grow:${p.toFixed(4)};background:${hex(KINDS[k].colour)}" title="${KINDS[k].name}"></div>`).join("")}</div>
    <div class="legend">${KINDS.map((k, j) => `<span><i style="background:${hex(k.colour)}"></i>${k.name} ${Math.round(100 * parts[j])}%</span>`).join("")}</div>`;
}

function chips() {
  $("questions").replaceChildren(...EXAMPLES.filter((e) => D.weights[e.key]).map(({ key, focus, icon, question: words }) => {
    const b = document.createElement("button");
    b.className = key === question ? "on" : "";
    b.innerHTML = `<span class="ms">${icon}</span><b>${focus}</b><span class="muted">${words.toLowerCase()}</span>`;
    b.onclick = () => { question = key; chips(); render(true); };
    return b;
  }));
}

/** Both panes and summaries; the weighted pane eased from the last question's opacities. */
function render(animate = false) {
  const weights = D.weights[question], target = opacities(weights);
  const name = D.questions[question];
  $("weighted-label").textContent = `Adaptive integration · ${name}`;
  draw($("by-area"), null);
  summary($("area-summary"), shares(null), (k) => `of the embedding comes from the ${k} (plain area share)`);
  summary($("weight-summary"), shares(weights), (k) => `comes from the ${k} when predicting ${name.toLowerCase()}`);
  cancelAnimationFrame(frame);
  const from = shown ?? target, start = performance.now();
  const tick = (now) => {
    const p = !animate || reduced ? 1 : Math.min(1, (now - start) / 600);
    shown = target.map((v, t) => from[t] + (v - from[t]) * p);
    draw($("by-weight"), shown);
    if (p < 1) frame = requestAnimationFrame(tick);
  };
  frame = requestAnimationFrame(tick);
}

async function start() {
  D = await load();
  chips();
  render();
  new ResizeObserver(() => render()).observe($("by-area").parentElement);
}

new IntersectionObserver((entries, watcher) => {
  if (entries.some((e) => e.isIntersecting)) { watcher.disconnect(); start(); }
}, { rootMargin: "300px" }).observe($("integration"));
