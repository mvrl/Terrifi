// Layers: how new data joins TerriFi (the paper's Figure 2(c), "New modality", redrawn). A step per
// button: the satellite base, then each layer added on top: its own small code per territory and its
// own decoder, which reads the satellite code too. The step's new parts are orange (fitted now),
// what was there before blue (frozen). Code and decoded bars to one scale; under the diagram, what
// a territory stores so far, one bar.

const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const LAYERS = [
  { name: "Satellite", icon: "satellite_alt", from: "21.6M Sentinel-2 chips", code: 64, out: 768, decoder: "D", what: "satellite embedding",
    text: "Start with the satellite base: one 64-number code per territory and a shared decoder D trained on 21.6M Sentinel-2 chips." },
  { name: "Photos", icon: "photo_camera", from: "2.7M outdoor photos", code: 64, out: 768, decoder: "H", what: "photo embedding",
    text: "Add ground-level photos (MP-16 CLIP embeddings) as a separate layer. Only the new photo codes and decoder H are trained; the satellite layer stays frozen." },
  { name: "Climate", icon: "thermostat", from: "CHELSA, 1981–2010", code: 8, out: 44, decoder: "H", what: "climate statistics",
    text: "Add climate the same way, storing just 8 numbers per territory to decode 44 seasonal statistics, without touching the satellite or photo layers." },
  { name: "Next layer", icon: "add", from: "Any geolocated data", code: null, out: null, decoder: "H", what: "",
    text: "Any new geospatial signal plugs in the same way, extending the model without retraining or disturbing earlier layers." },
];
// the layout: wide, or compact on narrow screens (shorter bars, no sources), so text stays legible
const WIDE = { W: 720, SCALE: 0.3, X: { code: 196, bus: 262, decoder: 300, out: 400 }, sources: true };
const COMPACT = { W: 420, SCALE: 0.12, X: { code: 122, bus: 158, decoder: 180, out: 256 }, sources: false };
const ROW = 86, TOP = 22;
let W, SCALE, X, sources;
const DONE = "var(--frozen)", NOW = "var(--fitting)";
let step = 0;

function el(name, attrs, parent, text) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  parent?.append(node);
  return node;
}
const icon = (parent, x, y, name, fill, size = 20) =>
  el("text", { x, y, fill, "font-size": size, class: "symbol", "text-anchor": "middle", "dominant-baseline": "central" }, parent, name);

/** One layer's row at `y`: its name, its code, its decoder (fed by its code and, for a layer, the
 * satellite code), its decoded values. `now`: the step that adds it. */
function row(svg, layer, k, now) {
  const y = TOP + k * ROW + ROW / 2, colour = now ? NOW : DONE, next = layer.code === null;
  const g = el("g", { class: `row${now ? " now" : ""}${next ? " next" : ""}` }, svg);
  icon(g, 14, sources ? y - 9 : y, layer.icon, "var(--on-surface-variant)", 22);
  el("text", { x: 34, y: sources ? y - 9 : y, class: "name", "dominant-baseline": "central" }, g, layer.name);
  if (sources) el("text", { x: 34, y: y + 12, class: "from", "dominant-baseline": "central" }, g, layer.from);
  const cw = next ? 22 : Math.max(4, layer.code * SCALE);
  el("rect", { x: X.code, y: y - 11, width: cw, height: 22, rx: 4, fill: next ? "none" : colour, class: "code" }, g);
  el("text", { x: X.code + cw / 2, y: y + 24, class: "num", "text-anchor": "middle", "dominant-baseline": "central" }, g,
    next ? "?" : `${k ? "+" : ""}${layer.code}`);
  // the decoder: its code's arrow, and for a layer the satellite code's from the bus
  el("path", { d: `M${X.code + cw + 4} ${y} H${X.decoder - 4}`, class: "arrow" }, g);
  if (k) el("path", { d: `M${X.bus} ${y - 18} V${y - 12} Q${X.bus} ${y - 8} ${X.bus + 4} ${y - 8} H${X.decoder - 4}`, class: "arrow anchor" }, g);
  el("path", { d: `M${X.decoder} ${y - 26} L${X.decoder + 58} ${y - 16} V${y + 16} L${X.decoder} ${y + 26} Z`,
    fill: next ? "none" : colour, class: "decoder" }, g);
  el("text", { x: X.decoder + 26, y, class: "dec", "text-anchor": "middle", "dominant-baseline": "central" }, g,
    k ? "H" : "D");
  icon(g, X.decoder + 29, y - 38, now ? "local_fire_department" : "ac_unit", colour, 18);
  el("path", { d: `M${X.decoder + 62} ${y} H${X.out - 6}`, class: "arrow" }, g);
  const ow = next ? 60 * SCALE / 0.3 : Math.max(4, layer.out * SCALE);
  el("rect", { x: X.out, y: y - 11, width: ow, height: 22, rx: 4, class: next ? "out next" : "out" }, g);
  el("text", { x: X.out + ow + 10, y, class: "what", "dominant-baseline": "central" }, g,
    next ? "" : `${layer.out} values`);
  if (!next && sources) el("text", { x: X.out + ow + 10, y: y + 18, class: "from", "dominant-baseline": "central" }, g, layer.what);
}

function draw() {
  const svg = $("layers-svg");
  ({ W, SCALE, X, sources } = svg.parentElement.clientWidth < 600 ? COMPACT : WIDE);
  svg.classList.toggle("compact", !sources);
  const rows = step + 1;
  svg.setAttribute("viewBox", `0 0 ${W} ${TOP * 2 + rows * ROW}`);
  svg.replaceChildren();
  el("defs", {}, svg).innerHTML = '<marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8z" fill="var(--on-surface-variant)"/></marker>';
  if (rows > 1) {  // the satellite code feeds every layer's decoder: a branch off its arrow to D
    const y0 = TOP + ROW / 2, y1 = TOP + (rows - 1) * ROW + ROW / 2 - 12;
    el("path", { d: `M${X.bus} ${y0} V${y1}`, class: "bus" }, svg);
    el("circle", { cx: X.bus, cy: y0, r: 3.5, fill: "var(--frozen)" }, svg);
  }
  LAYERS.slice(0, rows).forEach((layer, k) => row(svg, layer, k, k === step));
  [...$("layers-steps").children].forEach((b, j) => { b.classList.toggle("on", j === step); b.classList.toggle("done", j < step); });
  $("layers-text").textContent = LAYERS[step].text;
  stored();
}

/** What a territory stores so far: one bar, a part per layer, to scale. */
function stored() {
  const shown = LAYERS.slice(0, step + 1);
  $("layers-bar").replaceChildren(...shown.map((l, k) => {
    const i = document.createElement("i");
    i.className = l.code === null ? "next" : k === step ? "now" : "";
    i.style.flexGrow = l.code ?? 12;
    return i;
  }));
  const known = shown.filter((l) => l.code !== null);
  $("layers-total").innerHTML = known.map((l) => `<span><b>${l.code}</b> ${l.name.toLowerCase()}</span>`).join(" + ")
    + (known.length > 1 ? ` = <b>${known.reduce((a, l) => a + l.code, 0)}</b> numbers` : " numbers")
    + (shown.length > known.length ? " + the next layer's" : "");
}

$("layers-steps").replaceChildren(...LAYERS.map((l, k) => {
  const b = document.createElement("button");
  b.innerHTML = `<span class="n">${k ? "+" : k + 1}</span>${l.name}`;
  b.onclick = () => { step = k; draw(); };
  return b;
}));
draw();
let width = 0;
new ResizeObserver(() => {  // the layout follows the pane's width
  const now = $("layers-svg").parentElement.clientWidth < 600;
  if (now !== width) { width = now; draw(); }
}).observe($("layers-svg").parentElement);
