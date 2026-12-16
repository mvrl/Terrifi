// Scales, over Sentinel-2 imagery with TerriFi's colours on the summed cells only: a point read as its territory, then as the 20, 80 and 320 km disks around it, each the
// territories inside summed by their share of the disk's cells (lib/healpix.js's diskRanges and
// Runs.cellsByTerritory, as territory.cells.disk_means does). One step per scale, played in a loop
// while in view (a step button or the map stops it; the replay button restarts it); a click on the
// map moves the point. Under the map, the questions and the scale TerriFi's probe chose for them
// (results v15's point runs: the most frequent `scale_km` of 125 evaluations).

import { diskRanges, Runs } from "./lib/healpix.js";
import { fieldLayer } from "./lib/layer.js";
import { lightField } from "./light.js";

const IMAGERY = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg";
const HOME = { lat: 39.7392, lng: -104.9903, name: "Denver" };
const D2R = Math.PI / 180;
const STEPS = [
  { name: "Point", km: 0, text: "At a single point, TerriFi reads the code of the territory it falls in, capturing crisp local detail." },
  { name: "20 km", km: 20, text: "Zoom out to a 20 km disk for the exact area-weighted average of the territories inside." },
  { name: "80 km", km: 80, text: "At 80 km, the same exact weighted sum spans more territories, with nothing extra trained or stored per scale." },
  { name: "320 km", km: 320, text: "At 320 km, TerriFi summarizes the broad region in one fast sum over territories, decoding each only once." },
];
const PICKS = [  // question, the step it picks, evaluations of 125
  { q: "Land cover", src: "GLANCE", step: 0, n: 125 },
  { q: "Home value", src: "US, PDFM", step: 1, n: 80 },
  { q: "Annual rainfall", src: "WorldClim", step: 2, n: 111 },
  { q: "Country", src: "SatCLIP", step: 3, n: 125 },
];
const $ = (id) => document.getElementById(id);
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const EMPTY = { type: "FeatureCollection", features: [] };

let map, field, shown, cellsOf, point = { ...HOME }, step = 0, auto = true, timer = 0, visible = false, waiting = null;

/** A geodesic circle of `km` around a point, as a closed ring of [lng, lat]. */
function circle({ lat, lng }, km, count = 160) {
  const d = km / 6371.0088, p = lat * D2R, l = lng * D2R, ring = [];
  for (let k = 0; k <= count; k++) {
    const b = (2 * Math.PI * k) / count;
    const q = Math.asin(Math.sin(p) * Math.cos(d) + Math.cos(p) * Math.sin(d) * Math.cos(b));
    const m = l + Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(p), Math.cos(d) - Math.sin(p) * Math.sin(q));
    ring.push([m / D2R, q / D2R]);
  }
  return ring;
}

/** Map territory -> cells within `km` of the point (the point's own territory for 0). */
function shares(km) {
  if (km === 0) {
    const t = field.runs.territoryAt(point.lat, point.lng);
    cellsOf ??= field.runs.territoryCells(field.count);
    return t === field.meta.none ? new Map() : new Map([[t, cellsOf[t]]]);
  }
  return field.runs.cellsByTerritory(diskRanges(field.runs.t, point.lat * D2R, point.lng * D2R, km));
}

function makeMap() {
  map = new maplibregl.Map({
    container: "scale-map",
    style: { version: 8,
      sources: {
        imagery: { type: "raster", tiles: [IMAGERY], tileSize: 256, maxzoom: 14,
          attribution: '<a href="https://s2maps.eu" target="_blank">Sentinel-2 cloudless 2023</a> by EOX' },
        mask: { type: "geojson", data: EMPTY }, ring: { type: "geojson", data: EMPTY },
        point: { type: "geojson", data: EMPTY } },
      layers: [{ id: "imagery", type: "raster", source: "imagery" }] },
    center: [point.lng, point.lat], zoom: 9, maxZoom: 13, maxPitch: 0, dragRotate: false,
    pitchWithRotate: false, touchPitch: false, cooperativeGestures: true,
    attributionControl: { compact: true },
  });
  map.touchZoomRotate.disableRotation();
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
  return new Promise((resolve) => map.once("load", resolve));
}

function overlays() {
  map.addLayer({ id: "mask", type: "fill", source: "mask", paint: { "fill-color": "#0b0f14", "fill-opacity": 0.3 } });
  map.addLayer({ id: "ring", type: "line", source: "ring", paint: { "line-color": "#ffffff", "line-width": 2 } });
  map.addLayer({ id: "point", type: "circle", source: "point", paint: {
    "circle-radius": 5, "circle-color": "#ffffff", "circle-stroke-color": "#0b0f14", "circle-stroke-width": 2 } });
}

/** The pieces [ring, low, high, territory] of the cells summed at this scale: the point's
 * territory (km 0) or the cells within the disk. */
function pieces(km) {
  const runs = field.runs, out = [];
  if (km === 0) {
    const t = runs.territoryAt(point.lat, point.lng);
    for (let ring = 1; ring < 4 * runs.t.n; ring++) {
      for (let run = runs.rings[ring]; run < runs.rings[ring + 1]; run++) {
        if (runs.label(run) === t) out.push([ring, runs.start(run), runs.stop(run, ring), t]);
      }
    }
    return out;
  }
  for (const [ring, low, high] of diskRanges(runs.t, point.lat * D2R, point.lng * D2R, km)) {
    for (let run = runs.find(ring, low); run < runs.rings[ring + 1]; run++) {
      const start = runs.start(run);
      if (start >= high) break;
      const a = Math.max(low, start), b = Math.min(high, runs.stop(run, ring));
      if (b > a) out.push([ring, a, b, runs.label(run)]);
    }
  }
  return out;
}

/** A field holding only `parts` (every other cell without data), for the library's layer. */
function subset(parts) {
  const { t, none } = field.runs, rings = new Uint32Array(field.runs.rings.length);
  const byRing = new Map();
  for (const p of parts) (byRing.get(p[0]) ?? byRing.set(p[0], []).get(p[0])).push(p);
  const starts = [], labels = [];
  for (let ring = 0; ring + 1 < rings.length; ring++) {
    rings[ring] = starts.length;
    if (ring === 0) continue;
    let cursor = 0;
    for (const [, low, high, label] of (byRing.get(ring) ?? []).sort((x, y) => x[1] - y[1])) {
      if (low > cursor) { starts.push(cursor); labels.push(none); }
      starts.push(low); labels.push(label);
      cursor = high;
    }
    if (cursor < t.count[ring] || cursor === 0) { starts.push(cursor); labels.push(none); }
  }
  rings[rings.length - 1] = starts.length;
  const runs = new Runs(t, Uint16Array.from(starts), Uint32Array.from(labels), rings, none);
  return { meta: field.meta, count: field.count, colours: field.colours, runs };
}

/** Draw TerriFi's colours on the summed cells only, the imagery everywhere else. */
function paint(km) {
  if (shown) map.removeLayer(shown.id);
  shown = fieldLayer(subset(pieces(km)));
  shown.id = `scale-field-${km}-${performance.now() | 0}`;
  shown.settings.opacity = 0.85;  // the imagery faintly under it
  map.addLayer(shown, "mask");
}

function frame(km, animate) {
  const pad = Math.min(60, map.getContainer().clientHeight / 8);
  if (km === 0) {
    map.flyTo({ center: [point.lng, point.lat], zoom: 9, duration: animate ? 1400 : 0 });
    return;
  }
  const ring = circle(point, km, 64);
  const lngs = ring.map((c) => c[0]), lats = ring.map((c) => c[1]);
  map.fitBounds([[Math.min(...lngs), Math.min(...lats)], [Math.max(...lngs), Math.max(...lats)]],
    { padding: pad, duration: animate ? 1600 : 0 });
}

function draw() {
  const { km } = STEPS[step];
  const ring = km ? circle(point, km) : null;
  map.getSource("point").setData({ type: "Point", coordinates: [point.lng, point.lat] });
  map.getSource("ring").setData(ring ? { type: "LineString", coordinates: ring } : EMPTY);
  map.getSource("mask").setData(ring ? { type: "Polygon",
    coordinates: [[[-180, -85], [180, -85], [180, 85], [-180, 85], [-180, -85]], [...ring].reverse()] } : EMPTY);
  paint(km);
  summary(km);
}

const APART = 12;  // up to this many territories drawn as separate segments, largest first

/** Mix of `items` ([territory, cells]) by their cells, as [r, g, b]. */
function mixOf(items) {
  const total = items.reduce((s, [, c]) => s + c, 0), mix = [0, 0, 0];
  for (const [t, c] of items) field.rgb.subarray(3 * t, 3 * t + 3).forEach((v, i) => { mix[i] += (v * c) / total; });
  return mix.map(Math.round);
}

/** A colour's hue (0-1) and lightness, for ordering a band of colours. */
function hueOf([r, g, b]) {
  const max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min;
  let h = 0;
  if (d > 0) h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return [(h / 6 + 1) % 1, (max + min) / 510];
}

/** The disk's territories as one bar, each by its share of the cells: a few as separate segments
 * (largest first), many as one band ordered by colour; then the mix of all. */
function summary(km) {
  const counts = [...shares(km)].sort((a, b) => b[1] - a[1]);
  const total = counts.reduce((s, [, c]) => s + c, 0);
  const parts = counts.map(([t, c]) => ({ rgb: [...field.rgb.subarray(3 * t, 3 * t + 3)], cells: c }));
  const apart = parts.length <= APART;
  if (!apart) {
    for (const p of parts) p.key = hueOf(p.rgb);
    parts.sort((a, b) => a.key[0] - b.key[0] || a.key[1] - b.key[1]);
  }
  const canvas = $("scale-shares");
  const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
  canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const gap = apart && parts.length > 1 ? 2 : 0, room = w - gap * (parts.length - 1);
  g.save();
  g.beginPath(); g.roundRect(0, 0, w, h, 4); g.clip();
  let x = 0;
  for (const part of parts) {
    const width = (room * part.cells) / total;
    g.fillStyle = `rgb(${part.rgb.join(",")})`;
    if (apart) { g.beginPath(); g.roundRect(x, 0, width, h, 3); g.fill(); } else g.fillRect(x, 0, width + 0.6, h);
    x += width + gap;
  }
  g.restore();
  $("scale-mix").style.background = `rgb(${mixOf(counts).join(",")})`;
  const km2 = total * field.meta.cell_km2;
  const area = km2 >= 100 ? Math.round(km2).toLocaleString() : km2.toFixed(1);
  $("scale-sum-head").innerHTML = km === 0
    ? `<b>The point</b> · its territory: ${area} km² as one code`
    : `<b>${km} km around the point</b> · ${total.toLocaleString()} cells in <b>${counts.length.toLocaleString()} territories</b>`;
  $("scale-sum-foot-left").textContent = apart
    ? "each territory, by its share of the area"
    : `all ${counts.length.toLocaleString()} territories, by their share of the area, ordered by color`;
}

function show(k, playing, animate = true) {
  step = k; auto = playing;
  clearTimeout(timer); waiting = null;
  [...$("scale-stages").children].forEach((b, j) => { b.classList.toggle("on", j === k); b.classList.toggle("done", j < k); });
  [...$("scale-picks").children].forEach((c) => c.classList.toggle("on", Number(c.dataset.step) === k));
  $("scale-text").textContent = STEPS[k].text;
  draw();
  frame(STEPS[k].km, animate && !reduced);
  if (!auto) return;
  const next = (k + 1) % STEPS.length;
  timer = setTimeout(() => { if (visible) show(next, true); else waiting = next; }, next ? 3400 : 4400);
}

/** A small icon: the point and three rings, the chosen ones filled. */
function icon(chosen) {
  const radii = [3, 8, 13, 18];
  const on = (k) => chosen === k;
  const rings = radii.slice(1).map((r, j) =>
    `<circle cx="20" cy="20" r="${r}" fill="none" stroke-width="${on(j + 1) ? 2.2 : 1}" class="${on(j + 1) ? "on" : "off"}"/>`).join("");
  return `<svg viewBox="0 0 40 40" width="40" height="40" aria-hidden="true">${rings}<circle cx="20" cy="20" r="${radii[0]}" class="${on(0) ? "dot on" : "dot off"}"/></svg>`;
}

function picks() {
  $("scale-picks").replaceChildren(...PICKS.map((p) => {
    const b = document.createElement("button");
    b.className = "scale-pick";
    b.dataset.step = p.step;
    const scale = p.step === 0 ? "the point" : STEPS[p.step].name;
    b.innerHTML = `${icon(p.step)}<span><b>${p.q}</b><span class="src">${p.src}</span>`
      + `<span class="pick">${scale}</span><span class="src">${p.n} of 125</span></span>`;
    b.onclick = () => show(p.step, false);
    return b;
  }));
}

async function begin() {
  $("scale-stages").replaceChildren(...STEPS.map((s, k) => {
    const b = document.createElement("button");
    b.innerHTML = `<span class="n">${k + 1}</span>${s.name}`;
    b.onclick = () => show(k, false);
    return b;
  }));
  picks();
  const ready = makeMap();
  try {
    field = await lightField();
  } catch (error) {
    $("scale-loading-text").textContent = `The field could not load (${error.message}).`;
    return;
  }
  await ready;
  overlays();
  $("scale-loading").classList.add("done");
  map.on("click", ({ lngLat }) => {
    if (field.runs.territoryAt(lngLat.lat, lngLat.lng) === field.meta.none) return;
    point = { lat: lngLat.lat, lng: lngLat.lng };
    show(step, false, false);
  });
  map.on("dragstart", () => { if (auto) { auto = false; clearTimeout(timer); } });
  $("scale-replay").onclick = () => { point = { ...HOME }; show(0, true); };
  new ResizeObserver(() => summary(STEPS[step].km)).observe($("scale-shares"));
  show(0, !reduced, false);
  new IntersectionObserver((entries) => {  // the loop waits while the section is off screen
    visible = entries.some((e) => e.intersectionRatio >= 0.45);  // half the map in view
    if (visible && auto && waiting !== null) show(waiting, true);
  }, { threshold: [0, 0.5] }).observe($("scale-map"));
}

new IntersectionObserver((entries, watcher) => {
  if (entries.some((e) => e.isIntersecting)) { watcher.disconnect(); begin(); }
}, { rootMargin: "300px" }).observe($("scales"));
