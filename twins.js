// Twins: a place's lookalikes around the world, as Earth Twins finds them (the territory-fields
// library's `Field.twins`: the drawing snaps to the natural place it outlines, then every natural
// place on Earth is compared with it). The section opens on an example found ahead of time
// (build/twins_example.mjs: data/twins/example.json), drawn with the light field (light.js); the
// codes and places that a search needs (about 33 MB more) are fetched once someone draws or
// changes what is compared.

import { Field } from "./lib/field.js";
import { fieldLayer } from "./lib/layer.js";
import { lightField } from "./light.js";
import { candidateCount } from "./candidates.js";

const IMAGERY = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg";
const EMPTY = { type: "FeatureCollection", features: [] };
const TWINS = 20;  // the twins shown: the nearest, so all of them hold up
const DEFAULT_LAYERS = ["space", "ground"];  // compared on a drawing unless the visitor picks others
const OWN = 65535;  // the drawn place's index in the layer's state (twins are 1, 2, ...)
const LAYERS = [["space", "Satellite", "satellite_alt"], ["ground", "Photos", "photo_camera"], ["climate", "Climate", "thermostat"]];
const $ = (id) => document.getElementById(id);
const km2 = (a) => (a >= 1e6 ? `${(a / 1e6).toFixed(2)}M km²` : a >= 1e4 ? `${Math.round(a / 1e3)}k km²` : `${Math.round(a).toLocaleString()} km²`);
const where = ([lat, lon]) => `${Math.abs(lat).toFixed(1)}°${lat >= 0 ? "N" : "S"} ${Math.abs(lon).toFixed(1)}°${lon >= 0 ? "E" : "W"}`;
const point = ([lat, lon], properties) => ({ type: "Feature", properties, geometry: { type: "Point", coordinates: [lon, lat] } });

const ui = { on: new Set(DEFAULT_LAYERS), demoLayers: false, drawing: false, sketch: null, rings: null, r: null, name: "", searches: 0, demo: 0 };
let map, light, layer, full = null;

/** The whole world across the map: where twins anywhere can be seen. */
function world() {
  return { center: [20, 8], zoom: Math.max(0, Math.log2($("twins-map").clientWidth / 512)) };
}

function makeMap() {  // the whole world in view: the twins are anywhere
  map = new maplibregl.Map({
    container: "twins-map",
    style: { version: 8,
      sources: {
        imagery: { type: "raster", tiles: [IMAGERY], tileSize: 256, maxzoom: 14,
          attribution: '<a href="https://s2maps.eu" target="_blank">Sentinel-2 cloudless 2023</a> by EOX' },
        sketch: { type: "geojson", data: EMPTY }, places: { type: "geojson", data: EMPTY } },
      layers: [
        { id: "imagery", type: "raster", source: "imagery" },
        { id: "places-glow", type: "circle", source: "places", paint: {
          "circle-color": ["case", ["get", "own"], "#4dd9ff", "#ffd34d"],
          "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, ["+", 6, ["*", 0.025, ["sqrt", ["get", "area"]]]],
            6, ["+", 10, ["*", 0.05, ["sqrt", ["get", "area"]]]]],
          "circle-blur": 0.9, "circle-opacity": ["interpolate", ["linear"], ["zoom"], 4, 0.8, 7, 0] } },
        { id: "places-dot", type: "circle", source: "places", paint: {
          "circle-color": ["case", ["get", "own"], "#4dd9ff", "#ffd34d"],
          "circle-radius": ["interpolate", ["linear"], ["zoom"], 1, 2.5, 6, 3.5],
          "circle-stroke-color": "#1a1405", "circle-stroke-width": 0.6,
          "circle-opacity": ["interpolate", ["linear"], ["zoom"], 4, 1, 7, 0],
          "circle-stroke-opacity": ["interpolate", ["linear"], ["zoom"], 4, 1, 7, 0] } },
        { id: "sketch-line", type: "line", source: "sketch",
          paint: { "line-color": "#ffffff", "line-width": 1.6, "line-opacity": 0.8, "line-dasharray": [2, 1.6] } },
      ] },
    ...world(), maxZoom: 12.5, maxPitch: 0, dragRotate: false,
    pitchWithRotate: false, touchPitch: false, cooperativeGestures: true, attributionControl: { compact: true },
  });
  map.touchZoomRotate.disableRotation();
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
  map.scrollZoom.setWheelZoomRate(1 / 300);
  return new Promise((resolve) => map.once("load", resolve));
}

// --- The search's data, fetched on first use ----------------------------------------------------

function fullField() {
  if (!full) {
    $("twins-fetch").hidden = false;
    full = Field.load("data", { onProgress: (received, total) => {
      $("twins-fetch-bar").style.width = `${(100 * received) / total}%`;
      $("twins-fetch-text").textContent = `Fetching the codes: ${(received / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB`;
    } }).then((f) => { $("twins-fetch").hidden = true; return f; },
      (error) => { $("twins-fetch-text").textContent = `Could not load the codes (${error.message}).`; throw error; });
  }
  return full;
}

// --- Showing an answer --------------------------------------------------------------------------

const areaOf = (cells) => cells * light.meta.cell_km2;

/** An answer `{ own, centre, cells, candidates, twins: [{ centre, cells, match, territories }] }` on the map
 * (its first `shown` twins) and in the list. */
function show(r, name, shown = r.twins.length) {
  Object.assign(ui, { r, name, twinOf: new Map() });
  const bytes = new Uint8Array(4 * light.count);
  for (const t of r.own) bytes.set([3, OWN >> 8, OWN & 255, 255], 4 * t);
  r.twins.slice(0, shown).forEach((twin, rank) => {
    const shade = Math.round(255 * twin.match);
    for (const t of twin.territories) { bytes.set([2, (rank + 1) >> 8, (rank + 1) & 255, shade], 4 * t); ui.twinOf.set(t, rank); }
  });
  layer.setState(bytes);
  layer.set({ mode: 1, visible: true, selected: 0 });
  map.getSource("places").setData({ type: "FeatureCollection", features: [
    ...r.twins.slice(0, shown).map((t, rank) => point(t.centre, { own: false, area: areaOf(t.cells), rank })),
    point(r.centre, { own: true, area: areaOf(r.cells), rank: -1 })] });
  if (shown === 0 || shown === r.twins.length) list();  // once, not as the demo adds twins
}

function thumbnail([lat, lon], areaKm2) {
  const span = Math.max(3, 1.4 * Math.sqrt(areaKm2));
  const z = Math.max(2, Math.min(12, Math.round(Math.log2((40075 * Math.cos((lat * Math.PI) / 180)) / span))));
  const n = 2 ** z;
  const x = Math.floor(((lon + 180) / 360) * n) % n;
  const r = (lat * Math.PI) / 180;
  const y = Math.floor(((1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2) * n);
  return IMAGERY.replace("{z}", z).replace("{y}", Math.max(0, Math.min(n - 1, y))).replace("{x}", (x + n) % n);
}

function list() {
  const { r } = ui;
  const area = areaOf(r.cells);
  $("twins-title").textContent = ui.name;
  $("twins-summary").textContent = `${km2(area)} · the ${r.twins.length} closest of ${r.candidates.toLocaleString()} places of similar size · compared on ${LAYERS.filter(([k]) => ui.on.has(k)).map(([, w]) => w.toLowerCase()).join(", ")}`;
  const item = (rank, centre, cells, title) => `
    <li data-rank="${rank}" class="${rank < 0 ? "own" : ""}">
      <img loading="lazy" alt="" src="${thumbnail(centre, areaOf(cells))}">
      <div><div class="title"><span>${title}</span></div>
      <div class="meta">${km2(areaOf(cells))} · ${where(centre)}</div></div>
    </li>`;
  $("twins-list").innerHTML = item(-1, r.centre, r.cells, ui.name)
    + r.twins.map((t, k) => item(k, t.centre, t.cells, `Twin ${k + 1}`)).join("");
}

function select(rank, fly) {
  layer.set({ selected: rank >= 0 ? rank + 1 : OWN });
  for (const li of $("twins-list").children) li.classList.toggle("selected", Number(li.dataset.rank) === rank);
  const box = $("twins-list"), li = box.querySelector(`li[data-rank="${rank}"]`);
  if (li && (li.offsetTop < box.scrollTop || li.offsetTop + li.offsetHeight > box.scrollTop + box.clientHeight)) {
    box.scrollTo({ top: li.offsetTop - 8, behavior: "smooth" });  // the list only, not the page
  }
  if (!fly) return;
  const place = rank >= 0 ? ui.r.twins[rank] : ui.r;
  const [lat, lon] = place.centre;
  const span = Math.max(20, 2.2 * Math.sqrt(areaOf(place.cells)));  // km across the view
  const width = map.getContainer().clientWidth;
  const zoom = Math.log2((40075 * Math.cos((lat * Math.PI) / 180) * width) / (512 * span));
  map.flyTo({ center: [lon, lat], zoom: Math.min(11, Math.max(2, zoom)), duration: 1600 });
}

// --- Searching ----------------------------------------------------------------------------------

async function search(rings, name) {
  ui.demo++;  // a search ends the demo
  ui.rings = rings;
  const mine = ++ui.searches;  // a newer search replaces this one's answer
  $("twins-summary").textContent = "Searching…";
  const field = await fullField();
  if (mine !== ui.searches) return;
  const query = field.regionCells(rings);
  if (!query.size) { clear(); $("twins-summary").textContent = "No land found inside your drawing. Try sketching over land."; return; }
  const started = performance.now();
  const r = await field.twins(query, { layers: [...ui.on], keep: TWINS });
  if (mine !== ui.searches) return;
  show({ own: [...r.own], centre: r.centre, cells: r.cells, candidates: candidateCount(field.places, r.own, query.keys(), r.cells),
    twins: r.twins.map((t) => ({ ...t, territories: [...field.places.territories(t.place)] })) }, name);
  $("twins-summary").textContent += ` · ${((performance.now() - started) / 1000).toFixed(1)} s`;
  await wait(900);  // the drawn place a moment, then the world: the twins are anywhere
  if (mine === ui.searches && !ui.drawing) map.flyTo({ ...world(), duration: 2600 });
}

/** No answer: the previous one taken off the map and the list (a drawing with no land). */
function clear() {
  Object.assign(ui, { r: null, rings: null });
  layer.set({ visible: false });
  map.getSource("places").setData(EMPTY);
  $("twins-title").textContent = "Similar regions";
  $("twins-list").replaceChildren();
}

// --- Drawing ------------------------------------------------------------------------------------

function setDrawing(on) {
  ui.drawing = on;
  $("twins-draw").classList.toggle("on", on);
  $("twins-draw").lastChild.textContent = on ? "Click and drag around a region…" : "Draw a region";
  map.getCanvas().style.cursor = on ? "crosshair" : "";
  if (on && ui.demoLayers) {  // the example's layers were its own: a drawing starts from the default
    Object.assign(ui, { on: new Set(DEFAULT_LAYERS), demoLayers: false });
    layerChips();
  }
  if (on) { map.dragPan.disable(); map.touchZoomRotate.disable(); fullField(); }
  else { map.dragPan.enable(); map.touchZoomRotate.enable(); map.touchZoomRotate.disableRotation(); }
}

function showSketch(points, closed) {
  const ring = points.map((p) => [p.lng, p.lat]);
  map.getSource("sketch").setData(ring.length < 2 ? EMPTY : {
    type: "Feature", geometry: { type: "LineString", coordinates: closed ? [...ring, ring[0]] : ring } });
}

function drawing() {
  const begin = (e) => { if (!ui.drawing) return; e.preventDefault(); ui.sketch = { points: [e.lngLat], last: e.point }; };
  const extend = (e) => {
    if (!ui.sketch || Math.hypot(e.point.x - ui.sketch.last.x, e.point.y - ui.sketch.last.y) < 4) return;
    ui.sketch.points.push(e.lngLat);
    ui.sketch.last = e.point;
    showSketch(ui.sketch.points, false);
  };
  const end = () => {
    if (!ui.sketch) return;
    const { points } = ui.sketch;
    ui.sketch = null;
    setDrawing(false);
    if (points.length < 3) { showSketch([], false); return; }
    showSketch(points, true);
    search([points.map((p) => [p.lng, p.lat])], "Your place");
  };
  map.on("mousedown", begin);
  map.on("touchstart", (e) => { if (e.points.length === 1) begin(e); });
  map.on("mousemove", extend);
  map.on("touchmove", extend);
  map.on("mouseup", end);
  map.on("touchend", end);
  $("twins-draw").onclick = () => setDrawing(!ui.drawing);
  addEventListener("keydown", (e) => { if (e.key === "Escape" && ui.drawing) { ui.sketch = null; setDrawing(false); } });
}

function layerChips() {
  $("twins-layers").replaceChildren(...LAYERS.map(([key, words, icon]) => {
    const b = document.createElement("button");
    b.className = ui.on.has(key) ? "on" : "";
    b.setAttribute("aria-pressed", ui.on.has(key));
    b.innerHTML = `<span class="ms">${ui.on.has(key) ? "check" : icon}</span>${words}`;
    b.onclick = () => {
      if (ui.on.has(key) && ui.on.size === 1) return;  // something must be compared
      ui.on.has(key) ? ui.on.delete(key) : ui.on.add(key);
      ui.demoLayers = false;  // the visitor's choice, kept for drawings
      layerChips();
      if (ui.rings) search(ui.rings, ui.name);
    };
    return b;
  }));
}

// --- The demo: the example drawn, snapped, then its twins found ---------------------------------

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const boundsOf = (ring) => {
  const lons = ring.map(([lon]) => lon), lats = ring.map(([, lat]) => lat);
  return [[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]];
};

/** The example's outline drawn on over `ms`, as a hand draws it (closed at the end). */
async function sketchOn(ring, ms, still) {
  const steps = [...ring, ring[0]];
  const lengths = steps.slice(1).map(([x, y], k) => Math.hypot(x - steps[k][0], y - steps[k][1]));
  const total = lengths.reduce((a, b) => a + b, 0), started = performance.now();
  for (;;) {
    if (!still()) return;
    const p = Math.min(1, (performance.now() - started) / ms);
    let left = p * total, k = 0;
    const points = [steps[0]];
    while (k < lengths.length && left >= lengths[k]) { left -= lengths[k]; points.push(steps[++k]); }
    if (k < lengths.length) {
      const f = left / lengths[k], [x0, y0] = steps[k], [x1, y1] = steps[k + 1];
      points.push([x0 + f * (x1 - x0), y0 + f * (y1 - y0)]);
    }
    showSketch(points.map(([lng, lat]) => ({ lng, lat })), false);
    if (p >= 1) return;
    await new Promise(requestAnimationFrame);
  }
}

/** Open on the example's place; when the map is in view, draw it, snap it, pull back to its
 * twins nearby as they appear one after another, then out to the whole world. */
async function demo(example) {
  const mine = ++ui.demo, still = () => mine === ui.demo;
  Object.assign(ui, { on: new Set(example.layers), demoLayers: true });
  ui.rings = [example.ring];
  layerChips();
  const view = example.view ? [example.view.slice(0, 2), example.view.slice(2)] : [[-170, -60], [180, 75]];
  if (reduced) { showSketch(example.ring.map(([lng, lat]) => ({ lng, lat })), true); show(example, example.name); map.jumpTo(world()); return; }
  showSketch([], false);
  show(example, example.name, 0);
  layer.set({ visible: false });
  map.fitBounds(boundsOf(example.ring), { duration: 0, padding: 70 });
  await inView();
  await wait(500);
  if (!still()) return;
  await sketchOn(example.ring, 1600, still);
  if (!still()) return;
  showSketch(example.ring.map(([lng, lat]) => ({ lng, lat })), true);
  await wait(350);
  if (!still()) return;
  layer.set({ visible: true });  // the natural place it snaps to
  await wait(1400);
  if (!still()) return;
  map.fitBounds(view, { duration: 3000, padding: 20 });
  for (let k = 1; k <= example.twins.length && still(); k++) {
    show(example, example.name, k);
    await wait(k <= 10 ? 220 : 40);
  }
  await wait(1800);
  if (still()) map.flyTo({ ...world(), duration: 3000 });  // then the whole world's twins
}

const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
let seen = null;
/** Resolves once the map is mostly on screen. */
function inView() {
  seen ??= new Promise((resolve) => {
    new IntersectionObserver((entries, watcher) => {
      if (entries.some((e) => e.isIntersecting)) { watcher.disconnect(); resolve(); }
    }, { threshold: 0.6 }).observe($("twins-map"));
  });
  return seen;
}

async function start() {
  const example = await (await fetch("data/twins/example.json")).json();
  const [, field] = await Promise.all([makeMap(), lightField()]);
  light = field;
  layer = fieldLayer(light, { onError: (m) => { $("twins-summary").textContent = m; } });
  layer.id = "twins-field";
  map.addLayer(layer, "places-glow");
  demo(example);
  $("twins-replay").onclick = () => { ui.searches++; demo(example); };  // any search in flight dropped
  drawing();
  $("twins-list").onclick = (e) => { const li = e.target.closest("li"); if (li) select(Number(li.dataset.rank), true); };
  map.on("click", (e) => {
    if (ui.drawing || !ui.r) return;
    const marker = map.getZoom() < 6 && map.queryRenderedFeatures(e.point, { layers: ["places-glow"] })[0];
    if (marker) { select(marker.properties.rank, true); return; }
    const t = light.runs.territoryAt(e.lngLat.lat, e.lngLat.lng);
    if (ui.r.own.includes(t)) select(-1, false);
    else if (ui.twinOf.has(t)) select(ui.twinOf.get(t), false);
  });
  $("twins-loading").classList.add("done");
}

new IntersectionObserver((entries, watcher) => {
  if (entries.some((e) => e.isIntersecting)) { watcher.disconnect(); start(); }
}, { rootMargin: "300px" }).observe($("twins"));
