// The map: TerriFi's satellite field over Sentinel-2 cloudless, with a swipe divider, and a click
// that outlines one territory. Only what the map draws is loaded (light.js).
// Drawing is the territory-fields library's (lib/layer.js); the cells are lib/healpix.js's.

import { fieldLayer } from "./lib/layer.js";
import { lightField } from "./light.js";

const IMAGERY = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg";
// the first is where the map opens
const PLACES = [
  { name: "World", center: [12, 22], zoom: 1.3 },
  { name: "Himalaya", center: [86.7, 28.1], zoom: 7.0 },
  { name: "Nile delta", center: [31.0, 30.7], zoom: 7.2 },
  { name: "Salar de Uyuni", center: [-67.6, -20.3], zoom: 7.6 },
  { name: "Aral Sea", center: [59.8, 45.0], zoom: 7.0 },
  { name: "Rondônia", center: [-62.6, -10.6], zoom: 7.4 },
  { name: "Iceland", center: [-18.8, 64.9], zoom: 6.0 },
];
const $ = (id) => document.getElementById(id);

const view = { mode: "swipe", split: 0.5 };
let map, mapReady, field, layer, selection, cellsOf;

function makeMap() {
  map = new maplibregl.Map({
    container: "map",
    style: { version: 8,
      sources: { imagery: { type: "raster", tiles: [IMAGERY], tileSize: 256, maxzoom: 14,
        attribution: '<a href="https://s2maps.eu" target="_blank">Sentinel-2 cloudless 2023</a> by EOX' } },
      layers: [{ id: "imagery", type: "raster", source: "imagery" }] },
    center: PLACES[0].center, zoom: PLACES[0].zoom, maxZoom: 13, maxPitch: 0, dragRotate: false,
    pitchWithRotate: false, touchPitch: false, cooperativeGestures: true,
    attributionControl: { compact: true },
  });
  // the style's load, caught as it happens (map.loaded() is also false while tiles load, so it
  // cannot tell later whether this has fired)
  mapReady = new Promise((resolve) => map.once("load", resolve));
  map.touchZoomRotate.disableRotation();
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
  map.scrollZoom.setWheelZoomRate(1 / 300);
}

/** A field layer drawn only left of the divider in swipe view (a scissor around the library's). */
function clipped(inner, id) {
  return { ...inner, id,
    render(gl, ...rest) {
      if (view.mode === "imagery") return;
      const swipe = view.mode === "swipe";
      if (swipe) {
        gl.enable(gl.SCISSOR_TEST);
        gl.scissor(0, 0, Math.round(view.split * gl.drawingBufferWidth), gl.drawingBufferHeight);
      }
      inner.render(gl, ...rest);
      if (swipe) gl.disable(gl.SCISSOR_TEST);
    } };
}

function setView(mode) {
  view.mode = mode;
  for (const b of document.querySelectorAll("[data-view]")) b.classList.toggle("on", b.dataset.view === mode);
  $("divider").hidden = mode !== "swipe";
  placeDivider();
  map.triggerRepaint();
}

function placeDivider() { $("divider").style.left = `${100 * view.split}%`; }

function dragDivider() {
  const divider = $("divider");
  divider.addEventListener("pointerdown", (event) => {
    divider.setPointerCapture(event.pointerId);
    const box = divider.parentElement.getBoundingClientRect();
    const move = (e) => {
      view.split = Math.min(0.98, Math.max(0.02, (e.clientX - box.left) / box.width));
      placeDivider();
      map.triggerRepaint();
    };
    move(event);
    divider.onpointermove = move;
    divider.onpointerup = () => { divider.onpointermove = null; };
  });
}

/** Outline territory `t` (the library's mode 1: kind 3 for it, 1 for the others), or clear. */
function select(t, lngLat) {
  if (t === null) {
    selection.set({ visible: false });
    $("readout").hidden = true;
    return;
  }
  const state = new Uint8Array(4 * field.count);
  for (let k = 0; k < field.count; k++) state[4 * k] = 1;
  state[4 * t] = 3;
  state[4 * t + 2] = 1;  // its place index (1): outlined where it changes
  selection.setState(state);
  selection.set({ visible: true, mode: 1, selected: 1 });
  cellsOf ??= field.runs.territoryCells(field.count);
  const km2 = cellsOf[t] * field.meta.cell_km2;
  const [r, g, b] = field.rgb.subarray(3 * t, 3 * t + 3);
  $("readout").hidden = false;
  $("readout").innerHTML = `<b><span class="swatch" style="background:rgb(${r},${g},${b})"></span>Territory ${t.toLocaleString()}</b><br>`
    + `${cellsOf[t].toLocaleString()} cells · ${km2 >= 100 ? Math.round(km2).toLocaleString() : km2.toFixed(1)} km²<br>`
    + `<span style="opacity:.75">${lngLat.lat.toFixed(3)}°, ${lngLat.lng.toFixed(3)}° · represented by one shared code</span>`;
}

async function start() {
  makeMap();
  dragDivider();
  for (const place of PLACES) {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.textContent = place.name;
    chip.onclick = () => map.flyTo({ center: place.center, zoom: place.zoom, speed: 1.6 });
    $("places").append(chip);
  }
  for (const b of document.querySelectorAll("[data-view]")) b.onclick = () => setView(b.dataset.view);
  try {
    field = await lightField((p) => { $("bar").style.width = `${100 * p}%`; });
  } catch (error) {
    $("loading-text").textContent = `The field could not load (${error.message}).`;
    return;
  }
  await mapReady;
  const onError = (message) => { $("loading-text").textContent = message; };
  layer = clipped(fieldLayer(field, { onError }), "field");
  layer.settings.opacity = 1;  // the field opaque: no imagery through it
  selection = fieldLayer(field, { onError });
  selection.id = "selection";
  selection.settings.visible = false;
  map.addLayer(layer);
  map.addLayer(selection);
  $("loading").classList.add("done");
  setView("swipe");
  map.on("click", ({ lngLat }) => {
    const t = field.runs.territoryAt(lngLat.lat, lngLat.lng);
    select(t === field.meta.none ? null : t, lngLat);
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") select(null); });
}

// load when the map comes near the screen
const watcher = new IntersectionObserver((entries) => {
  if (entries.some((e) => e.isIntersecting)) { watcher.disconnect(); start(); }
}, { rootMargin: "300px" });
watcher.observe($("explore"));

// the top bar's elevation once the page scrolls
const bar = document.querySelector(".top-bar");
addEventListener("scroll", () => bar.classList.toggle("scrolled", scrollY > 8), { passive: true });

// the citation's copy button
if ($("copy-bib")) $("copy-bib").onclick = async () => {
  try { await navigator.clipboard.writeText($("bibtex").innerText); $("copy-bib").lastChild.textContent = "Copied"; } catch { /* no clipboard */ }
};

// the code snippets' copy buttons (the prompt "$ " left out)
for (const button of document.querySelectorAll(".snippet .copy")) {
  button.onclick = async () => {
    const code = button.closest(".snippet").querySelector("code").innerText.replace(/^\$ /, "");
    try {
      await navigator.clipboard.writeText(code);
      button.firstChild.textContent = "check";
      setTimeout(() => { button.firstChild.textContent = "content_copy"; }, 1500);
    } catch { /* no clipboard */ }
  };
}
