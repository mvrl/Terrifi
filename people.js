// The people weight (the paper's supplement): one slider over the people weight alpha, two places
// side by side (a city, open land), each drawn as its territories at that alpha
// (build/people.py: data/people/). The total number of territories stays about the same, so as
// alpha grows cities get more, smaller territories and open land fewer, larger ones. Under the
// panes, what the weight does on the point benchmark (each alpha against alpha = 0). Starts at
// alpha = 0 with instructions; nothing moves until the slider does.

const $ = (id) => document.getElementById(id);
let D = null, step = 0;
const chosen = { city: 0, land: 0 };
const sat = { city: false, land: false };
const src = (place, alpha) => `data/people/${place.slug}/${alpha}.png`;
const signed = (v, digits) => `${v > 0 ? "+" : v < 0 ? "−" : "±"}${Math.abs(v).toFixed(digits)}`;

function placesOf(kind) { return D.places.filter((p) => p.kind === kind); }

/** Every alpha's image of a place, fetched ahead, so the slider swaps without a wait. */
function preload(place) {
  for (const a of D.alphas) { const img = new Image(); img.src = src(place, a); }
}

function chips(kind) {
  $(`people-${kind}-chips`).replaceChildren(...placesOf(kind).map((p, k) => {
    const b = document.createElement("button");
    b.className = k === chosen[kind] ? "on" : "";
    b.textContent = p.name;
    b.onclick = () => { chosen[kind] = k; preload(p); chips(kind); pane(kind); };
    return b;
  }));
}

function pane(kind) {
  const place = placesOf(kind)[chosen[kind]], alpha = D.alphas[step];
  const figure = $(`people-${kind}`);
  figure.querySelector(".field").src = src(place, alpha);
  const inset = figure.querySelector(".inset");
  inset.src = `data/people/${place.slug}/imagery.jpg`;
  figure.classList.toggle("sat", sat[kind]);
  const n = place.counts[step], n0 = place.counts[0];
  const change = step === 0 ? "" : ` <span class="change">(${n0} at α = 0)</span>`;
  figure.querySelector("figcaption").innerHTML = sat[kind]
    ? `${place.name} · Sentinel-2`
    : `${place.name} · <b>${n}</b> territories${change}`;
}

function readout() {
  const alpha = D.alphas[step], s = D.scores.find((r) => r.alpha === alpha);
  $("people-alpha").textContent = alpha === 0 ? "0 (TerriFi)" : String(alpha);
  if (alpha === 0) {
    $("people-scores").innerHTML = "<span class=\"hint\"><span class=\"ms\">swipe_right</span><span>At α = 0 (TerriFi), every square kilometer of land counts equally. <b>Drag the slider right</b> to weight by population: cities split into finer territories while sparsely populated areas merge into coarser ones. Switch locations above each map, or click the satellite inset to compare with imagery.</span></span>";
    return;
  }
  const item = (name, v, wins, digits, unit = "") =>
    `<span class="${v > 0 ? "up" : "down"}">${name} <b>${signed(v, digits)}${unit}</b> · ahead in ${wins} folds</span>`;
  $("people-scores").innerHTML = item("Socioeconomic R²", s.socio, s.socio_wins, 3)
    + item("Environmental R²", s.env, s.env_wins, 3)
    + item("Land cover accuracy", s.land, s.land_wins, 2, " pts");
}

function render() {
  $("people-slider").value = step;
  pane("city");
  pane("land");
  readout();
}

async function start() {
  D = await (await fetch("data/people/data.json")).json();
  const slider = $("people-slider");
  slider.max = D.alphas.length - 1;
  $("people-ticks").replaceChildren(...D.alphas.map((a) => {
    const span = document.createElement("span");
    span.textContent = a === 0 ? "0" : String(a).replace(/^0/, "");
    return span;
  }));
  slider.oninput = () => { step = Number(slider.value); render(); };
  for (const kind of ["city", "land"]) {
    chips(kind);
    preload(placesOf(kind)[0]);
    $(`people-${kind}`).querySelector(".inset-btn").onclick = () => { sat[kind] = !sat[kind]; pane(kind); };
  }
  render();
}

new IntersectionObserver((entries, watcher) => {
  if (entries.some((e) => e.isIntersecting)) { watcher.disconnect(); start(); }
}, { threshold: 0.3 }).observe($("people"));
