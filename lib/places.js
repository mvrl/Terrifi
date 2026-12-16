// Natural places and twins: the browser's copy of territory.places (Places, snap, twins,
// content_of), with the same constants. The search over candidate places is a function of a
// slice of them (`candidatesIn`), so it runs in one thread or split across workers (field.js).
// Tested against the Python by tests/territory/test_web.py.

import { EARTH_RADIUS_KM } from "./healpix.js";
import { HALF } from "./half.js";

export const SNAP_RANGE = 4.0;
export const SNAP_MINIMUM = 0.3;
export const TWIN_RANGE = 2.0;
export const NEIGHBOURHOOD = 1.5;
export const KEEP = 40;

const D2R = Math.PI / 180;

/** The merge history as ranges of one order of the territories (the bundle's `places`: the
 * order, then each place's parent, start, end), with each place's cells with data. */
export class Places {
  constructor(array, territories, count, cells) {
    const t = territories, p = count;
    this.count = p;
    this.order = array.subarray(0, t);
    this.parent = array.subarray(t, t + p);
    this.start = array.subarray(t + p, t + 2 * p);
    this.end = array.subarray(t + 2 * p, t + 3 * p);
    this.position = new Int32Array(t);
    this.prefix = new Float64Array(t + 1);  // cells with data along the order
    for (let i = 0; i < t; i++) {
      this.position[this.order[i]] = i;
      this.prefix[i + 1] = this.prefix[i] + cells[this.order[i]];
    }
  }

  /** A place's cells with data. */
  cells(v) { return this.prefix[this.end[v]] - this.prefix[this.start[v]]; }

  /** A place's territories. */
  territories(v) { return this.order.subarray(this.start[v], this.end[v]); }
}

/** The place a drawing (Map territory -> its cells inside) most likely means, and its overlap
 * over union, among places of 1/SNAP_RANGE to SNAP_RANGE times its area; null below
 * SNAP_MINIMUM. */
export function snap(places, query) {
  let drawn = 0;
  for (const c of query.values()) drawn += c;
  const shared = new Map();
  for (const [t, c] of query) {
    for (let v = t; v >= 0 && places.cells(v) <= SNAP_RANGE * drawn; v = places.parent[v]) {
      shared.set(v, (shared.get(v) || 0) + c);
    }
  }
  let best = null, score = SNAP_MINIMUM;
  for (const [v, common] of shared) {
    const area = places.cells(v);
    const overlap = common / (drawn + area - common);
    if (area >= drawn / SNAP_RANGE && overlap > score) { best = v; score = overlap; }
  }
  return best === null ? null : { place: best, overlap: score };
}

/** A region's (Map territory -> weight) cells, area-weighted mean and SD of each compared
 * layer's features, and centre (degrees). `data`: { cells, centres, cellKm2, layers: [{
 * features (float16 bits, territories x d), d, weight }] }. */
export function contentOf(data, region) {
  const means = data.layers.map((l) => new Float64Array(l.d)), sds = data.layers.map((l) => new Float64Array(l.d));
  const unit = [0, 0, 0];
  let cells = 0;
  for (const [t, w] of region) {
    cells += w;
    data.layers.forEach((l, k) => {
      for (let j = 0, o = t * l.d; j < l.d; j++) { const x = HALF[l.features[o + j]]; means[k][j] += w * x; sds[k][j] += w * x * x; }
    });
    addUnit(unit, w, data.centres[2 * t], data.centres[2 * t + 1]);
  }
  data.layers.forEach((l, k) => {
    for (let j = 0; j < l.d; j++) {
      means[k][j] /= cells;
      sds[k][j] = Math.sqrt(Math.max(0, sds[k][j] / cells - means[k][j] ** 2));
    }
  });
  return { cells, means, sds, centre: centreOf(unit) };
}

/** Which positions of the order hold the `taken` territories, as running counts (t + 1). */
export function blockedOf(places, taken) {
  const blocked = new Int32Array(places.order.length + 1);
  for (const t of taken) blocked[places.position[t] + 1] = 1;
  for (let i = 1; i < blocked.length; i++) blocked[i] += blocked[i - 1];
  return blocked;
}

/** The places p0 to p1 of `low` to `high` cells holding none of the blocked territories: their
 * cells, distance to the target (the squared 2-Wasserstein distance of the diagonal Gaussians,
 * each layer times its weight), and centre. */
export function candidatesIn(places, data, target, blocked, low, high, p0, p1) {
  const place = [], cells = [], distance = [], centre = [];
  for (let v = p0; v < p1; v++) {
    const size = places.cells(v);
    if (size < low || size > high || blocked[places.end[v]] !== blocked[places.start[v]]) continue;
    const c = rangeContent(places, data, v, target);
    place.push(v); cells.push(c.cells); distance.push(c.distance); centre.push(...c.centre);
  }
  return { place: Int32Array.from(place), cells: Float64Array.from(cells),
    distance: Float64Array.from(distance), centre: Float64Array.from(centre) };
}

function rangeContent(places, data, v, target) {
  const sums = data.layers.map((l) => new Float64Array(2 * l.d)), unit = [0, 0, 0];
  let cells = 0;
  for (let i = places.start[v]; i < places.end[v]; i++) {
    const t = places.order[i], a = data.cells[t];
    cells += a;
    data.layers.forEach((l, k) => {
      const s = sums[k];
      for (let j = 0, o = t * l.d; j < l.d; j++) { const x = HALF[l.features[o + j]]; s[j] += a * x; s[l.d + j] += a * x * x; }
    });
    addUnit(unit, a, data.centres[2 * t], data.centres[2 * t + 1]);
  }
  let distance = 0;
  data.layers.forEach((l, k) => {
    let part = 0;
    for (let j = 0; j < l.d; j++) {
      const m = sums[k][j] / cells, s = Math.sqrt(Math.max(0, sums[k][l.d + j] / cells - m * m));
      part += (m - target.means[k][j]) ** 2 + (s - target.sds[k][j]) ** 2;
    }
    distance += l.weight * l.weight * part;
  });
  return { cells, distance, centre: centreOf(unit) };
}

/** Candidate arrays of slices, joined in order. */
export function joined(parts) {
  const join = (name, Type) => {
    const out = new Type(parts.reduce((a, p) => a + p[name].length, 0));
    let o = 0;
    for (const p of parts) { out.set(p[name], o); o += p[name].length; }
    return out;
  };
  return { place: join("place", Int32Array), cells: join("cells", Float64Array),
    distance: join("distance", Float64Array), centre: join("centre", Float64Array) };
}

/** A drawing's twins (Map territory -> its cells inside): its place (snap, or the drawing
 * itself) and the `keep` nearest places of about its size by content. `search(target, blocked,
 * low, high)` finds the candidates (all places in this thread by default; workers: field.js). */
export async function twins(places, data, query, { keep = KEEP, search = null } = {}) {
  const found = snap(places, query);
  const own = found ? new Map(Array.from(places.territories(found.place), (t) => [t, data.cells[t]])) : query;
  const target = contentOf(data, own);
  const blocked = blockedOf(places, [...own.keys(), ...query.keys()]);
  const low = target.cells / TWIN_RANGE, high = TWIN_RANGE * target.cells;
  const candidates = search ? await search(target, blocked, low, high)
    : candidatesIn(places, data, target, blocked, low, high, 0, places.count);
  const home = { centre: target.centre, radius: radius(target.cells, data.cellKm2) };
  const chosen = chosenOf(places, data, candidates, home, keep);
  const median = Math.sqrt(medianOf(candidates.distance)) || 1;
  return { place: found, own: [...own.keys()].sort((a, b) => a - b), cells: target.cells, centre: target.centre,
    twins: chosen.map((i) => ({ place: candidates.place[i], distance: candidates.distance[i],
      match: Math.max(0, 1 - Math.sqrt(candidates.distance[i]) / median), cells: candidates.cells[i],
      centre: [candidates.centre[2 * i], candidates.centre[2 * i + 1]] })) };
}

/** The nearest candidates (ties by place) that neither overlap a nearer one nor neighbour it or
 * `home`. */
function chosenOf(places, data, candidates, home, keep) {
  const sorted = Array.from(candidates.distance.keys()).sort((a, b) => candidates.distance[a] - candidates.distance[b]);
  const chosen = [], near = [home];
  for (const i of sorted) {
    if (chosen.length === keep) break;
    const v = candidates.place[i];
    if (chosen.some((j) => places.start[v] < places.end[candidates.place[j]] && places.start[candidates.place[j]] < places.end[v])) continue;
    const me = { centre: [candidates.centre[2 * i], candidates.centre[2 * i + 1]], radius: radius(candidates.cells[i], data.cellKm2) };
    if (near.some((n) => km(me.centre, n.centre) < NEIGHBOURHOOD * (me.radius + n.radius))) continue;
    chosen.push(i);
    near.push(me);
  }
  return chosen;
}

function medianOf(values) {
  if (!values.length) return 0;
  const s = Float64Array.from(values).sort(), h = s.length >> 1;
  return s.length % 2 ? s[h] : (s[h - 1] + s[h]) / 2;
}

const radius = (cells, cellKm2) => Math.sqrt((cells * cellKm2) / Math.PI);

function addUnit(unit, w, latDeg, lonDeg) {
  const lat = latDeg * D2R, lon = lonDeg * D2R;
  unit[0] += w * Math.cos(lat) * Math.cos(lon);
  unit[1] += w * Math.cos(lat) * Math.sin(lon);
  unit[2] += w * Math.sin(lat);
}

function centreOf([x, y, z]) {
  const norm = Math.hypot(x, y, z) || 1;
  return [Math.asin(Math.max(-1, Math.min(1, z / norm))) / D2R, Math.atan2(y / norm, x / norm) / D2R];
}

function km([lat1, lon1], [lat2, lon2]) {
  const p1 = lat1 * D2R, p2 = lat2 * D2R;
  const h = Math.sin((p2 - p1) / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(((lon2 - lon1) * D2R) / 2) ** 2;
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.min(1, Math.sqrt(h)));
}
