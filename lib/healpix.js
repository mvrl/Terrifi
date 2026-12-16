// HEALPix in RING order and the territories as runs along the rings: the browser's copy of
// territory.healpix (cell_of, ring_table, ring_coordinate, polygon_ranges, disk_ranges, Runs),
// one query at a time. Tested against it by tests/territory/test_web.py.

const HALF_PI = Math.PI / 2;
const TWO_PI = 2 * Math.PI;
const D2R = Math.PI / 180;
export const EARTH_RADIUS_KM = 6371.0088;  // territory.geo.EARTH_RADIUS_KM

const mod = (a, b) => ((a % b) + b) % b;

/** Every ring's centre latitude (radians), first cell, cell count, and centre offset (cell j
 * of a ring at longitude (j + offset) 2pi / count), rings 0 to 4n (the poles hold none). */
export function ringTable(n) {
  const size = 4 * n + 1;
  const t = { n, lat: new Float64Array(size), first: new Float64Array(size),
    count: new Int32Array(size), offset: new Float64Array(size) };
  for (let i = 0; i < size; i++) {
    const polar = i < 2 * n ? i : 4 * n - i;
    const cap = polar < n;
    const zCap = 1 - (polar * polar) / (3 * n * n);
    const z = cap ? (i < 2 * n ? zCap : -zCap) : 4 / 3 - (2 * i) / (3 * n);
    t.lat[i] = Math.asin(Math.max(-1, Math.min(1, z)));
    t.count[i] = cap ? 4 * polar : 4 * n;
    let first = 2 * n * (n - 1) + (i - n) * 4 * n;
    if (cap && i < 2 * n) first = 2 * polar * (polar - 1);
    if (cap && i >= 2 * n) first = 12 * n * n - 2 * polar * (polar + 1);
    t.first[i] = first;
    t.offset[i] = cap ? 0.5 : 0.5 * (1 - mod(i - n, 2));
  }
  return t;
}

/** The continuous ring number of z = sin(latitude): ring i's centres at i. */
export function ringCoordinate(z, n) {
  if (z > 2 / 3) return n * Math.sqrt(Math.max(0, 3 * (1 - z)));
  if (z < -2 / 3) return 4 * n - n * Math.sqrt(Math.max(0, 3 * (1 + z)));
  return n * (2 - 1.5 * z);
}

/** The cell holding a point (radians), as its ring and position on the ring (ang2pix_ring). */
export function cellOf(lat, lon, n) {
  const z = Math.sin(lat);
  const za = Math.abs(z);
  const tt = mod(lon, TWO_PI) / HALF_PI;
  if (za <= 2 / 3) {
    const jp = Math.floor(n * (0.5 + tt) - n * z * 0.75);
    const jm = Math.floor(n * (0.5 + tt) + n * z * 0.75);
    const ir = n + 1 + jp - jm;
    const ip = mod(Math.floor((jp + jm - n + 1 - (ir & 1) + 1) / 2), 4 * n);
    return { ring: ir + n - 1, pos: ip };
  }
  const tp = tt - Math.floor(tt);
  const root = n * Math.sqrt(Math.max(0, 3 * (1 - za)));
  const ir = Math.floor(tp * root) + Math.floor((1 - tp) * root) + 1;
  const ip = mod(Math.floor(tt * ir), 4 * ir);
  return z > 0 ? { ring: ir, pos: ip } : { ring: 4 * n - ir, pos: ip };
}

/** Positions [low, high) on a ring of the cells whose centres' longitude (radians) lies in
 * [west, east): one range, two where it wraps, none where east <= west (spans_to_ranges). */
export function spanRanges(t, ring, west, east) {
  const count = t.count[ring];
  const width = TWO_PI / count;
  let low = Math.ceil(west / width - t.offset[ring]);
  let high = Math.ceil(east / width - t.offset[ring]) - 1;
  if (high < low) return [];
  if (high - low + 1 >= count) return [[0, count]];
  low = mod(low, count);
  high = mod(high, count);
  return high < low ? [[low, count], [0, high + 1]] : [[low, high + 1]];
}

/** [ring, low, high) ranges of the cells whose centres are inside a polygon: its rings (outer
 * and holes) as [lon, lat] degrees, edges straight in them, longitudes unwrapped or not. */
export function polygonRanges(t, rings) {
  const n = t.n;
  const crossings = new Map();
  for (const vertices of rings) {
    for (let a = 0; a < vertices.length; a++) {
      const [x0, y0] = vertices[a];
      const [x1, y1] = vertices[(a + 1) % vertices.length];
      const lon0 = x0 * D2R, lat0 = y0 * D2R, lon1 = x1 * D2R, lat1 = y1 * D2R;
      const r0 = ringCoordinate(Math.sin(lat0), n), r1 = ringCoordinate(Math.sin(lat1), n);
      const low = Math.max(1, Math.ceil(Math.min(r0, r1)));
      const high = Math.min(4 * n, Math.ceil(Math.max(r0, r1)));
      for (let r = low; r < high; r++) {
        const lon = lon0 + ((t.lat[r] - lat0) / (lat1 - lat0)) * (lon1 - lon0);
        if (!crossings.has(r)) crossings.set(r, []);
        crossings.get(r).push(lon);
      }
    }
  }
  const out = [];
  for (const [ring, lons] of crossings) {
    lons.sort((a, b) => a - b);
    for (let k = 0; k + 1 < lons.length; k += 2) {
      for (const [low, high] of spanRanges(t, ring, lons[k], lons[k + 1])) out.push([ring, low, high]);
    }
  }
  return out;
}

/** [ring, low, high) ranges of the cells whose centres are within `radiusKm` of a point
 * (radians): on each ring the disk crosses, its span in closed form. */
export function diskRanges(t, lat, lon, radiusKm) {
  const n = t.n;
  const rho = radiusKm / EARTH_RADIUS_KM;
  const top = ringCoordinate(Math.sin(Math.min(lat + rho, HALF_PI)), n);
  const bottom = ringCoordinate(Math.sin(Math.max(lat - rho, -HALF_PI)), n);
  const out = [];
  for (let r = Math.max(1, Math.ceil(top)); r <= Math.min(4 * n - 1, Math.floor(bottom)); r++) {
    const cosine = (Math.cos(rho) - Math.sin(t.lat[r]) * Math.sin(lat)) /
      Math.max(1e-12, Math.cos(t.lat[r]) * Math.cos(lat));
    if (cosine > 1) continue;
    const half = Math.acos(Math.max(-1, cosine));
    for (const [low, high] of spanRanges(t, r, lon - half, lon + half)) out.push([r, low, high]);
  }
  return out;
}

/** The territories as runs along the rings (territory.web's runs): each run's first position on
 * its ring (`starts`) and its territory (`territories`, `none` without data); `rings[i]` the
 * first run of ring i. */
export class Runs {
  constructor(t, starts, territories, rings, none) {
    Object.assign(this, { t, starts, territories, rings, none });
  }

  start(run) { return this.starts[run]; }
  label(run) { return this.territories[run]; }
  stop(run, ring) {
    return run + 1 < this.rings[ring + 1] ? this.starts[run + 1] : this.t.count[ring];
  }

  /** The run holding position `pos` of `ring`. */
  find(ring, pos) {
    let lo = this.rings[ring], hi = this.rings[ring + 1] - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (this.start(mid) <= pos) lo = mid; else hi = mid - 1;
    }
    return lo;
  }

  /** The territory at a point (degrees), or `none`. */
  territoryAt(latDeg, lonDeg) {
    const { ring, pos } = cellOf(latDeg * D2R, lonDeg * D2R, this.t.n);
    return this.label(this.find(ring, pos));
  }

  /** Map territory -> cells with data held by [ring, low, high) ranges (Runs.overlaps). */
  cellsByTerritory(ranges, into = new Map()) {
    for (const [ring, low, high] of ranges) {
      for (let run = this.find(ring, low); run < this.rings[ring + 1]; run++) {
        const start = this.start(run);
        if (start >= high) break;
        const held = Math.min(high, this.stop(run, ring)) - Math.max(low, start);
        const label = this.label(run);
        if (held > 0 && label !== this.none) into.set(label, (into.get(label) || 0) + held);
      }
    }
    return into;
  }

  /** (t,) each territory's cells with data. */
  territoryCells(count) {
    const cells = new Float64Array(count);
    for (let ring = 1; ring < 4 * this.t.n; ring++) {
      for (let run = this.rings[ring]; run < this.rings[ring + 1]; run++) {
        const label = this.label(run);
        if (label !== this.none) cells[label] += this.stop(run, ring) - this.start(run);
      }
    }
    return cells;
  }
}
