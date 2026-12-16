// A field in the browser: a bundle (territory.web) loaded, its compressed codes mixed into the
// features the twins compare (float16, as Bundle.features), and its queries: a point's
// territory, a polygon's or disk's cells by territory, and twins. With cross-origin isolation
// (the page's COOP and COEP headers), the mixing and the twin search run on Web Workers sharing
// the arrays; otherwise in this thread, with the same results.

import { ringTable, Runs, polygonRanges, diskRanges } from "./healpix.js";
import { Places, twins as twinsOf, candidatesIn, joined } from "./places.js";
import { halfBits, HALF } from "./half.js";

const FORMAT = 2;  // territory.web.FORMAT
const TYPES = { uint8: Uint8Array, int8: Int8Array, uint16: Uint16Array, int32: Int32Array,
  uint32: Uint32Array, float32: Float32Array, float64: Float64Array };
const D2R = Math.PI / 180;
const CHUNKS_PER_WORKER = 8;  // slices of the places per worker, handed out as workers free up

export class Field {
  /** A field from a bundle's `bundle.json` and its files' decompressed buffers by name (plain or
   * shared); call `prepare` before `twins`. */
  constructor(meta, buffers) {
    if (meta.format !== FORMAT) throw new Error(`bundle format ${meta.format}, not ${FORMAT}`);
    this.meta = meta;
    this.count = meta.territories;
    this.arrays = Object.fromEntries(Object.entries(meta.files).map(
      ([name, file]) => [name, new TYPES[file.type](buffers[name])]));
    this.table = ringTable(meta.side);
    this.runs = new Runs(this.table, this.arrays.run_starts, this.arrays.run_territories, this.arrays.rings, meta.none);
    this.cells = shared(this.runs.territoryCells(this.count), buffers.shared);
    this.places = new Places(this.arrays.places, this.count, meta.places, this.cells);
    this.colours = rgba(this.arrays.colours, this.count);
    this.layers = Object.fromEntries(meta.layers.map((name) => [name, { name, d: mixWidth(this.arrays, name) }]));
    this.pool = null;
  }

  /** A bundle at `url` (a folder holding bundle.json), fetched, decompressed, and prepared;
   * `onProgress(received, total)` in compressed bytes. */
  static async load(url, { onProgress, workers = true } = {}) {
    const meta = await (await fetch(`${url}/bundle.json`)).json();
    const total = Object.values(meta.files).reduce((a, f) => a + f.bytes, 0);
    let received = 0;
    const tick = (bytes) => { received += bytes; onProgress?.(Math.min(received, total), total); };
    const share = workers && globalThis.crossOriginIsolated === true && typeof Worker !== "undefined";
    const buffers = Object.fromEntries(await Promise.all(Object.keys(meta.files).map(
      async (name) => [name, sharedBuffer(await fetchGzip(`${url}/${name}.bin.gz`, tick), share)])));
    buffers.shared = share;
    const field = new Field(meta, buffers);
    await field.prepare({ workers: share ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 4) - 1)) : 0 });
    return field;
  }

  /** Mix every layer's codes into its features (on `workers` workers, or in this thread), then
   * each layer's weight: one over the square root of its total area-weighted variance. */
  async prepare({ workers = 0 } = {}) {
    const isShared = typeof SharedArrayBuffer !== "undefined" && this.cells.buffer instanceof SharedArrayBuffer;
    for (const layer of Object.values(this.layers)) {
      const bytes = 2 * this.count * layer.d;
      layer.features = new Uint16Array(isShared ? new SharedArrayBuffer(bytes) : new ArrayBuffer(bytes));
    }
    if (workers > 0) {
      this.pool = new Pool(workers, new URL("./worker.js", import.meta.url));
      await this.pool.everyone({ op: "init", meta: this.meta, arrays: this.arrays, cells: this.cells,
        features: Object.fromEntries(Object.values(this.layers).map((l) => [l.name, l.features])) });
      const step = Math.ceil(this.count / (workers * 4));
      const jobs = [];
      for (const name of Object.keys(this.layers)) {
        for (let t0 = 0; t0 < this.count; t0 += step) jobs.push({ op: "mix", layer: name, t0, t1: Math.min(this.count, t0 + step) });
      }
      await this.pool.each(jobs);
    } else {
      for (const layer of Object.values(this.layers)) mixInto(this.arrays, layer.name, 0, this.count, layer.features);
    }
    for (const layer of Object.values(this.layers)) layer.weight = weightOf(layer, this.cells);
  }

  /** The territory at a point (degrees), or null where there is no data. */
  territoryAt(lat, lon) {
    const t = this.runs.territoryAt(lat, lon);
    return t === this.meta.none ? null : t;
  }

  /** A polygon's cells with data by territory (Map), its rings as [lon, lat] degrees. */
  regionCells(rings) {
    return this.runs.cellsByTerritory(polygonRanges(this.table, rings));
  }

  /** A disk's cells with data by territory (Map), its centre in degrees. */
  diskCells(lat, lon, radiusKm) {
    return this.runs.cellsByTerritory(diskRanges(this.table, lat * D2R, lon * D2R, radiusKm));
  }

  /** What the twins compare for `layers` (names of `meta.layers`). */
  compared(layers) {
    return { cells: this.cells, centres: this.arrays.centres, cellKm2: this.meta.cell_km2,
      layers: layers.map((name) => this.layers[name]) };
  }

  /** A drawing's twins (territory.places.twins): `query` a Map territory -> its cells inside
   * (`regionCells`), `layers` compared. On the workers when there are any; `slices` > 1 splits
   * the search in this thread the same way (a check). */
  async twins(query, { layers = ["space", "ground"], keep, slices = 0 } = {}) {
    const data = this.compared(layers);
    let search = null;
    if (this.pool) search = (target, blocked, low, high) => this.searchOnWorkers(layers, target, blocked, low, high);
    else if (slices > 1) search = async (target, blocked, low, high) => joined(sliceRanges(this.places.count, slices).map(
      ([p0, p1]) => candidatesIn(this.places, data, target, blocked, low, high, p0, p1)));
    return twinsOf(this.places, data, query, { keep, search });
  }

  async searchOnWorkers(layers, target, blocked, low, high) {
    const sharedBlocked = new Int32Array(new SharedArrayBuffer(4 * blocked.length));
    sharedBlocked.set(blocked);
    const specs = layers.map((name) => ({ name, d: this.layers[name].d, weight: this.layers[name].weight }));
    const jobs = sliceRanges(this.places.count, this.pool.size * CHUNKS_PER_WORKER).map(([p0, p1]) => (
      { op: "search", layers: specs, target, blocked: sharedBlocked, low, high, p0, p1 }));
    return joined(await this.pool.each(jobs));
  }
}

/** Features of territories t0 to t1 of a layer into `out` (float16 bits): its codes (int8 times
 * their scales; for a layer, the satellite codes standardized, then its residual codes) times
 * its mixing matrix, summed input by input (as Bundle.features). */
export function mixInto(arrays, layer, t0, t1, out) {
  const space = arrays.space, spaceScale = arrays.space_scale, c = spaceScale.length;
  const own = layer === "space" ? null : arrays[layer];
  const ownScale = own ? arrays[`${layer}_scale`] : null, w = own ? ownScale.length : 0;
  const standard = own ? arrays[`${layer}_standard`] : null;
  const mix = arrays[`${layer}_mix`], inputs = c + w, k = mix.length / inputs;
  const x = new Float64Array(inputs), total = new Float64Array(k);
  for (let t = t0; t < t1; t++) {
    for (let i = 0; i < c; i++) {
      const v = space[t * c + i] * spaceScale[i];
      x[i] = own ? (v - standard[i]) / standard[c + i] : v;
    }
    for (let j = 0; j < w; j++) x[c + j] = own[t * w + j] * ownScale[j];
    total.fill(0);
    for (let i = 0; i < inputs; i++) {
      const xi = x[i], row = i * k;
      for (let j = 0; j < k; j++) total[j] += xi * mix[row + j];
    }
    for (let j = 0; j < k; j++) out[t * k + j] = halfBits(total[j]);
  }
}

function mixWidth(arrays, layer) {
  const inputs = arrays.space_scale.length + (layer === "space" ? 0 : arrays[`${layer}_scale`].length);
  return arrays[`${layer}_mix`].length / inputs;
}

/** One over the square root of a layer's total area-weighted variance. */
function weightOf(layer, cells) {
  let total = 0;
  for (const c of cells) total += c;
  const mean = new Float64Array(layer.d), square = new Float64Array(layer.d);
  for (let t = 0; t < cells.length; t++) {
    const w = cells[t] / total;
    for (let j = 0, o = t * layer.d; j < layer.d; j++) { const x = HALF[layer.features[o + j]]; mean[j] += w * x; square[j] += w * x * x; }
  }
  let variance = 0;
  for (let j = 0; j < layer.d; j++) variance += square[j] - mean[j] * mean[j];
  return 1 / Math.sqrt(variance);
}

function sliceRanges(count, slices) {
  const step = Math.ceil(count / slices), out = [];
  for (let p0 = 0; p0 < count; p0 += step) out.push([p0, Math.min(count, p0 + step)]);
  return out;
}

/** Workers running worker.js: `everyone` sends one message to each; `each` hands jobs out as
 * workers free up and returns their answers in the jobs' order. */
class Pool {
  constructor(size, url) {
    this.size = size;
    this.workers = Array.from({ length: size }, () => new Worker(url, { type: "module" }));
  }

  ask(worker, message) {
    return new Promise((resolve, reject) => {
      worker.onmessage = ({ data }) => (data.error ? reject(new Error(data.error)) : resolve(data.result));
      worker.onerror = (e) => reject(e);
      worker.postMessage(message);
    });
  }

  everyone(message) { return Promise.all(this.workers.map((w) => this.ask(w, message))); }

  async each(jobs) {
    const answers = new Array(jobs.length);
    let next = 0;
    await Promise.all(this.workers.map(async (worker) => {
      while (next < jobs.length) {
        const i = next++;
        answers[i] = await this.ask(worker, jobs[i]);
      }
    }));
    return answers;
  }
}

function sharedBuffer(buffer, share) {
  if (!share) return buffer;
  const out = new SharedArrayBuffer(buffer.byteLength);
  new Uint8Array(out).set(new Uint8Array(buffer));
  return out;
}

function shared(array, share) {
  if (!share) return array;
  const out = new array.constructor(new SharedArrayBuffer(array.byteLength));
  out.set(array);
  return out;
}

function rgba(rgb, count) {
  const out = new Uint8Array(4 * count);
  for (let t = 0; t < count; t++) {
    out.set(rgb.subarray(3 * t, 3 * t + 3), 4 * t);
    out[4 * t + 3] = 255;
  }
  return out;
}

async function fetchGzip(url, onBytes) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const reader = response.body.getReader();
  const chunks = [];
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    onBytes(value.length);
  }
  const blob = new Blob(chunks);
  const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  if (head[0] === 0x1f && head[1] === 0x8b) {  // still gzip (the server did not decode it)
    return new Response(blob.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  }
  return blob.arrayBuffer();
}
