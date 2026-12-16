// The part of TerriFi's bundle that draws the field (build.sh): every cell's territory as packed
// runs and each territory's colour (its embedding's top 3 principal components as RGB), about
// 7.7 MB. Loaded once and shared by the maps (app.js, twins.js); the twins' codes and places are
// fetched only when a search needs them (twins.js, `Field.load`).

import { ringTable, Runs } from "./lib/healpix.js";

const FILES = ["run_starts", "run_territories", "rings", "colours"];
const TYPES = { uint8: Uint8Array, uint16: Uint16Array, uint32: Uint32Array };
let pending = null;

async function fetchGzip(url, onBytes) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  const reader = response.body.getReader();
  const stream = new ReadableStream({ async pull(controller) {
    const { done, value } = await reader.read();
    if (done) { controller.close(); return; }
    onBytes(value.length);
    controller.enqueue(value);
  } });
  return new Response(stream.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}

async function load(onProgress) {
  const meta = await (await fetch("data/bundle.json")).json();
  const total = FILES.reduce((sum, name) => sum + meta.files[name].bytes, 0);
  let received = 0;
  const tick = (bytes) => { received += bytes; onProgress?.(received / total); };
  const arrays = Object.fromEntries(await Promise.all(FILES.map(async (name) =>
    [name, new TYPES[meta.files[name].type](await fetchGzip(`data/${name}.bin.gz`, tick))])));
  const count = meta.territories;
  const colours = new Uint8Array(4 * count);
  for (let t = 0; t < count; t++) {
    colours.set(arrays.colours.subarray(3 * t, 3 * t + 3), 4 * t);
    colours[4 * t + 3] = 255;
  }
  const runs = new Runs(ringTable(meta.side), arrays.run_starts, arrays.run_territories, arrays.rings, meta.none);
  return { meta, count, runs, colours, rgb: arrays.colours };
}

/** The field's drawing data, fetched on the first call; `onProgress(0-1)` follows that fetch. */
export function lightField(onProgress) {
  pending ??= load(onProgress);
  return pending;
}
