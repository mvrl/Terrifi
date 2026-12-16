// A Web Worker of a Field (field.js): it receives the field's shared arrays once ("init"), then
// mixes slices of territories into the shared features ("mix") and searches slices of the
// places for twins ("search"), with the same functions as the main thread.

import { mixInto } from "./field.js";
import { Places, candidatesIn } from "./places.js";

let state = null;

self.onmessage = ({ data: message }) => {
  try {
    const { result, transfer } = handle(message);
    self.postMessage({ result }, transfer);
  } catch (error) {
    self.postMessage({ error: String((error && error.stack) || error) });
  }
};

function handle(message) {
  if (message.op === "init") {
    const { meta, arrays, cells, features } = message;
    state = { meta, arrays, cells, features, places: new Places(arrays.places, meta.territories, meta.places, cells) };
    return { result: true, transfer: [] };
  }
  if (message.op === "mix") {
    mixInto(state.arrays, message.layer, message.t0, message.t1, state.features[message.layer]);
    return { result: true, transfer: [] };
  }
  if (message.op === "search") {
    const data = { cells: state.cells, centres: state.arrays.centres, cellKm2: state.meta.cell_km2,
      layers: message.layers.map(({ name, d, weight }) => ({ features: state.features[name], d, weight })) };
    const found = candidatesIn(state.places, data, message.target, message.blocked, message.low, message.high,
      message.p0, message.p1);
    return { result: found, transfer: [found.place.buffer, found.cells.buffer, found.distance.buffer, found.centre.buffer] };
  }
  throw new Error(`unknown op ${message.op}`);
}
