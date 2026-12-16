// Territory fields in the browser: load a field's bundle (territory.web), query it, and draw it.
//
//   import { Field, fieldLayer } from "./lib/territory.js";
//   const field = await Field.load("data", { onProgress });
//   field.territoryAt(lat, lon); field.regionCells(rings); field.diskCells(lat, lon, km);
//   await field.twins(field.regionCells(rings), { layers: ["space", "ground", "climate"] });
//   map.addLayer(fieldLayer(field));
//
// Each query mirrors the Python one named beside it, tested to agree by
// tests/territory/test_web.py.

export { Field } from "./field.js";
export { fieldLayer } from "./layer.js";
export * as healpix from "./healpix.js";
export * as places from "./places.js";
