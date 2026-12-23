// How many natural places a drawing's twins were chosen from: those of half to twice the area of
// its place that hold none of its territories (lib/places.js `twins`: its candidates).

import { blockedOf, TWIN_RANGE } from "./lib/places.js";

/** The candidates' count for a search's place (`own` territories, `cells` with data) and the
 * drawing's territories `drawn`. */
export function candidateCount(places, own, drawn, cells) {
  const blocked = blockedOf(places, [...own, ...drawn]);
  const low = cells / TWIN_RANGE, high = TWIN_RANGE * cells;
  let count = 0;
  for (let v = 0; v < places.count; v++) {
    const size = places.cells(v);
    if (size >= low && size <= high && blocked[places.end[v]] === blocked[places.start[v]]) count++;
  }
  return count;
}
