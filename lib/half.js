// float16 as the browser keeps the mixed features (territory.web's Bundle.features: numpy's
// float16): a float64 rounded to the nearest float16 (ties to even), stored as its 16 bits, and
// a table from bits back to the value.

/** The float16 bits nearest a float64 (ties to even), as numpy's float64 -> float16. */
export function halfBits(x) {
  if (Number.isNaN(x)) return 0x7e00;
  const sign = x < 0 || Object.is(x, -0) ? 0x8000 : 0;
  const a = Math.abs(x);
  if (a >= 65520) return sign | 0x7c00;  // past the largest float16 (65504) by half a step
  if (a < 2 ** -14) return sign | roundEven(a / 2 ** -24);  // subnormal: steps of 2^-24
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e -= 1;
  if (2 ** (e + 1) <= a) e += 1;
  let m = roundEven((a / 2 ** e - 1) * 1024);
  if (m === 1024) { m = 0; e += 1; }
  if (e > 15) return sign | 0x7c00;
  return sign | ((e + 15) << 10) | m;
}

function roundEven(y) {
  const f = Math.floor(y), d = y - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/** Every float16's value by its bits (65,536 entries). */
export const HALF = (() => {
  const table = new Float32Array(65536);
  for (let bits = 0; bits < 65536; bits++) {
    const sign = bits & 0x8000 ? -1 : 1, e = (bits >> 10) & 0x1f, m = bits & 0x3ff;
    if (e === 0) table[bits] = sign * m * 2 ** -24;
    else if (e === 31) table[bits] = m ? NaN : sign * Infinity;
    else table[bits] = sign * (1 + m / 1024) * 2 ** (e - 15);
  }
  return table;
})();
