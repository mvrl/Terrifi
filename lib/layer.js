// A field drawn by the GPU as a MapLibre layer, every pixel from the runs themselves: pixel ->
// Web Mercator -> HEALPix cell (ang2pix_ring, as healpix.js's cellOf) -> the run holding it (a
// search along its ring) -> territory -> its colour (the field's colouring, mode 0) or its state
// set by the app (mode 1: per territory kind, a place index for outlines, and a shade).

const RUNS_WIDTH = 4096;
const TABLE_WIDTH = 1024;

const VERTEX = `#version 300 es
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FRAGMENT = `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D u_starts;
uniform usampler2D u_territories;
uniform usampler2D u_rings;
uniform sampler2D u_colours;
uniform sampler2D u_state;
uniform vec2 u_origin, u_axisX, u_axisY, u_viewport;
uniform int u_n, u_mode, u_selected;
uniform float u_opacity, u_borders;
out vec4 colour;
const float PI = 3.14159265358979;
const uint NONE = NONE_U;

uint at(usampler2D t, int i, int width) { return texelFetch(t, ivec2(i % width, i / width), 0).r; }
vec4 of(sampler2D t, int id) { return texelFetch(t, ivec2(id % ${TABLE_WIDTH}, id / ${TABLE_WIDTH}), 0); }

// the territory at a Web Mercator point (x, y in [0, 1]), -1 off the map
int territory(vec2 m) {
  if (m.y <= 0.0 || m.y >= 1.0) return -1;
  float psi = PI * (1.0 - 2.0 * m.y);
  float z = tanh(psi);  // sin(latitude)
  float za = abs(z);
  float tt = 4.0 * fract(m.x + 0.5);  // longitude in [0, 2pi) over pi/2
  float n = float(u_n);
  int ring, pos;
  if (za <= 2.0 / 3.0) {
    float a = n * (0.5 + tt), b = n * z * 0.75;
    int jp = int(floor(a - b)), jm = int(floor(a + b));
    int ir = u_n + 1 + jp - jm;
    int s = jp + jm - u_n + 2 - (ir & 1);
    int ip = s >= 0 ? s / 2 : -((1 - s) / 2);
    int four = 4 * u_n;
    ring = ir + u_n - 1;
    pos = ((ip % four) + four) % four;
  } else {
    float tp = fract(tt);
    float rest = 2.0 / (exp(2.0 * abs(psi)) + 1.0);  // 1 - |z|, exact near the poles
    float root = n * sqrt(3.0 * rest);
    int ir = clamp(int(floor(tp * root)) + int(floor((1.0 - tp) * root)) + 1, 1, u_n);
    ring = z > 0.0 ? ir : 4 * u_n - ir;
    pos = int(floor(tt * float(ir))) % (4 * ir);
  }
  int lo = int(at(u_rings, ring, ${TABLE_WIDTH}));
  int hi = int(at(u_rings, ring + 1, ${TABLE_WIDTH})) - 1;
  for (int k = 0; k < 16; k++) {
    if (lo >= hi) break;
    int mid = (lo + hi + 1) >> 1;
    if (int(at(u_starts, mid, ${RUNS_WIDTH})) <= pos) lo = mid; else hi = mid - 1;
  }
  uint label = at(u_territories, lo, ${RUNS_WIDTH});
  return label == NONE ? -2 : int(label);  // -2: a cell without data
}

int twinOf(vec4 state) { return int(state.g * 65280.0 + state.b * 255.0 + 0.5); }

// whether a twin's pixel lies within 1.5 pixels of its outline (the twins of 4 pixels around)
bool outline(vec2 f, int twin) {
  vec2 step = 1.5 / u_viewport;
  for (int k = 0; k < 4; k++) {
    vec2 d = k == 0 ? vec2(step.x, 0.0) : k == 1 ? vec2(-step.x, 0.0) : k == 2 ? vec2(0.0, step.y) : vec2(0.0, -step.y);
    int other = territory(u_origin + u_axisX * (f.x + d.x) + u_axisY * (f.y + d.y));
    int near = other >= 0 ? twinOf(of(u_state, other)) : 0;
    if (near != twin) return true;
  }
  return false;
}

void main() {
  vec2 f = vec2(gl_FragCoord.x / u_viewport.x, 1.0 - gl_FragCoord.y / u_viewport.y);
  int id = territory(u_origin + u_axisX * f.x + u_axisY * f.y);
  bool land = id >= 0;
  float border = fwidth(float(id));
  if (u_mode == 0) {  // the field's colouring
    vec3 c = land ? of(u_colours, id).rgb : vec3(0.0);
    if (border > 0.0) c *= 1.0 - 0.45 * u_borders;
    float a = land ? u_opacity : 0.0;
    colour = vec4(c * a, a);
    return;
  }
  vec4 state = land ? of(u_state, id) : vec4(0.0);
  int kind = int(state.r * 255.0 + 0.5);  // 0 other, 1 lookalike, 2 twin, 3 the query's own place
  int twin = twinOf(state);
  vec4 c = vec4(0.0, 0.0, 0.0, 0.5);
  if (kind == 1) c = vec4(0.0, 0.0, 0.0, 0.3);
  if (kind >= 2) {
    vec3 base = kind == 3 ? vec3(0.3, 0.85, 1.0) : mix(vec3(1.0, 0.45, 0.12), vec3(1.0, 0.9, 0.3), state.a);
    float fill = twin == u_selected ? 0.3 : 0.14;
    c = outline(f, twin) ? vec4(base, 1.0) : vec4(base * fill, fill);
  }
  colour = c;
}`;

function texture(gl, unit, internal, format, type, width, data) {
  const height = Math.ceil(data.length / (internal === gl.RGBA8 ? 4 * width : width));
  const size = (internal === gl.RGBA8 ? 4 : 1) * width * height;
  const padded = new data.constructor(size);
  padded.set(data);
  const t = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, padded);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
  for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
  return { t, width, height };
}

function compile(gl, type, source) {
  const s = gl.createShader(type);
  gl.shaderSource(s, source);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

/** A MapLibre custom layer drawing a `Field`. `setState` takes 4 bytes a territory: its kind
 * (0 dimmed, 1 lightly dimmed, 2 a place, 3 the drawn place), its place's index (high, low byte;
 * outlines where it changes), and a shade (0-255); `set({ mode, opacity, selected, visible })`. */
export function fieldLayer(field, { onError } = {}) {
  let map, gl, program, vao, uniforms, textures, stateBytes = null;
  const settings = { mode: 0, opacity: 0.6, selected: 0, visible: true };
  const layer = {
    id: "field",
    type: "custom",
    renderingMode: "2d",
    onAdd(m, context) {
      map = m;
      gl = context;
      if (typeof WebGL2RenderingContext === "undefined" || !(gl instanceof WebGL2RenderingContext)) {
        onError?.("This page needs WebGL 2.");
        return;
      }
      const source = FRAGMENT.replace("NONE_U", `${field.meta.none}u`);
      program = gl.createProgram();
      gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
      gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, source));
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
      vao = gl.createVertexArray();
      uniforms = {};
      for (const name of ["u_starts", "u_territories", "u_rings", "u_colours", "u_state", "u_origin", "u_axisX", "u_axisY",
        "u_viewport", "u_n", "u_mode", "u_selected", "u_opacity", "u_borders"]) {
        uniforms[name] = gl.getUniformLocation(program, name);
      }
      if (field.runs.starts.length > RUNS_WIDTH * gl.getParameter(gl.MAX_TEXTURE_SIZE)) {
        onError?.("This GPU's textures are too small for the field.");
      }
      textures = {
        starts: texture(gl, 0, gl.R16UI, gl.RED_INTEGER, gl.UNSIGNED_SHORT, RUNS_WIDTH, field.runs.starts),
        territories: texture(gl, 1, gl.R32UI, gl.RED_INTEGER, gl.UNSIGNED_INT, RUNS_WIDTH, field.runs.territories),
        rings: texture(gl, 2, gl.R32UI, gl.RED_INTEGER, gl.UNSIGNED_INT, TABLE_WIDTH, field.runs.rings),
        colours: texture(gl, 3, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, TABLE_WIDTH, field.colours),
        state: texture(gl, 4, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, TABLE_WIDTH, new Uint8Array(4 * field.count)),
      };
    },
    render(context) {
      if (!program || !settings.visible) return;
      if (stateBytes) {
        gl.activeTexture(gl.TEXTURE4);
        gl.bindTexture(gl.TEXTURE_2D, textures.state.t);
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
        const { width, height } = textures.state;
        const padded = new Uint8Array(4 * width * height);
        padded.set(stateBytes);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, padded);
        stateBytes = null;
      }
      const canvas = map.getCanvas();
      const w = canvas.clientWidth, h = canvas.clientHeight;
      const merc = (x, y) => maplibregl.MercatorCoordinate.fromLngLat(map.unproject([x, y]));
      const o = merc(0, 0), ax = merc(w, 0), ay = merc(0, h);
      gl.useProgram(program);
      gl.bindVertexArray(vao);
      ["starts", "territories", "rings", "colours", "state"].forEach((name, unit) => {
        gl.activeTexture(gl.TEXTURE0 + unit);
        gl.bindTexture(gl.TEXTURE_2D, textures[name].t);
        gl.uniform1i(uniforms[`u_${name}`], unit);
      });
      gl.uniform2f(uniforms.u_origin, o.x, o.y);
      gl.uniform2f(uniforms.u_axisX, ax.x - o.x, ax.y - o.y);
      gl.uniform2f(uniforms.u_axisY, ay.x - o.x, ay.y - o.y);
      gl.uniform2f(uniforms.u_viewport, gl.drawingBufferWidth, gl.drawingBufferHeight);
      gl.uniform1i(uniforms.u_n, field.meta.side);
      gl.uniform1i(uniforms.u_mode, settings.mode);
      gl.uniform1i(uniforms.u_selected, settings.selected);
      gl.uniform1f(uniforms.u_opacity, settings.opacity);
      gl.uniform1f(uniforms.u_borders, Math.max(0, Math.min(1, (map.getZoom() - 5.5) / 2)));
      gl.disable(gl.DEPTH_TEST);
      gl.disable(gl.STENCIL_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.bindVertexArray(null);
    },
    setState(bytes) { stateBytes = bytes; map?.triggerRepaint(); },
    set(changes) { Object.assign(settings, changes); map?.triggerRepaint(); },
    settings,
  };
  return layer;
}
