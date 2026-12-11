"use strict";
// Every token on one WebGL map. The coordinates are a PCA (or UMAP) of the model's real
// embedding matrix, computed and cached by the server from the file itself; nothing here
// is sampled, interpolated or invented. Raw WebGL, no libraries, works offline.

const KIND_NAMES = ["word", "subword", "number", "whitespace", "special", "byte"];
const KIND_COLORS = [[124, 196, 255], [150, 160, 182], [255, 211, 110], [111, 224, 176], [255, 122, 122], [196, 155, 255]];
const NORM_STOPS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
const CHUNK = 65536;
const M = {
  models: [], umap: false, stats: "", entry: null, key: null, meta: null, n: 0, loaded: 0, labelsDone: false,
  pos: null, norm: null, kind: null, texts: null, colors: null, grid: null,
  view: {cx: 0, cy: 0, zoom: 1}, hover: -1, selected: -1, neighbors: [], matches: null, matchQuery: null,
  mode: "map", gl: null, glok: true, pointer: null, version: 0, tokenVersion: 0, frame: 0, anim: null,
  lastDrawMs: 0
};

function mapActive() { return M.n > 0 && M.loaded === M.n && M.labelsDone; }
function mapView() { return M.mode === "map"; }
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

const apiBinary = (action, data) => MC.apiBinary(action, data);

function shown(text) {
  if (text === "") return "∅";
  return text.replaceAll("\n", "↵").replaceAll("\t", "⇥").replace(/^ /, "␣");
}

function modelNote(text, mode = "") {
  $("model-note").textContent = text;
  $("model-note").className = "model-note " + mode;
}

// ---------------------------------------------------------------- model list
// The list itself (scan results for the PC and the ssh machine, add by hand, Browse) is the
// shared picker in models.js; this page opens the chosen entry as a map.
function onEntries(entries, info) {
  M.models = entries;
  M.umap = info.umap;
  const umapOption = $("map-method").querySelector('option[value="umap"]');
  umapOption.disabled = !info.umap;
  umapOption.textContent = info.umap ? "UMAP (on top of PCA)" : "UMAP (not installed)";
  const blocked = entries.filter(m => !m.readable && m.kind !== "llama-remote");
  const note = entries.length + " models listed" + (blocked.length ? ", " + blocked.length + " can't be mapped (the reason is shown in the list)" : "") + ".";
  if (!M.entry) modelNote(entries.length ? note : "No models yet: the scan is running, or add a path in the Model list.", entries.length ? "" : "warn");
}

function matchEntry(source) {
  if (!source) return null;
  const clean = source.replace(/[\\/]+$/, "");
  return M.models.find(m => m.readable && m.kind !== "loaded" && (m.path === clean || m.path.endsWith("/" + clean) || m.label === clean))
    || M.models.find(m => m.readable && clean.endsWith(m.path));
}

async function initMaps(source) {
  if (!glInit()) return;
  setView("map");
  ModelPicker.onEntries = onEntries;
  try {
    await ModelPicker.init({mode: "map", onPick: entry => openModel(entry.id), current: () => M.entry ? M.entry.label : ""});
    const traceHandled = window.maybeAutoOpenTraceMap ? await window.maybeAutoOpenTraceMap() : false;
    if (!traceHandled) {
      const entry = matchEntry(source);
      if (entry) {
        ModelPicker.currentId = entry.id;
        ModelPicker.label(entry.label);
        await openModel(entry.id);
      } else {
        notice(M.models.some(m => m.readable) ? "Open the Model list (top right) and pick a model to map every token"
          : "No readable models yet. Open the Model list: it scans this PC and the ssh machine, and you can add a path.");
        ModelPicker.open();
      }
    }
  } catch (error) {
    notice(error.message, "error");
  }
}

// ---------------------------------------------------------------- loading
function progress(fraction, text) {
  $("map-progress").hidden = fraction === null;
  if (fraction !== null) {
    $("map-progress-fill").style.width = (Math.max(0, Math.min(1, fraction)) * 100).toFixed(1) + "%";
    $("map-progress-text").textContent = text;
  }
}

async function openModel(id) {
  const entry = M.models.find(m => m.id === id);
  if (!entry) return;
  if (!entry.readable) { modelNote(entry.reason, "error"); return; }
  const version = ++M.version;
  M.entry = entry;
  ModelPicker.currentId = entry.id;
  ModelPicker.label(entry.label);
  Object.assign(M, {key: null, meta: null, n: 0, stats: "", loaded: 0, labelsDone: false, hover: -1, selected: -1,
                    neighbors: [], matches: null, matchQuery: null, grid: null});
  $("results").replaceChildren();
  $("neighbors").replaceChildren();
  $("token-name").textContent = "Select a token";
  $("token-meta").textContent = "";
  $("vector-overview").hidden = true;
  $("map-token-note").hidden = true;
  state.selected = null;
  state.original = $("vector").value = "";
  controls();
  modelNote(entry.detail || entry.path);
  setView("map");
  const method = $("map-method").value;
  const started = performance.now();
  try {
    let status = await api("map/open", {model: id, method});
    while (status.state !== "ready") {
      if (status.state === "error") throw new Error(status.error);
      progress(status.progress, "Projecting " + entry.label + (entry.source && entry.source !== "PC" ? " on " + entry.source + " (over ssh)" : "") + " · " + Math.round(status.progress * 100) + "% · "
        + Math.round((performance.now() - started) / 1000) + "s (reads only the embedding matrix; cached afterwards)");
      notice("Projecting the embedding matrix", "busy");
      await sleep(400);
      if (version !== M.version) return;
      status = await api("map/status", {key: status.key});
    }
    if (version !== M.version) return;
    M.key = status.key;
    M.meta = status;
    allocate(status.rows, status.bounds);
    for (let offset = 0; offset < M.n; offset += CHUNK) {
      const buffer = await apiBinary("map/chunk", {key: M.key, offset, limit: CHUNK});
      if (version !== M.version) return;
      ingest(offset, buffer);
      progress(M.loaded / M.n, "Loading points · " + M.loaded.toLocaleString() + " / " + M.n.toLocaleString());
      requestDraw();
    }
    buildGrid();
    const texts = new Array(M.n);
    for (let offset = 0; offset < M.n; offset += CHUNK) {
      const page = await api("map/labels", {key: M.key, offset, limit: CHUNK});
      if (version !== M.version) return;
      for (let i = 0; i < page.texts.length; i++) texts[page.offset + i] = page.texts[i];
      progress(Math.min(1, (offset + CHUNK) / M.n), "Loading token text · " + Math.min(M.n, offset + CHUNK).toLocaleString());
    }
    M.texts = texts;
    M.labelsDone = true;
    progress(null);
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    const how = status.method.toUpperCase() + (status.cached ? " · cached" : " · projected in " + status.seconds + "s");
    M.stats = $("stats").textContent = M.n.toLocaleString() + " tokens · " + status.dim.toLocaleString() + " dims · " + how
      + " · variance on axes " + status.explained.map(v => (v * 100).toFixed(2) + "%").join(" / ");
    notice("Showing all " + M.n.toLocaleString() + " tokens of " + entry.label + " (" + seconds + "s)");
    legend();
    controls();
    mapVocab(0);
    const wanted = linkedToken();
    if (wanted !== null && wanted < M.n) selectMapToken(wanted, {center: true});
    if (window.onMapReadyForTrace) window.onMapReadyForTrace(entry);
  } catch (error) {
    progress(null);
    if (version === M.version) notice(error.message, "error");
  }
}

function allocate(n, bounds) {
  M.n = n;
  M.loaded = 0;
  M.pos = new Float32Array(n * 2);
  M.norm = new Float32Array(n);
  M.kind = new Uint8Array(n);
  M.colors = new Uint8Array(n * 4);
  const [x0, y0, x1, y1] = bounds;
  M.mid = [(x0 + x1) / 2, (y0 + y1) / 2];
  // bounds are the 0.5–99.5 percentiles; leave room so the outermost clusters stay in view
  M.half = Math.max(x1 - x0, y1 - y0, 1e-9) / 2 * 1.2;
  M.view = {cx: 0, cy: 0, zoom: 1};
  const gl = M.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, M.posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, M.pos.byteLength, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, M.colorBuf);
  gl.bufferData(gl.ARRAY_BUFFER, M.colors.byteLength, gl.STATIC_DRAW);
  $("empty").hidden = true;
}

function ingest(offset, buffer) {
  const count = buffer.byteLength / 13;
  const xs = new Float32Array(buffer, 0, count), ys = new Float32Array(buffer, count * 4, count);
  const norms = new Float32Array(buffer, count * 8, count), kinds = new Uint8Array(buffer, count * 12, count);
  for (let i = 0; i < count; i++) {
    const j = offset + i;
    M.pos[2 * j] = (xs[i] - M.mid[0]) / M.half;
    M.pos[2 * j + 1] = (ys[i] - M.mid[1]) / M.half;
    M.norm[j] = norms[i];
    M.kind[j] = kinds[i];
  }
  M.loaded = offset + count;
  colorRange(offset, M.loaded);
  const gl = M.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, M.posBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, offset * 8, M.pos.subarray(offset * 2, M.loaded * 2));
  gl.bindBuffer(gl.ARRAY_BUFFER, M.colorBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, offset * 4, M.colors.subarray(offset * 4, M.loaded * 4));
}

// ---------------------------------------------------------------- colour
function normT(value) {
  const [lo, hi] = M.meta ? M.meta.normRange : [0, 1];
  return Math.max(0, Math.min(1, (value - lo) / Math.max(hi - lo, 1e-12)));
}

function gradient(t) {
  const s = t * (NORM_STOPS.length - 1), i = Math.min(NORM_STOPS.length - 2, Math.floor(s)), f = s - i;
  return NORM_STOPS[i].map((c, k) => Math.round(c + (NORM_STOPS[i + 1][k] - c) * f));
}

function colorRange(start, stop) {
  const mode = $("map-color").value;
  const dim = window.traceDimActive && window.traceDimActive();
  for (let j = start; j < stop; j++) {
    const rgb = mode === "kind" ? KIND_COLORS[M.kind[j]] || KIND_COLORS[1]
      : mode === "norm" ? gradient(normT(M.norm[j])) : [124, 196, 255];
    M.colors[4 * j] = rgb[0]; M.colors[4 * j + 1] = rgb[1]; M.colors[4 * j + 2] = rgb[2];
    M.colors[4 * j + 3] = dim ? 24 : (mode === "none" ? 120 : 170);
  }
}

function recolor() {
  if (!M.n) return;
  colorRange(0, M.loaded);
  const gl = M.gl;
  gl.bindBuffer(gl.ARRAY_BUFFER, M.colorBuf);
  gl.bufferSubData(gl.ARRAY_BUFFER, 0, M.colors.subarray(0, M.loaded * 4));
  legend();
  requestDraw();
}

function legend() {
  const box = $("map-legend");
  box.hidden = !M.n;
  const mode = $("map-color").value;
  if (mode === "kind") {
    const counts = new Array(KIND_NAMES.length).fill(0);
    for (let j = 0; j < M.loaded; j++) counts[M.kind[j]]++;
    box.replaceChildren(...KIND_NAMES.map((name, k) => {
      const item = document.createElement("span");
      const swatch = document.createElement("i");
      swatch.style.background = "rgb(" + KIND_COLORS[k].join(",") + ")";
      item.append(swatch, name + " " + counts[k].toLocaleString());
      return item;
    }));
  } else if (mode === "norm") {
    const [lo, hi] = M.meta.normRange;
    const bar = document.createElement("span");
    bar.className = "norm-bar";
    bar.style.background = "linear-gradient(90deg," + NORM_STOPS.map(c => "rgb(" + c.join(",") + ")").join(",") + ")";
    box.replaceChildren("norm " + lo.toFixed(3), bar, hi.toFixed(3));
  } else {
    box.replaceChildren();
    box.hidden = true;
  }
}

// ---------------------------------------------------------------- WebGL
function glInit() {
  const canvas = $("map-canvas");
  const gl = canvas.getContext("webgl", {antialias: false, alpha: false, preserveDrawingBuffer: true});
  if (!gl) {
    M.glok = false;
    notice("This browser has no WebGL, so the all-token map is unavailable. The neighbourhood view still works.", "error");
    setView("local");
    return false;
  }
  const vs = `attribute vec2 a_pos; attribute vec4 a_color; uniform vec2 u_scale; uniform vec2 u_offset;
    uniform float u_size; varying vec4 v_color;
    void main() { gl_Position = vec4(a_pos * u_scale + u_offset, 0.0, 1.0); gl_PointSize = u_size; v_color = a_color; }`;
  const fs = `precision mediump float; varying vec4 v_color;
    void main() { vec2 c = gl_PointCoord - 0.5; if (dot(c, c) > 0.25) discard; gl_FragColor = v_color; }`;
  const compile = (type, source) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    return shader;
  };
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(program);
  gl.useProgram(program);
  M.gl = gl;
  M.loc = {
    pos: gl.getAttribLocation(program, "a_pos"), color: gl.getAttribLocation(program, "a_color"),
    scale: gl.getUniformLocation(program, "u_scale"), offset: gl.getUniformLocation(program, "u_offset"),
    size: gl.getUniformLocation(program, "u_size")
  };
  M.posBuf = gl.createBuffer();
  M.colorBuf = gl.createBuffer();
  M.hiBuf = gl.createBuffer();
  M.markBuf = gl.createBuffer();
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  new ResizeObserver(requestDraw).observe(canvas);
  return true;
}

function scales() {
  const canvas = $("map-canvas");
  const w = Math.max(1, canvas.clientWidth), h = Math.max(1, canvas.clientHeight);
  const s = 0.9 * Math.min(w, h);
  return {w, h, sx: s / w, sy: s / h};
}

function toData(px, py) {
  const {w, h, sx, sy} = scales();
  const v = M.view;
  return [((px / w) * 2 - 1) / (sx * v.zoom) + v.cx, (1 - (py / h) * 2) / (sy * v.zoom) + v.cy];
}

function toScreen(j) {
  const {w, h, sx, sy} = scales();
  const v = M.view;
  return [((M.pos[2 * j] - v.cx) * sx * v.zoom + 1) / 2 * w, (1 - (M.pos[2 * j + 1] - v.cy) * sy * v.zoom) / 2 * h];
}

function requestDraw() {
  if (M.frame) return;
  M.frame = requestAnimationFrame(() => { M.frame = 0; mapDraw(); });
}

function drawMarks(points, rgba, size) {
  if (!points.length) return;
  const gl = M.gl;
  const data = new Float32Array(points.length * 2);
  points.forEach((j, i) => { data[2 * i] = M.pos[2 * j]; data[2 * i + 1] = M.pos[2 * j + 1]; });
  gl.bindBuffer(gl.ARRAY_BUFFER, M.markBuf);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
  gl.vertexAttribPointer(M.loc.pos, 2, gl.FLOAT, false, 0, 0);
  gl.disableVertexAttribArray(M.loc.color);
  gl.vertexAttrib4f(M.loc.color, ...rgba);
  gl.uniform1f(M.loc.size, size);
  gl.drawArrays(gl.POINTS, 0, points.length);
}

function mapDraw() {
  if (!M.gl || !mapView()) return;
  const started = performance.now();
  const gl = M.gl, canvas = $("map-canvas");
  const dpr = window.devicePixelRatio || 1;
  const {sx, sy} = scales();
  const width = Math.round(canvas.clientWidth * dpr), height = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  gl.viewport(0, 0, width, height);
  gl.clearColor(15 / 255, 18 / 255, 24 / 255, 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  $("zoom").textContent = M.n ? Math.round(M.view.zoom * 100) + "%" : "";
  if (!M.loaded) return;
  const v = M.view;
  gl.uniform2f(M.loc.scale, sx * v.zoom, sy * v.zoom);
  gl.uniform2f(M.loc.offset, -v.cx * sx * v.zoom, -v.cy * sy * v.zoom);
  const size = Math.max(1.4, Math.min(9, 1.3 * Math.sqrt(v.zoom))) * dpr;
  gl.bindBuffer(gl.ARRAY_BUFFER, M.posBuf);
  gl.enableVertexAttribArray(M.loc.pos);
  gl.vertexAttribPointer(M.loc.pos, 2, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, M.colorBuf);
  gl.enableVertexAttribArray(M.loc.color);
  gl.vertexAttribPointer(M.loc.color, 4, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.uniform1f(M.loc.size, size);
  gl.drawArrays(gl.POINTS, 0, M.loaded);
  if (M.matches && M.matches.length) {
    gl.bindBuffer(gl.ARRAY_BUFFER, M.hiBuf);
    gl.vertexAttribPointer(M.loc.pos, 2, gl.FLOAT, false, 0, 0);
    gl.disableVertexAttribArray(M.loc.color);
    gl.vertexAttrib4f(M.loc.color, 1, 0.86, 0.35, 0.95);
    gl.uniform1f(M.loc.size, size + 2.5 * dpr);
    gl.drawArrays(gl.POINTS, 0, M.matches.length);
  }
  drawMarks(M.neighbors, [1, 0.62, 0.25, 1], size + 4 * dpr);
  if (M.selected >= 0) {
    drawMarks([M.selected], [1, 1, 1, 1], size + 9 * dpr);
    drawMarks([M.selected], [0.06, 0.07, 0.09, 1], size + 5 * dpr);
    drawMarks([M.selected], [1, 1, 1, 1], size + 2 * dpr);
  }
  if (M.hover >= 0) drawMarks([M.hover], [1, 1, 1, 0.9], size + 5 * dpr);
  M.lastDrawMs = performance.now() - started;
  if (window.drawTraceOverlay) window.drawTraceOverlay();
}

// ---------------------------------------------------------------- picking
function buildGrid() {
  const G = 512, lo = -1.6, span = 3.2;
  const cell = new Uint32Array(M.n);
  const counts = new Uint32Array(G * G + 1);
  for (let j = 0; j < M.n; j++) {
    const gx = Math.max(0, Math.min(G - 1, Math.floor((M.pos[2 * j] - lo) / span * G)));
    const gy = Math.max(0, Math.min(G - 1, Math.floor((M.pos[2 * j + 1] - lo) / span * G)));
    cell[j] = gy * G + gx;
    counts[cell[j] + 1]++;
  }
  for (let c = 1; c <= G * G; c++) counts[c] += counts[c - 1];
  const fill = counts.slice(0, G * G);
  const items = new Uint32Array(M.n);
  for (let j = 0; j < M.n; j++) items[fill[cell[j]]++] = j;
  M.grid = {G, lo, span, starts: counts, items};
}

function pick(px, py, radius = 10) {
  if (!M.grid) return -1;
  const {G, lo, span, starts, items} = M.grid;
  const [dx, dy] = toData(px, py);
  const {w, sx} = scales();
  const r = radius * 2 / (w * sx * M.view.zoom);
  const cx0 = Math.max(0, Math.floor((dx - r - lo) / span * G)), cx1 = Math.min(G - 1, Math.floor((dx + r - lo) / span * G));
  const cy0 = Math.max(0, Math.floor((dy - r - lo) / span * G)), cy1 = Math.min(G - 1, Math.floor((dy + r - lo) / span * G));
  if ((cx1 - cx0 + 1) * (cy1 - cy0 + 1) > 4096) return -1;
  let best = -1, bestD = r * r;
  for (let gy = cy0; gy <= cy1; gy++) {
    for (let gx = cx0; gx <= cx1; gx++) {
      const c = gy * G + gx;
      for (let k = starts[c]; k < starts[c + 1]; k++) {
        const j = items[k];
        const ex = M.pos[2 * j] - dx, ey = M.pos[2 * j + 1] - dy;
        const d = ex * ex + ey * ey;
        if (d <= bestD) { bestD = d; best = j; }
      }
    }
  }
  return best;
}

function tip(j, px, py) {
  const box = $("map-tip");
  if (j < 0) { box.hidden = true; return; }
  const text = M.texts ? JSON.stringify(M.texts[j]) : "";
  box.textContent = "#" + j + "  " + text + "  · " + KIND_NAMES[M.kind[j]] + " · norm " + M.norm[j].toFixed(3);
  box.style.left = Math.min(px + 14, $("map-canvas").clientWidth - 260) + "px";
  box.style.top = (py + 14) + "px";
  box.hidden = false;
}

// ---------------------------------------------------------------- interaction
const mapCanvas = document.getElementById("map-canvas");
mapCanvas.addEventListener("pointerdown", event => {
  if (event.button !== 0) return;
  mapCanvas.setPointerCapture(event.pointerId);
  M.anim = null;
  M.pointer = {x: event.clientX, y: event.clientY, cx: M.view.cx, cy: M.view.cy, moved: false};
});
mapCanvas.addEventListener("pointermove", event => {
  if (M.pointer) {
    const dx = event.clientX - M.pointer.x, dy = event.clientY - M.pointer.y;
    if (M.pointer.moved || Math.hypot(dx, dy) > 3) {
      M.pointer.moved = true;
      const {w, h, sx, sy} = scales();
      M.view.cx = M.pointer.cx - dx * 2 / (w * sx * M.view.zoom);
      M.view.cy = M.pointer.cy + dy * 2 / (h * sy * M.view.zoom);
      tip(-1);
      requestDraw();
    }
    return;
  }
  const j = pick(event.offsetX, event.offsetY);
  if (j !== M.hover) { M.hover = j; requestDraw(); }
  tip(j, event.offsetX, event.offsetY);
  mapCanvas.style.cursor = j >= 0 ? "pointer" : "grab";
});
mapCanvas.addEventListener("pointerup", event => {
  const pointer = M.pointer;
  M.pointer = null;
  if (pointer && !pointer.moved) {
    const j = pick(event.offsetX, event.offsetY);
    if (j >= 0) selectMapToken(j);
  }
});
mapCanvas.addEventListener("pointerleave", () => { M.hover = -1; tip(-1); requestDraw(); });
mapCanvas.addEventListener("wheel", event => {
  event.preventDefault();
  M.anim = null;
  const before = toData(event.offsetX, event.offsetY);
  M.view.zoom = Math.max(0.5, Math.min(20000, M.view.zoom * Math.exp(-event.deltaY * 0.0015)));
  const after = toData(event.offsetX, event.offsetY);
  M.view.cx += before[0] - after[0];
  M.view.cy += before[1] - after[1];
  requestDraw();
}, {passive: false});

function animateTo(cx, cy, zoom, ms = 450) {
  const from = {...M.view}, started = performance.now();
  const anim = M.anim = {};
  const step = now => {
    if (M.anim !== anim) return;
    const t = Math.min(1, (now - started) / ms), e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
    const z = Math.exp(Math.log(from.zoom) + (Math.log(zoom) - Math.log(from.zoom)) * e);
    M.view = {cx: from.cx + (cx - from.cx) * e, cy: from.cy + (cy - from.cy) * e, zoom: z};
    mapDraw();
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function mapFit() { animateTo(0, 0, 1); }

// ---------------------------------------------------------------- selection and inspector
async function selectMapToken(id, {center = false, back = false} = {}) {
  if (!(id >= 0 && id < M.n)) return;
  if (!state.loaded) {
    if (back) state.history.pop();
    else if (state.selected !== null && state.selected !== id) state.history.push(state.selected);
  }
  M.selected = id;
  if (center) animateTo(M.pos[2 * id], M.pos[2 * id + 1], Math.max(M.view.zoom, 12));
  requestDraw();
  if (window.onMapTokenChanged) window.onMapTokenChanged(id);
  for (const node of $("results").querySelectorAll(".token-row")) {
    node.toggleAttribute("aria-current", Number(node.dataset.id) === id);
  }
  if (M.entry && M.entry.kind === "loaded") {
    // the in-memory checkpoint: use the editable token panel and neighbourhood graph
    $("map-token-note").hidden = true;
    visit(id);
    return;
  }
  const version = ++M.tokenVersion;
  $("token-name").textContent = M.texts ? JSON.stringify(M.texts[id]) : "#" + id;
  $("token-meta").textContent = "#" + id + " · reading the row and its nearest neighbours…";
  try {
    const t = await api("map/token", {key: M.key, id});
    if (version !== M.tokenVersion) return;
    state.selected = null;
    $("token-meta").textContent = "#" + t.id + " · " + t.kind + " · norm " + t.norm.toFixed(4);
    $("dimensions").textContent = t.vector.length.toLocaleString();
    $("vector-norm").textContent = t.norm.toFixed(3);
    $("vector-overview").hidden = false;
    const lines = [];
    for (let i = 0; i < t.vector.length; i += 8) lines.push("  " + t.vector.slice(i, i + 8).join(", "));
    state.original = "[\n" + lines.join(",\n") + "\n]";
    $("vector").value = state.original;
    const ternary = M.entry.detail.startsWith("PTQ1_0") || M.entry.detail.startsWith("TQ");
    $("map-token-note").textContent = (M.entry.kind === "gguf"
      ? "Read-only: GGUF vectors are shown as stored (dequantized) and can't be edited here."
      : "Read-only. Load this checkpoint for editing to change its vectors.")
      + " Amber points are its nearest neighbours in the full space; a 2D projection can place them far apart."
      + (ternary ? " Ternary Bonsai keeps embedding rows in a rotated (Hadamard) basis: distances, neighbours and this map are unaffected; raw values are the stored latent rows." : "");
    $("map-token-note").hidden = false;
    M.neighbors = t.neighbors.map(n => n.id);
    $("neighbors").replaceChildren(...t.neighbors.map(n => {
      const button = row({id: n.id, label: shown(n.text)}, n.score.toFixed(3));
      button.dataset.id = String(n.id);
      return button;
    }));
    if (!state.loaded) {
      state.nodes = [
        {id: t.id, label: shown(t.text), special: t.kind === "special"},
        ...t.neighbors.map(n => ({
          id: n.id,
          label: shown(n.text),
          special: Boolean(M.kind && M.kind[n.id] === 4),
        })),
      ];
      state.edges = t.neighbors.map(n => [t.id, n.id, n.score]);
      state.selected = t.id;
      state.hover = null;
      state.localStats = state.nodes.length + " nodes · " + state.edges.length + " links (cosine neighbours)";
      const rect = canvas.getBoundingClientRect();
      if (rect.width > 1 && rect.height > 1) {
        state.width = rect.width;
        state.height = rect.height;
      }
      layout();
      fit();
      if (!mapView()) {
        $("empty").hidden = true;
        $("stats").textContent = state.localStats;
        notice(state.localStats);
      }
    }
    controls();
    if (window.onMapTokenChanged) window.onMapTokenChanged(id);
    requestDraw();
  } catch (error) {
    if (version === M.tokenVersion) notice(error.message, "error");
  }
}

// The vocabulary browser and search, over every token of the map (client-side).
function mapMatches(query) {
  if (query === M.matchQuery) return M.matchList;
  let list = [];
  const q = query.trim();
  if (q && !/^#\d+$/.test(q)) {
    const needle = q.toLowerCase();
    const exact = [], prefix = [], rest = [];
    for (let j = 0; j < M.n; j++) {
      const text = M.texts[j].toLowerCase();
      if (!text.includes(needle)) continue;
      const core = text.trim();
      (core === needle ? exact : core.startsWith(needle) ? prefix : rest).push(j);
    }
    list = exact.concat(prefix, rest);
  }
  M.matchQuery = query;
  M.matchList = list;
  M.matches = list.length ? list : null;
  if (list.length) {
    const data = new Float32Array(list.length * 2);
    list.forEach((j, i) => { data[2 * i] = M.pos[2 * j]; data[2 * i + 1] = M.pos[2 * j + 1]; });
    M.gl.bindBuffer(M.gl.ARRAY_BUFFER, M.hiBuf);
    M.gl.bufferData(M.gl.ARRAY_BUFFER, data, M.gl.DYNAMIC_DRAW);
  }
  requestDraw();
  return list;
}

function mapVocab(offset) {
  const query = $("search").value;
  const jump = /^#(\d+)$/.exec(query.trim());
  const limit = state.vocab.limit;
  let ids, total, focus = null;
  if (jump) {
    focus = Number(jump[1]);
    if (focus >= M.n) { $("results").textContent = "Unknown token #" + focus; return; }
    total = M.n;
    offset = Math.floor(focus / limit) * limit;
    ids = Array.from({length: Math.min(limit, M.n - offset)}, (_, i) => offset + i);
    mapMatches("");
    selectMapToken(focus, {center: true});
  } else if (query.trim()) {
    const list = mapMatches(query);
    total = list.length;
    ids = list.slice(offset, offset + limit);
  } else {
    mapMatches("");
    total = M.n;
    ids = Array.from({length: Math.max(0, Math.min(limit, M.n - offset))}, (_, i) => offset + i);
  }
  Object.assign(state.vocab, {offset, total});
  const rows = ids.map(j => {
    const button = row({id: j, label: shown(M.texts[j])}, "#" + j);
    button.dataset.id = String(j);
    if (j === focus || j === M.selected) button.setAttribute("aria-current", "true");
    return button;
  });
  $("results").replaceChildren(...rows);
  if (!rows.length) $("results").textContent = "No matching tokens";
  const last = Math.min(offset + ids.length, total);
  $("page-info").textContent = total ? (offset + 1).toLocaleString() + "–" + last.toLocaleString() + " of " + total.toLocaleString() : "0 tokens";
  $("prev-page").disabled = offset === 0;
  $("next-page").disabled = last >= total;
  if (query.trim() && !jump) notice(total.toLocaleString() + " tokens match — highlighted on the map");
}

// ---------------------------------------------------------------- views and controls
function setView(mode) {
  if (!M.glok) mode = "local";
  M.mode = mode;
  $("map-canvas").hidden = mode !== "map";
  $("canvas").hidden = mode === "map";
  $("view-map").setAttribute("aria-pressed", String(mode === "map"));
  $("view-local").setAttribute("aria-pressed", String(mode !== "map"));
  $("view-title").textContent = mode === "map" ? "All tokens" : "Token neighborhood";
  $("map-legend").hidden = mode !== "map" || !M.n || $("map-color").value === "none";
  $("map-tip").hidden = true;
  $("footer-left").replaceChildren(mode === "map" ? "Position = PCA of the embedding matrix" : "Cosine similarity");
  $("footer-mid").textContent = mode === "map" ? "Drag to pan · Scroll to zoom · Click to pin" : "Drag to pan · Scroll to zoom";
  $("stats").textContent = mode === "map" ? M.stats || "Pick a model to map its vocabulary."
    : state.localStats || "Load a checkpoint for editing to see a token's neighbourhood.";
  if (mode === "map") {
    $("empty").hidden = M.n > 0;
    requestDraw();
  } else {
    $("empty").hidden = state.nodes.length > 0;
    if (state.nodes.length > 0) {
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      if (rect.width > 1 && rect.height > 1) {
        state.width = rect.width;
        state.height = rect.height;
        canvas.width = Math.round(rect.width * dpr);
        canvas.height = Math.round(rect.height * dpr);
      }
      fit();
    } else if (mapActive()) {
      const target = M.selected >= 0 ? M.selected : (window.currentTraceTokenId ? window.currentTraceTokenId() : -1);
      if (target >= 0 && target < M.n) {
        notice("Loading nearest neighbours for #" + target + "…", "busy");
        selectMapToken(target);
      } else {
        notice("Click any token in the list (or open a Trace) to see its Neighbourhood graph.");
      }
    } else if (!state.loaded) {
      notice("The neighbourhood graph needs the checkpoint loaded for editing (Add a model or load for editing). The map's neighbour list works without it.");
    }
    draw();
  }
  if (window.drawTraceOverlay) window.drawTraceOverlay();
}

function afterLoadForEditing() {
  ModelPicker.refresh().then(() => {
    modelNote("Loaded for editing. Pick “Loaded for editing” in the model list to map the in-memory weights, including unsaved edits.");
  }).catch(() => {});
}

$("view-map").onclick = () => setView("map");
$("view-local").onclick = () => setView("local");
$("map-color").onchange = recolor;
$("map-method").onchange = () => { if (M.entry) openModel(M.entry.id); };
// Measured render cost: draws ``frames`` frames while panning, waiting for the GPU each time.
function mapBenchmark(frames = 60) {
  const times = [];
  for (let i = 0; i < frames; i++) {
    M.view.cx += 0.002;
    const t0 = performance.now();
    mapDraw();
    M.gl.readPixels(0, 0, 1, 1, M.gl.RGBA, M.gl.UNSIGNED_BYTE, new Uint8Array(4));
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  return {points: M.loaded, median: times[Math.floor(frames / 2)], p95: times[Math.floor(frames * 0.95)]};
}
