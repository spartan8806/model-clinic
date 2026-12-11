"use strict";

const $ = id => document.getElementById(id);
const key = MC.key();
const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const state = {
  nodes: [], edges: [], history: [], selected: null, table: "input",
  busy: false, dirty: false, loaded: false, count: 0,
  width: 1, height: 1, scale: 1, x: 0, y: 0,
  hover: null, pointer: null, original: "", searchVersion: 0,
  vocab: {offset: 0, total: 0, limit: 100}
};

const api = (action, data = {}) => MC.api(action, data);

function controls() {
  const selected = state.selected !== null;
  const editable = state.loaded && selected;
  const drafting = $("vector").value !== state.original;
  $("search").disabled = state.busy || !(state.loaded || mapActive());
  for (const id of ["table", "vector", "limit"]) $(id).disabled = state.busy || !editable;
  for (const id of ["apply", "reset"]) $(id).disabled = state.busy || !editable || !drafting;
  $("save").disabled = state.busy || !state.dirty;
  $("back").disabled = state.busy || !state.history.length;
  $("load-form").querySelector("button").disabled = state.busy;
  $("edited").textContent = state.dirty ? "Unsaved checkpoint edits" : "";
}

function notice(message, mode = "") {
  $("status").textContent = message;
  $("indicator").className = mode;
  $("empty-message").textContent = message;
}

async function task(label, operation) {
  if (state.busy) return;
  state.busy = true;
  controls();
  notice(label, "busy");
  const start = Date.now();
  const timer = setInterval(() => {
    notice(label + " · " + Math.floor((Date.now() - start) / 1000) + "s", "busy");
  }, 1000);
  try {
    await operation();
  } catch (error) {
    notice(error.message, "error");
  } finally {
    clearInterval(timer);
    state.busy = false;
    controls();
  }
}

function discardDraft() {
  return $("vector").value === state.original || confirm("Discard the unapplied vector draft?");
}

function row(node, detail) {
  const button = document.createElement("button");
  button.className = "token-row";
  const name = document.createElement("span");
  name.textContent = node.label;
  const info = document.createElement("small");
  info.textContent = detail;
  button.title = node.label + " #" + node.id;
  button.append(name, info);
  button.onclick = () => (mapActive() ? selectMapToken(node.id, {center: true}) : visit(node.id));
  return button;
}

function renderGraph(graph, table) {
  state.nodes = graph.nodes;
  state.edges = graph.edges;
  state.selected = graph.nodes[0].id;
  state.table = table;
  state.hover = null;
  $("table").value = table;
  $("empty").hidden = true;
  $("token-name").textContent = graph.nodes[0].label;
  $("token-meta").textContent = "#" + state.selected + " · " + JSON.stringify(graph.decoded)
    + (graph.nodes[0].special ? " · Special token" : "");
  $("dimensions").textContent = graph.vector.length.toLocaleString();
  $("vector-norm").textContent = Math.sqrt(graph.vector.reduce((sum, value) => sum + value * value, 0)).toFixed(3);
  $("vector-overview").hidden = false;
  // Eight values per line keeps a wide embedding readable; it is still plain JSON.
  const lines = [];
  for (let i = 0; i < graph.vector.length; i += 8) lines.push("  " + graph.vector.slice(i, i + 8).join(", "));
  state.original = "[\n" + lines.join(",\n") + "\n]";
  $("vector").value = state.original;

  const list = graph.nodes.slice(1).map((node, i) => row(node, graph.edges[i][2].toFixed(3)));
  $("neighbors").replaceChildren(...list);
  state.localStats = graph.nodes.length + " nodes · " + graph.edges.length + " links";
  if (!mapView()) $("stats").textContent = state.localStats;
  layout();
  fit();
}

function graphArgs(id, table) {
  return {id, table, limit: Number($("limit").value)};
}

function visit(id, {table = state.table, back = false} = {}) {
  if (state.busy || !discardDraft()) {
    $("table").value = state.table;
    return;
  }
  task("Finding nearest tokens", async () => {
    try {
      const previous = state.selected;
      const result = await api("graph", graphArgs(id, table));
      if (back) state.history.pop();
      else if (previous !== null && previous !== id) state.history.push(previous);
      renderGraph(result, table);
      notice(state.count.toLocaleString() + " tokens loaded");
    } catch (error) {
      $("table").value = state.table;
      throw error;
    }
  });
}

function load() {
  if (!discardDraft() || (state.dirty && !confirm("Discard unsaved checkpoint edits?"))) return;
  task("Loading model weights", async () => {
    const result = await api("load", {source: $("source").value});
    state.count = result.count;
    state.loaded = true;
    state.dirty = false;
    state.selected = null;
    state.history = [];
    state.nodes = [];
    state.edges = [];
    state.original = "";
    $("vector").value = "";
    $("token-name").textContent = "Select a token";
    $("token-meta").textContent = "";
    $("dimensions").textContent = "";
    $("vector-overview").hidden = true;
    $("neighbors").replaceChildren();
    $("search").value = "";
    $("results").replaceChildren();
    $("empty").hidden = false;
    draw();
    notice("Building the first token graph", "busy");
    const wanted = linkedToken();
    const graph = await api("graph", graphArgs(wanted !== null && wanted < result.count ? wanted : result.first, "input"));
    renderGraph(graph, "input");
    if (!mapActive()) showVocab(0);
    notice(state.count.toLocaleString() + " tokens loaded");
    afterLoadForEditing();
  });
}

// Token id from a deep link such as /#4521 (used by the live trace).
function linkedToken() {
  const match = /^#(\d+)$/.exec(location.hash);
  return match ? Number(match[1]) : null;
}

// The vocabulary browser: every token in id order, filtered by the search box, 100 per page.
async function showVocab(offset) {
  const version = ++state.searchVersion;
  try {
    const page = await api("vocab", {query: $("search").value, offset, limit: state.vocab.limit});
    if (version !== state.searchVersion) return;
    Object.assign(state.vocab, {offset: page.offset, total: page.total});
    const rows = page.tokens.map(node => {
      const button = row(node, "#" + node.id);
      if (node.id === page.focus) button.setAttribute("aria-current", "true");
      return button;
    });
    $("results").replaceChildren(...rows);
    if (!rows.length) $("results").textContent = "No matching tokens";
    const last = Math.min(page.offset + page.tokens.length, page.total);
    $("page-info").textContent = page.total
      ? (page.offset + 1).toLocaleString() + "–" + last.toLocaleString() + " of " + page.total.toLocaleString()
      : "0 tokens";
    $("prev-page").disabled = page.offset === 0;
    $("next-page").disabled = last >= page.total;
    $("results").scrollTop = 0;
    $("results").querySelector("[aria-current]")?.scrollIntoView({block: "center"});
  } catch (error) {
    if (version === state.searchVersion) $("results").textContent = error.message;
  }
}
let debounce;
$("search").addEventListener("input", () => {
  clearTimeout(debounce);
  debounce = setTimeout(() => (mapActive() ? mapVocab(0) : showVocab(0)), 140);
});
$("prev-page").onclick = () => (mapActive() ? mapVocab : showVocab)(Math.max(0, state.vocab.offset - state.vocab.limit));
$("next-page").onclick = () => (mapActive() ? mapVocab : showVocab)(state.vocab.offset + state.vocab.limit);
$("search").addEventListener("keydown", event => {
  if (event.key === "Enter") $("results").querySelector("button")?.click();
});
$("load-form").onsubmit = event => { event.preventDefault(); load(); };
$("table").onchange = () => visit(state.selected, {table: $("table").value});
$("back").onclick = () => {
  if (!state.history.length) return;
  const prev = state.history.at(-1);
  if (state.loaded) visit(prev, {back: true});
  else if (mapActive()) selectMapToken(prev, {back: true});
};
$("limit").oninput = () => { $("limit-value").value = $("limit").value; };
$("limit").onchange = () => visit(state.selected);
$("spacing").oninput = () => { layout(); fit(); };
$("labels").onchange = draw;
$("settings").onclick = () => {
  $("options").hidden = !$("options").hidden;
  $("settings").setAttribute("aria-expanded", String(!$("options").hidden));
};
$("fit").onclick = () => (mapView() ? mapFit() : fit());
$("vector").oninput = controls;
$("reset").onclick = () => { $("vector").value = state.original; controls(); };
$("apply").onclick = () => task("Applying vector", async () => {
  const vector = JSON.parse($("vector").value);
  const graph = await api("edit", {...graphArgs(state.selected, state.table), vector});
  state.dirty = true;
  renderGraph(graph, state.table);
  notice("Vector applied. Save a checkpoint to keep the edit.");
});
$("save").onclick = () => {
  if ($("vector").value !== state.original) {
    notice("Apply or reset the draft before saving.", "error");
    return;
  }
  $("save-dialog").showModal();
};
$("cancel-save").onclick = () => $("save-dialog").close();
$("save-form").onsubmit = event => {
  event.preventDefault();
  $("save-dialog").close();
  task("Saving checkpoint", async () => {
    const result = await api("save", {output: $("destination").value});
    state.dirty = false;
    notice("Saved to " + result.output);
  });
};
window.addEventListener("beforeunload", event => {
  if (state.dirty || $("vector").value !== state.original) event.preventDefault();
});

function layout() {
  const spacing = Number($("spacing").value);
  const byId = new Map();
  state.nodes.forEach((node, i) => {
    const angle = i * 2.399963;
    const radius = i ? 27 * Math.sqrt(i) : 0;
    node.x = Math.cos(angle) * radius;
    node.y = Math.sin(angle) * radius;
    byId.set(node.id, node);
  });
  for (let step = 0; step < 95; step++) {
    const cooling = 1 - step / 105;
    for (let i = 0; i < state.nodes.length; i++) {
      const a = state.nodes[i];
      for (let j = i + 1; j < state.nodes.length; j++) {
        const b = state.nodes[j];
        const dx = b.x - a.x, dy = b.y - a.y;
        const distance = Math.max(1, Math.hypot(dx, dy));
        const force = Math.min(7, 2500 / (distance * distance)) * cooling;
        a.x -= dx * force / distance; a.y -= dy * force / distance;
        b.x += dx * force / distance; b.y += dy * force / distance;
      }
    }
    for (const [from, to, score] of state.edges) {
      const a = byId.get(from), b = byId.get(to);
      const dx = b.x - a.x, dy = b.y - a.y;
      const distance = Math.max(1, Math.hypot(dx, dy));
      const goal = score === null ? spacing * .68 : spacing * (1.85 - score);
      const force = (distance - goal) * .052 * cooling;
      a.x += dx * force / distance; a.y += dy * force / distance;
      b.x -= dx * force / distance; b.y -= dy * force / distance;
    }
  }
}

function fit() {
  const xs = state.nodes.map(node => node.x), ys = state.nodes.map(node => node.y);
  if (xs.length) {
    const minX = Math.min(...xs), maxX = Math.max(...xs);
    const minY = Math.min(...ys), maxY = Math.max(...ys);
    state.scale = Math.max(.2, Math.min(1.7, (state.width - 100) / Math.max(1, maxX - minX),
      (state.height - 150) / Math.max(1, maxY - minY)));
    state.x = -(minX + maxX) / 2 * state.scale;
    state.y = -(minY + maxY) / 2 * state.scale;
  } else {
    state.x = state.y = 0;
    state.scale = 1;
  }
  draw();
}

function screen(node) {
  return [state.width / 2 + state.x + node.x * state.scale,
          state.height / 2 + state.y + node.y * state.scale];
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, state.width, state.height);
  $("zoom").textContent = Math.round(state.scale * 100) + "%";
  const byId = new Map(state.nodes.map(node => [node.id, node]));
  const highlighted = new Set([state.hover]);
  for (const [a, b, score] of state.edges) {
    const active = a === state.hover || b === state.hover;
    if (active) { highlighted.add(a); highlighted.add(b); }
    ctx.strokeStyle = active ? "#88b1d1" : score === null ? "#4d526067" : "#6676897e";
    ctx.lineWidth = active ? 2 : score === null ? .8 : 1.1;
    ctx.beginPath();
    ctx.moveTo(...screen(byId.get(a)));
    ctx.lineTo(...screen(byId.get(b)));
    ctx.stroke();
  }
  ctx.textAlign = "center";
  const drawn = [];
  const priority = [...state.nodes].sort((a, b) =>
    Number(b.id === state.hover || b.id === state.selected)
    - Number(a.id === state.hover || a.id === state.selected));
  for (const node of priority) {
    const [x, y] = screen(node);
    const active = node.id === state.selected || node.id === state.hover;
    const related = state.hover === null || highlighted.has(node.id);
    const radius = active ? 8 : 5.2;
    ctx.fillStyle = active ? "#9ba8e5" : node.special ? "#d6b27a" : related ? "#a8bacc" : "#6d7783";
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
    if (!$("labels").checked && !active) continue;
    const text = node.label.length > 19 ? node.label.slice(0, 18) + "…" : node.label;
    const size = active ? 13 : 11;
    ctx.font = (active ? "600 " : "") + size + "px Segoe UI, sans-serif";
    const width = ctx.measureText(text).width + 8;
    const label = {left:x - width / 2, right:x + width / 2, top:y + 9, bottom:y + 25};
    if (!active && drawn.some(other => label.left < other.right && label.right > other.left
      && label.top < other.bottom && label.bottom > other.top)) continue;
    drawn.push(label);
    ctx.lineWidth = 4;
    ctx.strokeStyle = "#151621";
    ctx.strokeText(text, x, y + 21);
    ctx.fillStyle = active ? "#ebeffc" : "#bfc7d0";
    ctx.fillText(text, x, y + 21);
  }
}

new ResizeObserver(() => {
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  state.width = Math.max(1, rect.width);
  state.height = Math.max(1, rect.height);
  canvas.width = Math.round(state.width * dpr);
  canvas.height = Math.round(state.height * dpr);
  draw();
}).observe(canvas);

function hit(event) {
  return state.nodes.find(node => {
    const [x, y] = screen(node);
    return Math.hypot(event.offsetX - x, event.offsetY - y) <= 13;
  });
}
canvas.onpointerdown = event => {
  if (event.button !== 0) return;
  canvas.setPointerCapture(event.pointerId);
  state.pointer = {x:event.clientX, y:event.clientY, ox:state.x, oy:state.y, node:hit(event)};
};
canvas.onpointermove = event => {
  if (state.pointer) {
    const dx = event.clientX - state.pointer.x, dy = event.clientY - state.pointer.y;
    if (state.pointer.moved || Math.hypot(dx, dy) > 4) {
      state.pointer.moved = true;
      state.x = state.pointer.ox + dx;
      state.y = state.pointer.oy + dy;
      state.hover = null;
    }
  } else {
    state.hover = hit(event)?.id ?? null;
    canvas.style.cursor = state.hover === null ? "grab" : "pointer";
  }
  draw();
};
canvas.onpointercancel = () => { state.pointer = null; };
canvas.onpointerleave = () => { state.hover = null; draw(); };
canvas.onpointerup = () => {
  const pointer = state.pointer;
  state.pointer = null;
  if (pointer && !pointer.moved && pointer.node && pointer.node.id !== state.selected) {
    (state.loaded ? visit : selectMapToken)(pointer.node.id);
  }
};
canvas.addEventListener("wheel", event => {
  event.preventDefault();
  const next = Math.max(.2, Math.min(5, state.scale * Math.exp(-event.deltaY * .0014)));
  const mx = event.offsetX - state.width / 2, my = event.offsetY - state.height / 2;
  state.x = mx - (mx - state.x) * next / state.scale;
  state.y = my - (my - state.y) * next / state.scale;
  state.scale = next;
  draw();
}, {passive:false});

api("config").then(result => {
  // The map reads only the embedding matrix; nothing loads the whole model until you ask.
  if (result.source) $("source").value = result.source;
  initMaps(result.activeModel || result.source || "");
}).catch(error => notice(error.message, "error"));
