"use strict";

const $ = id => document.getElementById(id);
const key = MC.key();
const state = {
  loaded: false, source: "", llama: null, device: "cpu", info: null, job: null,
  frames: [], current: null, layer: 0, busy: false, running: false, generation: 0, replay: 0
};

const api = (action, data = {}) => MC.api(action, data);

function finiteNumber(value) {
  return Number.isFinite(value) ? value : null;
}

function normalizeFrameData(data) {
  if (!data || typeof data !== "object" || Array.isArray(data)) return null;
  return {
    ...data,
    tokens: Array.isArray(data.tokens) ? data.tokens : [],
    layers: Array.isArray(data.layers)
      ? data.layers.filter(layer => layer && typeof layer === "object") : [],
    choices: Array.isArray(data.choices)
      ? data.choices.filter(token => token && typeof token === "object") : [],
  };
}

async function trace(action, data) {
  $("live-layers").replaceChildren();
  const captureBlocks = !data || data.runtime !== "llama";
  $("live-pass").hidden = !captureBlocks;
  $("live-count").textContent = "Waiting for the first block";
  let result;
  try {
    await MC.streamNdjson("/api/trace/" + action, data, {
      onRecord(event) {
        if (!event || typeof event !== "object") return;
        if (event.type === "error") throw Error(event.message || "The forward pass failed");
        if (event.type === "result") result = event.data;
        if (event.type === "layer") {
          const marker = span("", "live-layer");
          marker.title = "Block " + (finiteNumber(event.index) ?? "?") + " · residual Δ " + numeric(event.delta);
          $("live-layers").append(marker);
          const index = finiteNumber(event.index);
          const count = finiteNumber(event.count);
          $("live-count").textContent = (index === null ? "?" : index + 1) + " / " + (count ?? "?") + " blocks observed";
        }
      },
    });
    const normalized = normalizeFrameData(result);
    if (!normalized) throw Error("The forward pass ended before the result arrived");
    return normalized;
  } finally {
    $("live-pass").hidden = true;
  }
}
function setStatus(text, kind = "") {
  $("status").textContent = text ?? "";
  $("indicator").className = kind;
}

function controls() {
  const frame = state.current;
  const canStep = !!frame?.data?.choices?.[0] && !frame.data.finished && !state.busy && !state.running;
  $("step").disabled = !canStep;
  $("run").disabled = !canStep;
  $("run").hidden = state.running;
  $("pause").hidden = !state.running;
  $("start").disabled = state.busy || state.running;
  $("runtime").disabled = state.busy || state.running;
  for (const button of $("candidates").querySelectorAll("button")) button.disabled = !canStep;
  for (const button of $("branches").querySelectorAll("button")) {
    button.disabled = state.busy || state.running;
  }
}

async function activity(label, action) {
  if (state.busy) return false;
  state.busy = true;
  controls();
  setStatus(label, "busy");
  const started = Date.now();
  const timer = setInterval(() => {
    const seconds = Math.floor((Date.now() - started) / 1000);
    setStatus(label + " · " + seconds + "s", "busy");
  }, 1000);
  try {
    await action();
    return true;
  } catch (error) {
    setStatus((error && error.message) || (typeof error === "string" ? error : "Request failed"), "error");
    return false;
  } finally {
    clearInterval(timer);
    state.busy = false;
    controls();
  }
}

function shortModelName(source) {
  if (typeof source !== "string" || !source) return "";
  const parts = source.split(/[\\/]/);
  const cacheDir = parts.find(part => part.startsWith("models--"));
  return cacheDir ? cacheDir.slice(8).replaceAll("--", "/") : parts.filter(Boolean).pop() || source;
}

function renderActiveModel() {
  const nameEl = $("active-model-name");
  const metaEl = $("active-model-meta");
  const btn = $("choose-model-btn");
  if (!nameEl || !metaEl || !btn) return;
  const traceModelEl = $("trace-model");
  const traceModelValue = traceModelEl && typeof traceModelEl.value === "string" ? traceModelEl.value.trim() : "";
  metaEl.className = "model-card-meta";
  if (state.job && state.job.state === "running") {
    const steps = Array.isArray(state.job.steps) ? state.job.steps.filter(step => typeof step === "string") : [];
    nameEl.textContent = state.job.label || "Model";
    metaEl.textContent = "Starting · " + (steps[steps.length - 1] || "preparing…");
    metaEl.className = "model-card-meta live";
    btn.textContent = "View progress…";
  } else if (state.job && state.job.state === "error") {
    nameEl.textContent = (state.job.label || "Model") + " (failed)";
    metaEl.textContent = state.job.error || "Could not start model.";
    metaEl.className = "model-card-meta err";
    btn.textContent = "Choose model…";
  } else if ($("runtime").value === "llama" && state.llama) {
    nameEl.textContent = (state.info && state.info.llamaLabel) || state.llama.model || "llama.cpp";
    metaEl.textContent = "llama.cpp · context " + (finiteNumber(state.llama.limit) ?? "?");
    btn.textContent = "Switch model…";
  } else if (state.loaded) {
    nameEl.textContent = shortModelName(state.source);
    metaEl.textContent = "transformers · " + (state.device || "cpu");
    btn.textContent = "Switch model…";
  } else if (traceModelValue) {
    nameEl.textContent = shortModelName(traceModelValue);
    metaEl.textContent = "Hugging Face (loads on Start) · " + (state.device || "cpu");
    btn.textContent = "Choose model…";
  } else {
    nameEl.textContent = "No model selected";
    metaEl.textContent = "Pick a model locally or on the configured SSH host to start";
    btn.textContent = "Choose model…";
  }
  if (window.ModelPicker && ModelPicker.button) ModelPicker.label();
}

function setSource(source) {
  state.source = typeof source === "string" ? source : "";
  $("trace-model").value = state.source;
  const parts = state.source.split(/[\\/]/);
  const cacheDir = parts.find(part => part.startsWith("models--"));
  const label = cacheDir ? cacheDir.slice(8).replaceAll("--", "/") : parts.slice(-2).join("/");
  $("model-display").textContent = state.loaded ? label : "No checkpoint loaded";
  $("model-display").title = state.source;
}

function showRuntime() {
  const llama = $("runtime").value === "llama";
  $("model-options").hidden = llama;
  $("runtime-capability").textContent = llama
    ? "Next-token probabilities and branches"
    : "Decoder activity, attention heads, and next-token branches";
  if (llama && state.llama) {
    $("model-display").textContent = ((state.info && state.info.llamaLabel) || state.llama.model || "llama.cpp") + " · llama.cpp";
    $("model-display").title = "Already loaded in llama.cpp";
    $("prompt-mode").value = state.llama.chat ? "chat" : "raw";
  } else {
    setSource(state.source);
    if (state.device === "cuda") $("model-display").textContent += " · CUDA";
  }
  renderActiveModel();
}

$("runtime").onchange = showRuntime;
if ($("trace-model")) $("trace-model").oninput = renderActiveModel;
if ($("choose-model-btn")) {
  $("choose-model-btn").onclick = e => {
    e.stopPropagation();
    if (window.ModelPicker) ModelPicker.open();
  };
}

function displayToken(token) {
  if (!token || typeof token !== "object") return "#?";
  const text = typeof token.text === "string" ? token.text : "";
  const fallback = (token.piece == null ? "" : String(token.piece)) || "#" + (token.id ?? "?");
  if (text.includes("\uFFFD")) return fallback;
  if (!text) return fallback;
  const visible = text.replaceAll("\n", "↵").replaceAll("\t", "⇥");
  if (visible.startsWith(" ")) return "␠" + visible.slice(1);
  return visible;
}

function span(text, className = "") {
  const node = document.createElement("span");
  node.textContent = text;
  node.className = className;
  return node;
}

function numeric(value) {
  const number = finiteNumber(value);
  return number === null ? "—" : number.toFixed(3);
}

function percent(fraction) {
  const number = finiteNumber(fraction);
  return number === null ? "—" : (number * 100).toLocaleString(undefined, {maximumFractionDigits: 2}) + "%";
}

function meter(value) {
  const part = document.createElement("meter");
  part.max = 1;
  part.value = Math.min(1, Math.max(0, finiteNumber(value) ?? 0));
  part.setAttribute("aria-hidden", "true");
  return part;
}

function renderBranches() {
  const tree = [];
  function walk(frame) {
    if (!frame || typeof frame !== "object") return;
    tree.push(frame);
    (Array.isArray(frame.children) ? frame.children : []).forEach(walk);
  }
  if (state.frames.length) walk(state.frames[0]);
  $("branches").replaceChildren(...tree.map(frame => {
    const button = document.createElement("button");
    button.className = "branch-node";
    const depth = Math.min(Math.max(finiteNumber(frame.depth) ?? 0, 0), 7);
    button.style.paddingInlineStart = (7 + depth * 12) + "px";
    if (frame === state.current) button.setAttribute("aria-current", "step");
    const name = frame.chosen ? displayToken(frame.chosen) : "Prompt";
    button.append(span(name));
    button.title = frame.chosen ? "Token #" + (frame.chosen.id ?? "?") : "Initial prediction";
    button.onclick = () => showFrame(frame);
    return button;
  }));
}

function renderContext(data) {
  const tokens = Array.isArray(data?.tokens) ? data.tokens : [];
  const phases = Array.isArray(data?.phases) ? data.phases : [];
  const promptLength = finiteNumber(data?.promptLength) ?? tokens.length;
  $("context-count").textContent = tokens.length + " / " + (finiteNumber(data?.contextLimit) ?? "?") + " tokens";
  $("context-tokens").replaceChildren(...tokens.map((token, i) => {
    const node = span(displayToken(token), "context-token");
    node.dataset.position = String(i);
    const phase = typeof phases[i] === "string" ? phases[i] : null;
    node.title = "Position " + i + " · token #" + (token?.id ?? "?") + (phase ? " · " + phase : "");
    if (i >= promptLength) node.classList.add("generated");
    if (phase && phase !== "prompt") node.classList.add("phase-" + phase);
    if (i === tokens.length - 1) node.classList.add("frontier");
    return node;
  }));
  $("context-tokens").scrollTop = $("context-tokens").scrollHeight;
  const completion = typeof data?.completion === "string" ? data.completion : "";
  $("completion").textContent = completion;
  $("completion").hidden = !completion;
}

function renderLayers(data) {
  const layers = Array.isArray(data?.layers)
    ? data.layers.filter(layer => layer && typeof layer === "object") : [];
  const maximum = layers.reduce((max, layer) => Math.max(max, finiteNumber(layer.delta) ?? 0), 1e-7);
  $("layers").replaceChildren(...layers.map((layer, position) => {
    const button = document.createElement("button");
    button.className = "layer-button";
    const index = finiteNumber(layer.index) ?? position;
    const delta = finiteNumber(layer.delta) ?? 0;
    button.setAttribute("aria-label", "Block " + index + " residual change " + numeric(layer.delta));
    button.setAttribute("aria-pressed", String(state.layer === index));
    const ratio = Math.min(1, Math.max(0, delta / maximum));
    const hue = 205 + 15 * (1 - ratio);
    const intensity = 8 + 15 * ratio;
    button.style.backgroundColor = "hsl(" + hue + " 30% " + intensity + "%)";
    button.append(span("Block " + index));
    const amount = document.createElement("small");
    amount.textContent = "Δ " + numeric(layer.delta);
    button.append(amount);
    button.onclick = () => {
      state.layer = index;
      for (const [i, sibling] of [...$("layers").children].entries()) {
        const siblingIndex = finiteNumber(layers[i]?.index) ?? i;
        sibling.setAttribute("aria-pressed", String(siblingIndex === state.layer));
      }
      renderAttention(data, "mean");
    };
    return button;
  }));
}

function renderAttention(data, headValue) {
  const layers = Array.isArray(data?.layers) ? data.layers : [];
  const layer = layers.find(entry => entry && entry.index === state.layer) || layers[state.layer];
  if (!layer || typeof layer !== "object") {
    $("attention-title").textContent = "Attention";
    $("head").replaceChildren(new Option("Mean across heads", "mean"));
    $("head").disabled = true;
    $("head").value = "mean";
    $("measurements").replaceChildren();
    $("attention-targets").replaceChildren();
    $("attention-note").textContent = "No layer data was returned for this pass.";
    return;
  }
  const heads = Array.isArray(layer.heads) ? layer.heads : [];
  const layerIndex = finiteNumber(layer.index) ?? state.layer;
  $("attention-title").textContent = "Block " + layerIndex + " attention";
  const mean = new Option("Mean across heads", "mean");
  $("head").replaceChildren(mean, ...heads.map((_, i) => new Option("Head " + i, String(i))));
  $("head").disabled = heads.length === 0;
  const selected = headValue === "mean" || Array.isArray(heads[Number(headValue)]) ? headValue : "mean";
  $("head").value = selected;
  const stats = [
    ["Residual Δ", layer.delta], ["Attention output", layer.attention],
    ["MLP output", layer.mlp], ["Residual output", layer.residual]
  ];
  $("measurements").replaceChildren(...stats.map(([label, value]) => {
    const group = span(label + " ");
    const strong = document.createElement("strong");
    strong.textContent = numeric(value);
    group.append(strong);
    return group;
  }));
  const routesRaw = selected === "mean" ? layer.routes : heads[Number(selected)];
  const routes = (Array.isArray(routesRaw) ? routesRaw : []).filter(route => route && typeof route === "object");
  const tokens = Array.isArray(data?.tokens) ? data.tokens : [];
  $("attention-targets").replaceChildren(...routes.map(({position, weight}) => {
    const target = document.createElement("div");
    target.className = "route";
    const safePosition = finiteNumber(position);
    target.append(meter(weight), span("@" + (safePosition ?? "?")), span(displayToken(tokens[safePosition])), span(percent(weight)));
    const context = safePosition === null ? null : $("context-tokens").children[safePosition];
    if (context) {
      target.onpointerenter = () => context.classList.add("highlighted");
      target.onpointerleave = () => context.classList.remove("highlighted");
    }
    return target;
  }));
  $("attention-note").textContent = routes.length
    ? "Largest attention weights from the last context position. Norms are L2 magnitudes."
    : "This attention backend did not expose weights. Block and component norms are still measured.";
}

function renderCandidates(data) {
  const choices = Array.isArray(data?.choices)
    ? data.choices.filter(token => token && typeof token === "object") : [];
  $("candidates").replaceChildren(...choices.map((token, index) => {
    const button = document.createElement("button");
    button.className = "candidate";
    const score = data?.runtime === "llama"
      ? "log probability " + numeric(token.logProbability)
      : "logit " + numeric(token.logit);
    button.title = "Token #" + (token.id ?? "?") + " · " + score;
    const probability = document.createElement("strong");
    probability.textContent = percent(token.probability);
    const rank = document.createElement("small");
    rank.textContent = index === 0 ? "#" + (token.id ?? "?") + " · top choice" : "#" + (token.id ?? "?");
    button.append(meter(token.probability), span(displayToken(token)), probability, rank);
    button.onclick = () => advance(token);
    return button;
  }));
  const mass = choices.reduce((sum, token) => sum + (finiteNumber(token.probability) ?? 0), 0);
  $("probability-note").textContent = "Top " + choices.length + " tokens carry " + percent(mass)
    + " of the full-vocabulary probability.";
}

function showFrame(frame) {
  if (!frame || typeof frame !== "object") return false;
  const normalized = normalizeFrameData(frame.data);
  if (!normalized) return false;
  frame.data = normalized;
  state.replay++;
  state.current = frame;
  const data = frame.data;
  state.layer = Math.max(0, Math.min(finiteNumber(state.layer) ?? 0, Math.max(0, data.layers.length - 1)));
  $("trace-empty").hidden = true;
  $("trace-result").hidden = false;
  const detail = frame.chosen
    ? "Accepted " + JSON.stringify(displayToken(frame.chosen)) + " · "
    : (frame.origin || "Prompt prefill") + " · ";
  const hasLayers = data.layers.length > 0;
  $("pass-meta").textContent = detail + (hasLayers
    ? data.layers.length + " decoder blocks"
      + (data.attentionBackend ? " · " + data.attentionBackend + " attention" : "")
    : "llama.cpp next-token probabilities");
  $("flow-panel").hidden = $("attention-panel").hidden = !hasLayers;
  $("runtime-note").hidden = hasLayers;
  $("runtime-note").textContent =
    "This llama.cpp connection exposes token probabilities. For block activity and attention, select a Hugging Face checkpoint.";
  renderContext(data);
  if (hasLayers) {
    renderLayers(data);
    requestAnimationFrame(drawFlow);
    renderAttention(data, "mean");
  }
  renderCandidates(data);
  renderBranches();
  setStatus(data.finished ? "Reached the end token or trace context limit." : "Next-token prediction ready");
  controls();
  rememberStepper();
}

$("head").onchange = () => renderAttention(state.current?.data, $("head").value);
$("trace-form").onsubmit = event => {
  event.preventDefault();
  const source = $("trace-model").value.trim();
  const runtime = $("runtime").value;
  if (runtime === "transformers" && !source && !state.loaded) {
    setStatus("Choose a model first (click Choose model above).", "error");
    if ($("choose-model-btn")) $("choose-model-btn").focus();
    return;
  }
  activity("Starting trace", async () => {
    if (runtime === "transformers" && (!state.loaded || source !== state.source)) {
      setStatus("Loading checkpoint", "busy");
      await api("load", {source});
      const infoRaw = await api("trace/info");
      const info = infoRaw && typeof infoRaw === "object" && !Array.isArray(infoRaw) ? infoRaw : {};
      state.loaded = true;
      setSource(info.source);
      if (!info.chat) $("prompt-mode").value = "raw";
    }
    const data = await trace("start", {
      runtime, prompt: $("prompt").value, mode: $("prompt-mode").value
    });
    state.frames = [{data, depth: 0, children: []}];
    state.layer = 0;
    showFrame(state.frames[0]);
  });
};

async function advance(token) {
  const parent = state.current;
  if (state.busy || !parent?.data || parent.data.finished) return false;
  if (!token || typeof token !== "object" || token.id === undefined || token.id === null) return false;
  if (!Array.isArray(parent.children)) parent.children = [];
  const cached = parent.children.find(frame => frame && frame.chosen && frame.chosen.id === token.id);
  if (cached) {
    showFrame(cached);
    return true;
  }
  return activity("Running forward pass", async () => {
    const data = await trace("step", {
      ids: parent.data.ids, token: token.id, promptLength: parent.data.promptLength,
      revision: parent.data.revision, runtime: parent.data.runtime
    });
    const frame = {data, chosen: token, children: [], depth: (finiteNumber(parent.depth) ?? 0) + 1};
    parent.children.push(frame);
    state.frames.push(frame);
    showFrame(frame);
  });
}
$("step").onclick = () => advance(state.current?.data?.choices?.[0]);
$("run").onclick = async () => {
  const generation = ++state.generation;
  state.running = true;
  controls();
  const parsedCount = Number($("run-count").value);
  const count = Number.isFinite(parsedCount) ? Math.max(1, Math.floor(parsedCount)) : 1;
  for (let i = 0; i < count && state.generation === generation; i++) {
    const next = state.current?.data?.choices?.[0];
    if (!next || !await advance(next)) break;
    if (state.current?.data?.finished) break;
  }
  state.running = false;
  controls();
};
$("pause").onclick = () => {
  state.generation++;
  setStatus(state.busy ? "Pausing after this pass…" : "Paused");
};

function drawFlow() {
  const canvas = $("flow-lines");
  const box = $("layer-network").getBoundingClientRect();
  if (box.width === 0 || box.height === 0) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(box.width * scale);
  canvas.height = Math.round(box.height * scale);
  const context = canvas.getContext("2d");
  if (!context) return;
  context.scale(scale, scale);
  context.strokeStyle = "#656b7f";
  context.fillStyle = "#656b7f";
  context.lineWidth = 1;
  const nodes = [...$("layers").children].map(node => node.getBoundingClientRect());
  for (let i = 0; i + 1 < nodes.length; i++) {
    const from = nodes[i], to = nodes[i + 1];
    const fromX = from.right - box.left;
    const fromY = (from.top + from.bottom) / 2 - box.top;
    const toX = to.left - box.left;
    const toY = (to.top + to.bottom) / 2 - box.top;
    context.beginPath();
    if (Math.abs(from.top - to.top) < 1) {
      context.moveTo(fromX, fromY);
      context.lineTo(toX, toY);
      context.stroke();
      context.beginPath();
      context.moveTo(toX - 3, toY - 2);
      context.lineTo(toX, toY);
      context.lineTo(toX - 3, toY + 2);
      context.stroke();
    } else {
      const midY = (from.bottom + to.top) / 2 - box.top;
      const fromMid = (from.left + from.right) / 2 - box.left;
      const toMid = (to.left + to.right) / 2 - box.left;
      context.moveTo(fromMid, from.bottom - box.top);
      context.lineTo(fromMid, midY);
      context.lineTo(toMid, midY);
      context.lineTo(toMid, to.top - box.top);
      context.stroke();
    }
  }
}

new ResizeObserver(drawFlow).observe($("layer-network"));
$("replay").onclick = () => {
  const replay = ++state.replay;
  const nodes = [...$("layers").children];
  nodes.forEach(node => node.classList.remove("replaying"));
  nodes.forEach((node, i) => setTimeout(() => {
    if (state.replay !== replay) return;
    if (i > 0) nodes[i - 1].classList.remove("replaying");
    node.classList.add("replaying");
    if (i === nodes.length - 1) {
      setTimeout(() => node.classList.remove("replaying"), 220);
    }
  }, i * 110));
};
// Open a single position from the live trace: /step#live=<runtime>;<promptLength>;<id,id,...>
// The ids are the context the model had when it predicted the selected token.
async function openLinked(info) {
  const match = /^#live=(transformers|llama);(\d+);(\d+(?:,\d+)*)$/.exec(location.hash);
  if (!match) return;
  const safeInfo = info && typeof info === "object" && !Array.isArray(info) ? info : {};
  const [, runtime, promptLength, list] = match;
  const ids = list.split(",").map(Number);
  if (runtime === "transformers" && !safeInfo.loaded) {
    setStatus("Load the same checkpoint here to inspect layers for this token.", "error");
    return;
  }
  if (runtime === "llama" && !safeInfo.llama) {
    setStatus("No llama.cpp server is connected to this workspace.", "error");
    return;
  }
  const revision = runtime === "llama" ? safeInfo.llama?.revision : safeInfo.revision;
  await activity("Measuring the pass for token " + ids.length, async () => {
    const data = await trace("step", {
      ids: ids.slice(0, -1), token: ids.at(-1), promptLength: Math.min(Number(promptLength), ids.length),
      revision, runtime
    });
    $("runtime").value = runtime;
    showRuntime();
    const origin = ids.length > Number(promptLength)
      ? "Position " + (ids.length - Number(promptLength)) + " of the live trace, recomputed from the full prefix"
        + " (close probabilities can differ slightly from the cached live run)"
      : "Prompt prefill from the live trace";
    state.frames = [{data, depth: 0, children: [], origin}];
    state.layer = 0;
    showFrame(state.frames[0]);
  });
}

$("example-prompt").onclick = () => {
  if (!$("prompt").value.trim()) $("prompt").value = "Name one planet.";
  $("trace-form").requestSubmit();
};

const STEP_FORM_KEY = "model-clinic-step-form";
const STEP_VIEW_KEY = "model-clinic-step-view";
let stepSaveTimer = 0;

function saveStepperForm() {
  try {
    sessionStorage.setItem(STEP_FORM_KEY, JSON.stringify({
      prompt: $("prompt").value,
      mode: $("prompt-mode").value,
      run: $("run-count").value,
      model: $("trace-model").value,
    }));
  } catch (_) {}
}

function readStepperForm() {
  try {
    const parsed = JSON.parse(sessionStorage.getItem(STEP_FORM_KEY) || "null");
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null;
  }
  catch (_) { return null; }
}

function frameCursor(frame) {
  const path = [];
  function walk(node) {
    if (!node || typeof node !== "object") return false;
    if (node === frame) return true;
    const children = Array.isArray(node.children) ? node.children : [];
    for (let i = 0; i < children.length; i++) {
      path.push(i);
      if (walk(children[i])) return true;
      path.pop();
    }
    return false;
  }
  if (!state.frames.length || !frame || !walk(state.frames[0])) return [];
  return path;
}

function saveStepperView() {
  if (!state.frames.length) return;
  try {
    const payload = JSON.stringify({
      root: state.frames[0], cursor: frameCursor(state.current), layer: state.layer,
    });
    if (payload.length > 4000000) return;
    sessionStorage.setItem(STEP_VIEW_KEY, payload);
  } catch (_) {}
}

function rememberStepper() {
  saveStepperForm();
  clearTimeout(stepSaveTimer);
  stepSaveTimer = setTimeout(saveStepperView, 400);
}

function flattenFrames(frame, into) {
  if (!frame || typeof frame !== "object") return;
  if (!Array.isArray(frame.children)) frame.children = [];
  into.push(frame);
  for (const child of frame.children) flattenFrames(child, into);
}

function restoreStepperView() {
  let data;
  try { data = JSON.parse(sessionStorage.getItem(STEP_VIEW_KEY) || "null"); }
  catch (_) { return false; }
  if (!data || typeof data !== "object" || Array.isArray(data) || !data.root || typeof data.root !== "object") return false;
  if (!normalizeFrameData(data.root.data)) return false;
  const frames = [];
  flattenFrames(data.root, frames);
  state.frames = frames;
  state.layer = finiteNumber(data.layer) ?? 0;
  let frame = data.root;
  for (const index of Array.isArray(data.cursor) ? data.cursor : []) {
    if (!frame.children || !frame.children[index]) break;
    frame = frame.children[index];
  }
  if (!normalizeFrameData(frame.data)) frame = data.root;
  showFrame(frame);
  setStatus("Restored the layer stepper from this tab.");
  return true;
}

$("trace-form").addEventListener("input", saveStepperForm);
$("trace-form").addEventListener("change", saveStepperForm);
$("run-count").addEventListener("input", saveStepperForm);
window.addEventListener("pagehide", () => {
  clearTimeout(stepSaveTimer);
  saveStepperForm();
  saveStepperView();
});

api("trace/info").then(rawInfo => {
  const info = rawInfo && typeof rawInfo === "object" && !Array.isArray(rawInfo) ? rawInfo : {};
  state.info = info;
  state.loaded = !!info.loaded;
  state.device = typeof info.device === "string" && info.device ? info.device : "cpu";
  state.llama = info.llama && typeof info.llama === "object" && !Array.isArray(info.llama) ? info.llama : null;
  setSource(info.source);
  if (info.loaded && !info.chat) $("prompt-mode").value = "raw";
  if (state.llama) {
    const llamaOption = $("runtime").options[1];
    if (llamaOption) llamaOption.textContent = (state.llama.model || "llama.cpp") + " · llama.cpp";
    $("runtime").value = ["transformers", "llama"].includes(info.runtime)
      ? info.runtime : (info.source ? "transformers" : "llama");
    if (info.llamaLabel && llamaOption) llamaOption.textContent = info.llamaLabel;
  }
  showRuntime();
  const saved = readStepperForm();
  if (saved) {
    if (typeof saved.prompt === "string") $("prompt").value = saved.prompt;
    if (typeof saved.run === "string") $("run-count").value = saved.run;
    if (!info.source && typeof saved.model === "string") $("trace-model").value = saved.model;
    const llamaNoChat = $("runtime").value === "llama" && state.llama && !state.llama.chat;
    const hfNoChat = $("runtime").value === "transformers" && info.loaded && !info.chat;
    if (typeof saved.mode === "string" && saved.mode && !llamaNoChat && !hfNoChat) $("prompt-mode").value = saved.mode;
  }
  if (location.hash.startsWith("#live=")) return openLinked(info);
  if (restoreStepperView()) return;
  if (!state.job || (state.job.state !== "running" && state.job.state !== "error")) {
    setStatus(info.source || state.llama ? "Enter a prompt to start a trace."
      : "Choose a model above, then enter a prompt to start a trace.");
  }
}).catch(error => setStatus((error && error.message) || "Request failed", "error"));

// The same scanned model list as the graph; choosing an entry makes it the stepper's model.
ModelPicker.init({
  mode: "run",
  current: () => {
    if (!state.info) return "";
    if ($("runtime").value === "llama" && (state.info.llamaLabel || state.llama)) {
      return state.info.llamaLabel || state.llama.model;
    }
    return shortModelName(state.source);
  },
  onJobUpdate: job => {
    if (!job || typeof job !== "object") return;
    state.job = job;
    renderActiveModel();
    if (job.state === "running") setStatus("Starting " + (job.label || "model") + "…", "busy");
    else if (job.state === "error") setStatus(job.error || "Could not start model.", "error");
  },
  onJobDone: job => {
    if (!job || typeof job !== "object") return;
    if (job.state === "ready") {
      state.job = null;
      setStatus("Ready: " + (job.label || "model"));
      location.reload();
    }
  },
  onPick: async entry => {
    if (!entry || typeof entry !== "object") return;
    const label = entry.label || entry.path || entry.id || "model";
    state.job = {state: "running", label, steps: []};
    renderActiveModel();
    setStatus("Starting " + label + "…");
    await ModelPicker.runModel(entry);
    state.job = null;
    setStatus("Ready: " + label);
    location.reload();
  }
}).catch(error => setStatus((error && error.message) || "Request failed", "error"));
