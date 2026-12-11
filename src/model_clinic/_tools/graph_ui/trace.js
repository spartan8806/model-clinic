"use strict";
// Live token trace. Every value shown here comes from the server's NDJSON
// stream (/api/stream), which reads a real local model. Missing values are
// shown as unavailable; nothing is interpolated, animated or invented.

const $ = id => document.getElementById(id);
const KEY = MC.key();

const S = {
  meta: null, prompt: [], tokens: [], done: null, info: null, job: null,
  promptText: "",
  queue: [], controller: null, running: false, paused: false, follow: true,
  pausedAnomaly: false, streamId: null,
  pinned: null, current: null, matches: null, imported: false,
  counts: {thinking: 0, answer: 0, marker: 0}, frame: 0,
};
let streamCounter = 0;
function newStreamId() {
  streamCounter += 1;
  return "stream-" + Date.now() + "-" + streamCounter;
}
const NA = '<span class="na">unavailable</span>';

// ---------------------------------------------------------------- helpers (shared: common.js)
function setStatus(text, kind = "") {
  MC.setDotStatus($("dot"), $("status"), text, kind);
}
const esc = MC.esc;
const fmt = MC.fmt;
const pct = MC.pct;
const visible = MC.visible;
function or(value, fallback = NA) { return value === null || value === undefined ? fallback : esc(value); }
const api = (action, data = {}) => MC.api(action, data);

// ---------------------------------------------------------------- buckets
const probBucket = MC.probBucket;
const entropyBucket = MC.entropyBucket;
function thresholds() {
  return {low: Number($("low-p").value) || 0, high: Number($("high-h").value) || 0};
}
function isLow(t, th) { return t.prob !== null && t.prob !== undefined && t.prob < th.low; }
function isHigh(t, th) { return t.entropy !== null && t.entropy !== undefined && t.entropy > th.high; }

// ---------------------------------------------------------------- rendering
function tokenNode(t, key) {
  return MC.tokenSpan(t, {k: key}, {visibleSpace: true});
}

function paneFor(t) {
  if (t.phase === "thinking") return $("thinking-tokens");
  if (t.phase === "answer") return $("answer-tokens");
  // markers sit at the edge of the thinking pane, where the model wrote them
  return $("thinking-tokens");
}

function renderPrompt() {
  const frag = document.createDocumentFragment();
  S.prompt.forEach((t, i) => frag.append(tokenNode(t, "p" + i)));
  $("prompt-tokens").replaceChildren(frag);
  $("prompt-count").textContent = S.prompt.length + " tokens";
}

function flush() {
  S.frame = 0;
  if (S.paused || !S.queue.length) { updateStats(); return; }
  const th = thresholds();
  const frags = new Map();
  for (const t of S.queue.splice(0)) {
    const pane = paneFor(t);
    if (!frags.has(pane)) frags.set(pane, document.createDocumentFragment());
    const node = tokenNode(t, "g" + t.i);
    if (isLow(t, th)) node.classList.add("low");
    if (isHigh(t, th)) node.classList.add("high");
    if (t.anomaly) node.classList.add("anomaly");
    if (S.matches && matches(t, $("search").value.trim())) node.classList.add("match");
    t.node = node;
    frags.get(pane).append(node);
  }
  for (const [pane, frag] of frags) {
    pane.append(frag);
    if (S.follow) pane.scrollTop = pane.scrollHeight;
  }
  if (S.matches) runSearch(false);
  updateStats();
}
function schedule() {
  if (!S.frame) S.frame = requestAnimationFrame(flush);
}

function updateStats() {
  const gen = S.tokens.length;
  const first = S.tokens[0], last = S.tokens[gen - 1];
  const parts = [];
  parts.push("<span>Prompt <b>" + S.prompt.length + "</b></span>");
  parts.push("<span>Thinking <b>" + S.counts.thinking + "</b></span>");
  parts.push("<span>Answer <b>" + S.counts.answer + "</b></span>");
  if (S.counts.marker) parts.push("<span>Markers <b>" + S.counts.marker + "</b></span>");
  if (first) parts.push("<span>First token <b>" + (first.t / 1000).toFixed(2) + " s</b></span>");
  if (gen > 1 && last.t > first.t) {
    parts.push("<span>Speed <b>" + ((gen - 1) / ((last.t - first.t) / 1000)).toFixed(1) + " tok/s</b></span>");
  }
  const th = thresholds();
  const low = S.tokens.filter(t => isLow(t, th)).length;
  const high = S.tokens.filter(t => isHigh(t, th)).length;
  parts.push("<span>Low-confidence <b>" + low + "</b></span>");
  parts.push("<span>High-entropy <b>" + high + "</b></span>");
  if (S.paused && S.queue.length) parts.push("<span><b>" + S.queue.length + "</b> buffered while paused</span>");
  if (S.done) parts.push("<span>Stop: <b>" + esc(S.done.stop ?? "unknown") + "</b></span>");
  $("stats").innerHTML = parts.join("");
  $("thinking-count").textContent = S.counts.thinking ? S.counts.thinking + " tokens" : "";
  $("answer-count").textContent = S.counts.answer ? S.counts.answer + " tokens" : "";
}

function recount() {
  S.counts = {thinking: 0, answer: 0, marker: 0};
  for (const t of S.tokens) S.counts[t.phase] = (S.counts[t.phase] || 0) + 1;
}

function renderGenerated() {
  const th = thresholds();
  const frags = new Map();
  for (const t of S.tokens) {
    const pane = paneFor(t);
    if (!frags.has(pane)) frags.set(pane, document.createDocumentFragment());
    const node = tokenNode(t, "g" + t.i);
    if (isLow(t, th)) node.classList.add("low");
    if (isHigh(t, th)) node.classList.add("high");
    if (t.anomaly) node.classList.add("anomaly");
    t.node = node;
    frags.get(pane).append(node);
  }
  for (const id of ["thinking-tokens", "answer-tokens"]) {
    const pane = $(id);
    pane.replaceChildren(frags.get(pane) || document.createDocumentFragment());
    if (S.follow) pane.scrollTop = pane.scrollHeight;
  }
  updateStats();
}

function legend() {
  const mode = $("color").value;
  const box = $("legend");
  box.replaceChildren();
  const shared = MC.legendRows(mode);
  if (shared) {
    box.append(document.createTextNode(shared.label + ": "));
    for (const [label, bucket] of shared.rows) {
      const swatch = document.createElement("i");
      swatch.className = "mc-swatch";
      swatch.style.background = MC.LEGEND_COLORS[bucket];
      if (MC.LEGEND_COLORS[bucket] === "transparent") swatch.style.boxShadow = "inset 0 0 0 1px #3a4458";
      box.append(swatch, document.createTextNode(label));
    }
    if (mode === "entropy" && S.meta && S.meta.backend === "llama.cpp") {
      box.append(document.createTextNode(" · llama.cpp: lower bound from top-k"));
    }
    return;
  }
  box.innerHTML = '<span style="color:var(--think)">■ thinking</span> <span style="color:var(--answer)">■ answer</span> <span style="color:#d9c8ff">■ reasoning markers</span>';
}

// ---------------------------------------------------------------- inspector
function tokenFromKey(key) {
  if (!key) return null;
  return key[0] === "p" ? S.prompt[Number(key.slice(1))] : S.tokens[Number(key.slice(1))];
}

function inspect(t) {
  if (!t) return;
  const backend = S.meta ? S.meta.backend : "";
  const prev = t.phase !== "prompt" && t.i > 0 ? S.tokens[t.i - 1] : null;
  const gid = t.id;
  MC.renderTokenInspector($("inspector"), t, {
    backend,
    prev,
    promptUnavailableNote: backend === "llama.cpp" ? "llama.cpp does not report prompt-token probabilities" : undefined,
    noTopNote: (t.phase !== "prompt" || backend !== "llama.cpp")
      ? (t.i === 0 && t.phase === "prompt" ? "The first prompt token has no prefix to predict it from." : "No alternatives reported.")
      : "",
    noLensNote: t.phase !== "prompt"
      ? "Logit lens: " + (backend === "llama.cpp"
        ? "unavailable over llama.cpp (no hidden states). Use a Hugging Face checkpoint."
        : "off for this run. Tick Logit lens before starting.")
      : "",
    onOpenStep: layerLink(t),
    stepLinkNote: " (layers and attention in the Layer stepper)",
    onOpenGraph: (backend === "transformers" && Number.isInteger(gid)) ? "/#" + gid : null,
    onFork: forkable(t) ? token => forkFromToken(token, null, false) : undefined,
    onForceAlt: forkable(t) ? (token, alt) => forkFromToken(token, alt, false) : undefined,
    onBanToken: forkable(t) ? token => forkFromToken(token, null, true) : undefined,
    onCloseThinking: forkable(t) ? token => forkFromToken(token, null, false, true) : undefined,
    onInsertText: forkable(t) ? (token, text) => forkFromToken(token, null, false, false, text) : undefined,
  });
}

function forkable(t) {
  return t.phase !== "prompt" && !S.imported && !S.running && Boolean(S.meta);
}

// Link to the Layer stepper for the context the model had when it chose token ``t``.
function layerLink(t) {
  if (!S.meta || S.imported || !S.prompt.length) return null;
  const runtime = S.meta.backend === "llama.cpp" ? "llama" : "transformers";
  const prompt = S.prompt.map(p => p.id);
  const before = t.phase === "prompt" ? prompt.slice(0, t.i) : [...prompt, ...S.tokens.slice(0, t.i).map(g => g.id)];
  if (!before.length || before.length > 4096 || before.some(id => !Number.isInteger(id))) return null;
  const promptLength = t.phase === "prompt" ? before.length : prompt.length;
  return "/step#live=" + runtime + ";" + promptLength + ";" + before.join(",");
}

function select(key, pin) {
  const t = tokenFromKey(key);
  if (!t) return;
  document.querySelectorAll(".tok.sel").forEach(n => n.classList.remove("sel"));
  const node = document.querySelector('.tok[data-k="' + key + '"]');
  if (node) node.classList.add("sel");
  if (pin) { S.pinned = key; $("pin").textContent = "· pinned"; }
  S.current = key;
  inspect(t);
}
document.addEventListener("mouseover", e => {
  const node = e.target.closest(".tok");
  if (node && !S.pinned) inspect(tokenFromKey(node.dataset.k));
});
document.addEventListener("click", e => {
  const node = e.target.closest(".tok");
  if (node) select(node.dataset.k, true);
});
document.addEventListener("keydown", e => {
  if (e.target.matches("input, textarea, select")) return;
  if (e.key === "Escape") { S.pinned = null; $("pin").textContent = ""; document.querySelectorAll(".tok.sel").forEach(n => n.classList.remove("sel")); }
  if (e.key === "n") jump(1);
  if (e.key === "N") jump(-1);
  if (e.key === " " && S.running) { e.preventDefault(); togglePause(); }
});

// ---------------------------------------------------------------- search & jump
function matches(t, q) {
  if (!q) return false;
  if (/^#\d+$/.test(q)) return t.id === Number(q.slice(1));
  return (t.text ?? "").toLowerCase().includes(q.toLowerCase());
}
function runSearch(scrollToFirst) {
  const q = $("search").value.trim();
  const all = [...S.prompt, ...S.tokens];
  const on = Boolean(q);
  $("panes").classList.toggle("searching", on);
  $("prompt-pane").classList.toggle("searching", on);
  S.matches = on ? [] : null;
  for (const t of all) {
    const node = t.node || document.querySelector('.tok[data-k="' + keyOf(t) + '"]');
    const hit = on && matches(t, q);
    if (node) node.classList.toggle("match", hit);
    if (hit) S.matches.push(keyOf(t));
  }
  if (on) $("jump-kind").value = "match";
  updateJumpCount();
  if (scrollToFirst && S.matches && S.matches.length) jumpTo(S.matches[0]);
}
function keyOf(t) { return (t.phase === "prompt" ? "p" : "g") + t.i; }
function jumpList() {
  const kind = $("jump-kind").value, th = thresholds();
  if (kind === "match") return S.matches || [];
  const test = {low: t => isLow(t, th), high: t => isHigh(t, th), alt: t => t.rank !== 1 && t.top && t.top.length > 0}[kind];
  return S.tokens.filter(test).map(keyOf);
}
function updateJumpCount() {
  const list = jumpList();
  $("jump-count").textContent = list.length ? list.length + " found" : ($("search").value || $("jump-kind").value !== "match" ? "none" : "");
}
function order(key) { return key[0] === "p" ? Number(key.slice(1)) : 1e9 + Number(key.slice(1)); }
function jumpTo(key) {
  if (key[0] === "p") $("prompt-pane").open = true;
  setFollow(false);
  if (S.paused) togglePause();
  select(key, true);
  const node = document.querySelector('.tok[data-k="' + key + '"]');
  if (node) node.scrollIntoView({block: "center"});
}
function jump(direction) {
  const list = jumpList();
  if (!list.length) { updateJumpCount(); return; }
  const here = S.current ? order(S.current) : -1;
  let target;
  if (direction > 0) target = list.find(k => order(k) > here) ?? list[0];
  else target = [...list].reverse().find(k => order(k) < here) ?? list[list.length - 1];
  jumpTo(target);
  $("jump-count").textContent = (list.indexOf(target) + 1) + " / " + list.length;
}
let searchTimer = 0;
$("search").oninput = () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => runSearch(true), 150); };
$("search").onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); jump(e.shiftKey ? -1 : 1); } };
$("jump-kind").onchange = updateJumpCount;
$("prev").onclick = () => jump(-1);
$("next").onclick = () => jump(1);
function reflag() {
  const th = thresholds();
  for (const t of S.tokens) if (t.node) {
    t.node.classList.toggle("low", isLow(t, th));
    t.node.classList.toggle("high", isHigh(t, th));
  }
  updateStats(); updateJumpCount();
}
$("low-p").oninput = reflag;
$("high-h").oninput = reflag;

// ---------------------------------------------------------------- view controls
function setFollow(on) {
  S.follow = on;
  $("follow").setAttribute("aria-pressed", String(on));
  if (on) for (const id of ["thinking-tokens", "answer-tokens"]) $(id).scrollTop = $(id).scrollHeight;
}
function togglePause() {
  S.paused = !S.paused;
  $("pause").setAttribute("aria-pressed", String(S.paused));
  $("pause").textContent = S.paused ? "Resume view" : "Pause view";
  if (!S.paused) schedule();
  updateStats();
}
$("follow").onclick = () => setFollow(!S.follow);
$("pause").onclick = togglePause;
for (const id of ["thinking-tokens", "answer-tokens"]) {
  // Scrolling up by hand stops auto-scroll; it does not stop generation.
  $(id).addEventListener("wheel", e => { if (e.deltaY < 0 && S.follow) setFollow(false); }, {passive: true});
}
function applyColor() {
  const mode = $("color").value;
  for (const el of [$("panes"), $("prompt-pane")]) {
    el.classList.remove("color-prob", "color-entropy", "color-phase");
    el.classList.add("color-" + mode);
  }
  legend();
}
$("color").onchange = () => { applyColor(); saveTraceForm(); };
function applyLayout() {
  $("panes").classList.toggle("split", $("layout").value === "split");
  $("panes").classList.toggle("stack", $("layout").value === "stack");
}
$("layout").onchange = () => { applyLayout(); saveTraceForm(); };

// ---------------------------------------------------------------- run
function reset() {
  Object.assign(S, {meta: null, prompt: [], tokens: [], done: null, queue: [], pinned: null,
                    promptText: "", pausedAnomaly: false,
                    current: null, matches: null, imported: false, counts: {thinking: 0, answer: 0, marker: 0}});
  $("anomaly-resume").hidden = true;
  for (const id of ["prompt-tokens", "thinking-tokens", "answer-tokens"]) $(id).replaceChildren();
  $("inspector").innerHTML = '<p class="muted">Hover a token to preview it. Click to pin. Esc unpins.</p>';
  $("pin").textContent = "";
  $("measured").innerHTML = "<dt>—</dt><dd>Waiting for the backend…</dd>";
  setFollow(true);
  if (S.paused) togglePause();
  updateStats();
}

function showMeta(meta) {
  S.meta = meta;
  S.promptText = meta.promptText || "";
  const m = meta.measured || {};
  const rows = [
    ["Backend", meta.backend + (meta.device ? " · " + meta.device : "") + (meta.dtype ? " · " + meta.dtype : "")],
    ["Model", meta.model],
    ["Probabilities", m.probabilities],
    ["Entropy", m.entropy],
    ["Prompt log-probs", m.promptLogprobs ? "yes (measured)" : "not available from this backend"],
    ["Logit lens", m.lens ? "on (" + (meta.layers ?? "?") + " layers + embeddings)" : "off / unavailable"],
    ["Steering", m.steering ? "layers " + (m.steering.layers ?? []).join(",") + " x " + (m.steering.strength ?? "?") : "off"],
    ["Sampling", Object.entries(meta.settings || {}).filter(([k]) => ["temperature", "top_p", "seed", "max_tokens", "thinking", "thinking_level", "mode", "anomaly_factor"].includes(k))
      .map(([k, v]) => k + "=" + (v === null ? "default" : v)).join(", ")],
  ];
  $("measured").innerHTML = rows.map(([k, v]) => "<dt>" + k + "</dt><dd>" + esc(v ?? "—") + "</dd>").join("");
  $("badge").textContent = meta.model + " · " + meta.backend + (S.imported ? " · imported file" : "");
  legend();
}

function handle(event) {
  if (event.type === "status") setStatus(event.message, "live");
  else if (event.type === "meta") showMeta(event);
  else if (event.type === "prompt") { S.prompt = event.tokens; renderPrompt(); }
  else if (event.type === "token") {
    S.tokens.push(event);
    S.counts[event.phase] = (S.counts[event.phase] || 0) + 1;
    S.queue.push(event);
    if (S.running) setStatus("Generating… " + S.tokens.length + " tokens", "live");
    schedule();
  } else if (event.type === "anomaly") {
    S.anomaly = event;
    setStatus("Anomaly stop at token #" + event.i + ": entropy "
      + Number(event.entropy).toFixed(2) + " vs baseline "
      + Number(event.baseline).toFixed(2) + " (x" + event.factor + ")", "error");
    const node = document.querySelector('.tok[data-k="g' + event.i + '"]');
    if (node) node.classList.add("anomaly");
    if ($("anomaly-pause").checked) {
      S.pausedAnomaly = true;
      $("anomaly-resume").hidden = false;
    }
  } else if (event.type === "done") {
    S.done = event;
    S.pausedAnomaly = false;
    $("anomaly-resume").hidden = true;
    const timings = event.backendTimings || {};
    const extra = timings.predicted_per_second
      ? " · backend " + timings.predicted_per_second.toFixed(1) + " tok/s" : "";
    const cacheTotal = (timings.cache_n || 0) + (timings.prompt_n || 0);
    const cacheHit = cacheTotal > 0 && timings.cache_n !== undefined
      ? " · KV cache " + Math.round((timings.cache_n || 0) / cacheTotal * 100) + "% hit (" + timings.cache_n + "/" + cacheTotal + ")" : "";
    setStatus("Done · " + event.tokens + " tokens · stop: " + (event.stop ?? "unknown") + " · " + (event.elapsedMs / 1000).toFixed(1) + " s" + extra + cacheHit);
    saveTraceView();
  } else if (event.type === "error") {
    S.pausedAnomaly = false;
    $("anomaly-resume").hidden = true;
    throw Error(event.message);
  }
}

function thinkingPayload() {
  const value = $("mode").value === "raw" ? "default" : $("thinking").value;
  return MC.thinkingPayload(value);
}

function steeringSettings() {
  const path = $("steer-path").value.trim();
  if (!path) return {};
  if ($("runtime").value === "llama") {
    throw Error("Steering needs hidden-state access; use the transformers backend.");
  }
  let layers = [];
  const rawLayers = $("steer-layers").value.trim();
  if (rawLayers) {
    layers = rawLayers.split(",").map(s => s.trim()).filter(Boolean).map(Number);
    if (layers.some(v => !Number.isInteger(v) || v < 0)) {
      throw Error("Steering layers must be comma-separated non-negative layer numbers.");
    }
  }
  const rawStrength = $("steer-strength").value;
  const strength = rawStrength === "" ? 1.0 : Number(rawStrength);
  if (!Number.isFinite(strength)) {
    throw Error("Steering strength must be a finite number.");
  }
  return {steering_path: path, steering_layers: layers, steering_strength: strength};
}

function anomalySettings() {
  const raw = $("anomaly-factor").value.trim();
  if (!raw) {
    if ($("anomaly-pause").checked) {
      throw Error("Pause on anomaly needs an anomaly stop factor (1-1000).");
    }
    return {};
  }
  if ($("runtime").value === "llama") {
    throw Error("Anomaly stop needs exact entropy; use the transformers backend.");
  }
  const factor = Number(raw);
  if (!Number.isFinite(factor) || factor < 1 || factor > 1000) {
    throw Error("Anomaly stop factor must be a number between 1 and 1000.");
  }
  if (!$("anomaly-pause").checked) return {anomaly_factor: factor};
  if (!S.streamId) S.streamId = newStreamId();
  return {anomaly_factor: factor, anomaly_pause: true, stream_id: S.streamId};
}

function settings() {
  const num = id => $(id).value === "" ? null : Number($(id).value);
  const thinking = thinkingPayload();
  return {
    runtime: $("runtime").value, source: $("source").value.trim(), prompt: $("prompt").value,
    mode: $("mode").value, thinking: thinking.thinking, thinking_level: thinking.thinking_level,
    max_tokens: num("max-tokens"),
    top_k: num("topk"), temperature: num("temperature"), seed: num("seed"), top_p: num("top-p"),
    lens: $("runtime").value === "transformers" && $("lens").checked,
    ...steeringSettings(),
    ...anomalySettings(),
  };
}

async function start(event) {
  event.preventDefault();
  if (S.running) return;
  if ($("runtime").value === "transformers" && !$("source").value.trim() && !(S.info && S.info.loaded)) {
    setStatus("Choose a model first (click Choose model above).", "error");
    if ($("choose-model-btn")) $("choose-model-btn").focus();
    return;
  }
  reset();
  try { sessionStorage.removeItem(TRACE_VIEW_KEY); } catch (_) {}
  S.streamId = newStreamId();
  S.running = true;
  S.controller = new AbortController();
    $("start").disabled = true; $("stop").disabled = false; $("export").disabled = true;
    if ($("open-graph")) $("open-graph").disabled = true;
    setStatus("Starting…", "live");
  try {
    await MC.streamNdjson("/api/stream", settings(), {
      signal: S.controller.signal,
      onRecord: record => handle(record),
    });
    if (!S.done) setStatus("Stream ended without a done record (" + S.tokens.length + " tokens)", "error");
  } catch (error) {
    if (error.name === "AbortError") setStatus("Stopped by you after " + S.tokens.length + " tokens.");
    else setStatus(error.message, "error");
  } finally {
    S.running = false;
    S.pausedAnomaly = false;
    $("anomaly-resume").hidden = true;
    $("start").disabled = false; $("stop").disabled = true;
    $("export").disabled = !S.tokens.length && !S.prompt.length;
    if ($("open-graph")) $("open-graph").disabled = !S.tokens.length;
    schedule();
  }
}
$("run-form").onsubmit = start;
$("stop").onclick = () => {
  // A paused generator blocks server-side until resumed; release it first so
  // the stream can terminate instead of hanging on the aborted connection.
  if (S.pausedAnomaly && S.streamId) {
    api("stream/resume", {stream_id: S.streamId}).catch(() => {});
  }
  if (S.controller) S.controller.abort();
};
$("anomaly-resume").onclick = async () => {
  const btn = $("anomaly-resume");
  btn.disabled = true;
  try {
    await api("stream/resume", {stream_id: S.streamId});
    S.pausedAnomaly = false;
    btn.hidden = true;
    btn.disabled = false;
    setStatus("Resumed…", "live");
  } catch (error) {
    btn.disabled = false;
    setStatus(error.message, "error");
  }
};

// ---------------------------------------------------------------- fork / edit thinking
// Fork the live trace at a generated token: keep everything before it, then
// re-stream the continuation with the model forced onto an alternative, the
// token banned, or the original token kept. The tail is replaced in place;
// the original continuation is not retained here (the chat page keeps it as
// the previous turn). The fork stream is ephemeral server-side, so the stored
// last trace is not overwritten with a prefix-labelled capture.
async function forkFromToken(t, forcedAlt, banned, closeThinking = false, insertText = "") {
  if (S.running || S.imported || !t || t.phase === "prompt" || !S.meta) return;
  const expected = S.meta.backend === "llama.cpp" ? "llama" : "transformers";
  if ($("runtime").value && $("runtime").value !== expected) {
    setStatus("This token came from " + S.meta.backend + ". Switch back to that backend to fork it.", "error");
    return;
  }
  const tokIndex = S.tokens.findIndex(x => x.i === t.i);
  if (tokIndex < 0) return;
  const forced = forcedAlt && Number.isInteger(forcedAlt.id) ? forcedAlt : null;
  if ((forced || banned) && !Number.isInteger(t.id)) {
    setStatus("This token has no id to fork from.", "error");
    return;
  }
  const source = $("source").value.trim() || (S.info && S.info.source) || "";
  if (expected === "transformers" && !source && !(S.info && S.info.loaded)) {
    setStatus("Choose a model first (click Choose model above).", "error");
    return;
  }
  const keep = forced || banned ? tokIndex : tokIndex + 1;
  const kept = S.tokens.slice(0, keep);
  const prefixIds = [...S.prompt.map(x => x.id), ...kept.map(x => x.id),
                     ...(forced ? [forced.id] : [])];
  if (!prefixIds.length || prefixIds.some(id => !Number.isInteger(id) || id < 0)) {
    setStatus("No token ids to continue from.", "error");
    return;
  }
  const promptText = S.promptText || S.prompt.map(x => x.text || "").join("");
  const prefixText = promptText + kept.map(x => x.text || "").join("")
    + (forced ? forced.text || "" : "");
  const suffix = insertText ? String(insertText)
    : closeThinking ? MC.closeMarkerFor(prefixText) + "\n\n" : "";
  S.tokens.length = keep;
  if (forced) {
    S.tokens.push({
      type: "token", i: keep, id: forced.id, text: forced.text || "",
      phase: t.phase, logprob: null, prob: null, entropy: null, top: [], forced: true,
      t: kept.length ? kept[kept.length - 1].t || 0 : 0,
    });
  }
  S.done = null;
  S.streamId = newStreamId();
  S.pausedAnomaly = false;
  $("anomaly-resume").hidden = true;
  S.queue.length = 0;
  S.matches = null;
  $("search").value = "";
  recount();
  renderGenerated();
  updateJumpCount();
  const baseIndex = S.tokens.length;
  S.running = true;
  S.controller = new AbortController();
  $("start").disabled = true; $("stop").disabled = false; $("export").disabled = true;
  if ($("open-graph")) $("open-graph").disabled = true;
  setStatus(banned ? "Forking before token #" + t.i + " with it banned…"
    : insertText ? "Forking from token #" + t.i + " with inserted text…"
    : closeThinking ? "Closing thinking after token #" + t.i + " and forking…"
    : "Forking from token #" + t.i + "…", "live");
  try {
    await MC.streamNdjson("/api/stream", {
      ...settings(),
      runtime: expected, source, prompt: "",
      prefix_ids: prefixIds, prefix_text: prefixText, suffix,
      logit_bias: banned ? [[t.id, false]] : [],
      mode: "raw", kind: "trace", ephemeral: true, lens: false,
    }, {
      signal: S.controller.signal,
      onRecord: record => {
        if (record.type === "meta" || record.type === "prompt") return;
        if (record.type === "token") record = {...record, i: baseIndex + record.i};
        if (record.type === "done") record = {...record, tokens: baseIndex + (record.tokens || 0)};
        handle(record);
      },
    });
    if (!S.done) setStatus("Fork stream ended without a done record (" + S.tokens.length + " tokens)", "error");
  } catch (error) {
    if (error.name === "AbortError") setStatus("Fork stopped by you after " + S.tokens.length + " tokens.");
    else setStatus(error.message, "error");
  } finally {
    S.running = false;
    S.pausedAnomaly = false;
    $("anomaly-resume").hidden = true;
    S.controller = null;
    $("start").disabled = false; $("stop").disabled = true;
    $("export").disabled = !S.tokens.length && !S.prompt.length;
    if ($("open-graph")) $("open-graph").disabled = !S.tokens.length;
    schedule();
    saveTraceView();
    const cur = tokenFromKey(S.current);
    if (cur) inspect(cur);
  }
}

// ---------------------------------------------------------------- export / import
function strip(t) { const {node, ...rest} = t; return rest; }
$("export").onclick = () => {
  const data = {
    format: "model-clinic-trace/1", exported: new Date().toISOString(),
    meta: S.meta, done: S.done, prompt: S.prompt, tokens: S.tokens.map(strip),
  };
  const blob = new Blob([JSON.stringify(data, null, 1)], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "trace-" + new Date().toISOString().replace(/[:.]/g, "-") + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$("import").onchange = async () => {
  const file = $("import").files[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    if (data.format !== "model-clinic-trace/1") throw Error("Not a model-clinic trace file.");
    reset();
    S.imported = true;
    if (data.meta) showMeta(data.meta);
    S.prompt = data.prompt || []; renderPrompt();
    for (const t of data.tokens || []) handle(t);
    if (data.done) handle(data.done);
    $("export").disabled = false;
    if ($("open-graph")) $("open-graph").disabled = !S.tokens.length;
    setStatus("Opened " + file.name + " (recorded trace, not live)");
  } catch (error) { setStatus(error.message, "error"); }
  $("import").value = "";
};
if ($("open-graph")) {
  $("open-graph").onclick = async () => {
    if (!S.tokens.length) return;
    try {
      const runtime = $("runtime").value;
      const modelPath = (runtime === "llama" && S.info && S.info.llama && S.info.llama.path)
        || (S.info && S.info.source) || "";
      const label = (runtime === "llama" && S.info && S.info.llamaLabel)
        || (S.info && S.info.source) || "";
      await api("trace/save", {
        runtime,
        modelPath,
        label,
        meta: S.meta,
        prompt: S.prompt,
        tokens: S.tokens.map(strip),
        done: S.done,
      });
      location.href = "/?trace=1";
    } catch (error) {
      setStatus(error.message, "error");
    }
  };
}

// ---------------------------------------------------------------- boot
function shortModelName(source) {
  if (!source) return "";
  const cached = source.match(/models--([^\\/]+?)--([^\\/]+)/);
  if (cached) return cached[1] + "/" + cached[2];
  return /[\\/]/.test(source) ? source.split(/[\\/]+/).filter(Boolean).pop() : source;
}

function renderActiveModel() {
  const nameEl = $("active-model-name");
  const metaEl = $("active-model-meta");
  const btn = $("choose-model-btn");
  if (!nameEl || !metaEl || !btn) return;
  metaEl.className = "model-card-meta";
  if (S.job && S.job.state === "running") {
    const steps = S.job.steps || [];
    nameEl.textContent = S.job.label;
    metaEl.textContent = "Starting · " + (steps[steps.length - 1] || "preparing…");
    metaEl.className = "model-card-meta live";
    btn.textContent = "View progress…";
    $("badge").textContent = "Starting " + S.job.label + "…";
  } else if (S.job && S.job.state === "error") {
    nameEl.textContent = S.job.label + " (failed)";
    metaEl.textContent = S.job.error || "Could not start model.";
    metaEl.className = "model-card-meta err";
    btn.textContent = "Choose model…";
  } else if ($("runtime").value === "llama" && S.info && S.info.llama) {
    nameEl.textContent = S.info.llamaLabel || S.info.llama.model;
    metaEl.textContent = "llama.cpp · context " + (S.info.llama.limit ?? "?");
    btn.textContent = "Switch model…";
  } else if (S.info && S.info.loaded) {
    nameEl.textContent = shortModelName(S.info.source);
    metaEl.textContent = "transformers · " + (S.info.device || "cpu");
    btn.textContent = "Switch model…";
  } else if ($("source").value.trim()) {
    nameEl.textContent = shortModelName($("source").value.trim());
    metaEl.textContent = "Hugging Face (loads on Start) · " + ((S.info && S.info.device) || "cpu");
    btn.textContent = "Choose model…";
  } else {
    nameEl.textContent = "No model selected";
    metaEl.textContent = "Pick a model locally or on the configured SSH host to start";
    btn.textContent = "Choose model…";
  }
  if (window.ModelPicker && ModelPicker.button) ModelPicker.label();
}

const TRACE_FORM_KEY = "model-clinic-trace-form";
const TRACE_VIEW_KEY = "model-clinic-trace-view";
const TRACE_FIELDS = ["prompt", "mode", "thinking", "max-tokens", "topk", "temperature", "seed", "top-p", "source", "color", "layout", "low-p", "high-h", "steer-path", "steer-layers", "steer-strength", "anomaly-factor"];
let savedTraceMode = null;

function saveTraceForm() {
  const data = {lens: $("lens").checked, anomalyPause: $("anomaly-pause").checked, follow: S.follow};
  for (const id of TRACE_FIELDS) data[id] = $(id).value;
  try { sessionStorage.setItem(TRACE_FORM_KEY, JSON.stringify(data)); } catch (_) {}
}

function restoreTraceForm() {
  let data;
  try { data = JSON.parse(sessionStorage.getItem(TRACE_FORM_KEY) || "null"); } catch (_) { return; }
  if (!data) return;
  let thinking = typeof data.thinking === "string" ? data.thinking : "default";
  const oldLevel = data["thinking-level"];
  if (typeof oldLevel === "string" && oldLevel !== "default" && oldLevel !== "off" && oldLevel !== "none" && thinking !== "off") {
    thinking = oldLevel;
  }
  for (const id of TRACE_FIELDS) if (id !== "thinking" && typeof data[id] === "string") $(id).value = data[id];
  $("thinking").value = thinking;
  if (typeof data.lens === "boolean") $("lens").checked = data.lens;
  if (typeof data.anomalyPause === "boolean") $("anomaly-pause").checked = data.anomalyPause;
  savedTraceMode = data.mode || null;
  applyColor();
  applyLayout();
  if (data.follow === false) setFollow(false);
}

function saveTraceView() {
  if (!S.tokens.length && !(S.prompt || []).length) return;
  const data = {
    format: "model-clinic-trace/1",
    meta: S.meta,
    done: S.done,
    prompt: (S.prompt || []).map(strip),
    tokens: S.tokens.map(strip),
  };
  try { sessionStorage.setItem(TRACE_VIEW_KEY, JSON.stringify(data)); } catch (_) {}
}

function restoreTraceView() {
  let data;
  try { data = JSON.parse(sessionStorage.getItem(TRACE_VIEW_KEY) || "null"); } catch (_) { return false; }
  if (!data || data.format !== "model-clinic-trace/1") return false;
  if (!(data.tokens || []).length && !(data.prompt || []).length) return false;
  const follow = S.follow;
  reset();
  if (data.meta) showMeta(data.meta);
  S.prompt = data.prompt || [];
  renderPrompt();
  for (const token of data.tokens || []) handle(token);
  if (data.done) handle(data.done);
  else setStatus("Restored " + S.tokens.length + " tokens from this tab.");
  $("export").disabled = false;
  if ($("open-graph")) $("open-graph").disabled = !S.tokens.length;
  if (!follow) setFollow(false);
  return true;
}

const LEVEL_LABELS = MC.LEVEL_LABELS;
const levelLabel = MC.levelLabel;

function applyThinkingLevels() {
  const select = $("thinking");
  const current = select.value;
  const reported = $("runtime").value === "llama" && S.info && S.info.llama ? S.info.llama.thinkingLevels
    : ($("runtime").value === "transformers" ? ["minimal", "low", "medium", "high"] : null);
  const skip = new Set(["default", "on", "off", "none"]);
  // Only list efforts the connected template accepted. An unconfirmed name is what
  // made /apply-template return HTTP 500.
  const options = [new Option("Default", "default"), new Option("Off", "off"), new Option("On", "on")];
  if (Array.isArray(reported)) {
    for (const level of reported) if (!skip.has(level)) options.push(new Option(levelLabel(level), level));
  }
  select.replaceChildren(...options);
  select.value = [...select.options].some(option => option.value === current) ? current : "default";
  syncThinkingControls();
}

function syncThinkingControls() {
  const raw = $("mode").value === "raw";
  $("thinking").disabled = raw;
  $("thinking").title = raw
    ? "Thinking applies to the chat template. Switch Format to Chat."
    : "Default leaves the template alone. Off disables thinking. A level turns thinking on at that effort.";
}

function showRuntime() {
  const hf = $("runtime").value === "transformers";
  if ($("manual-hf")) $("manual-hf").hidden = !hf;
  $("source-row").hidden = !hf;
  $("lens-row").style.visibility = hf ? "visible" : "hidden";
  if ($("steer-controls")) $("steer-controls").style.visibility = hf ? "visible" : "hidden";
  applyThinkingLevels();
  if (!hf && S.info && S.info.llama) {
    $("badge").textContent = S.info.llama.model + " · llama.cpp (already loaded)";
    if (!S.info.llama.chat) $("mode").value = "raw";
  } else if (hf) {
    $("badge").textContent = S.info && S.info.loaded ? S.info.source + " · transformers · " + S.info.device : "No checkpoint loaded yet · " + (S.info ? S.info.device : "");
  }
  const chatOk = hf || (S.info && S.info.llama && S.info.llama.chat);
  if (chatOk && savedTraceMode) $("mode").value = savedTraceMode;
  syncThinkingControls();
  renderActiveModel();
}
$("runtime").onchange = showRuntime;
$("mode").addEventListener("change", () => { syncThinkingControls(); saveTraceForm(); });
$("thinking").addEventListener("change", () => { syncThinkingControls(); saveTraceForm(); });
$("run-form").addEventListener("input", saveTraceForm);
$("run-form").addEventListener("change", saveTraceForm);
for (const id of ["low-p", "high-h"]) $(id).addEventListener("input", saveTraceForm);
restoreTraceForm();
syncThinkingControls();
window.addEventListener("pagehide", () => { saveTraceForm(); saveTraceView(); });
if ($("source")) $("source").oninput = renderActiveModel;
if ($("choose-model-btn")) {
  $("choose-model-btn").onclick = e => {
    e.stopPropagation();
    if (window.ModelPicker) ModelPicker.open();
  };
}
api("trace/info").then(info => {
  S.info = info;
  const options = [];
  if (info.llama) options.push(new Option(info.llama.model + " · llama.cpp", "llama"));
  options.push(new Option("Hugging Face checkpoint · transformers", "transformers"));
  $("runtime").replaceChildren(...options);
  if (info.runtime && [...$("runtime").options].some(o => o.value === info.runtime)) $("runtime").value = info.runtime;
  if (info.source) $("source").value = info.source;
  showRuntime();
  applyColor();
  updateStats();
  const restored = restoreTraceView();
  if (!restored && (!S.job || (S.job.state !== "running" && S.job.state !== "error"))) {
    setStatus(info.llama || info.source ? "Ready. Enter a prompt and press Start." : "Choose a model above, then enter a prompt.");
  }
}).catch(error => setStatus(error.message, "error"));

// The same scanned model list as the graph and the stepper (PC and ssh machine, add by hand).
ModelPicker.init({
  mode: "run",
  current: () => {
    if (!S.info) return "";
    if (S.info.runtime === "llama" && S.info.llamaLabel) return S.info.llamaLabel;
    const source = S.info.source || S.info.llamaLabel || "";
    return shortModelName(source);
  },
  onJobUpdate: job => {
    S.job = job;
    renderActiveModel();
    if (job.state === "running") setStatus("Starting " + job.label + "…", "live");
    else if (job.state === "error") setStatus(job.error || "Could not start model.", "error");
  },
  onJobDone: job => {
    if (job.state === "ready") {
      S.job = null;
      setStatus("Ready: " + job.label);
      location.reload();
    }
  },
  onPick: async entry => {
    S.job = {state: "running", label: entry.label, steps: []};
    renderActiveModel();
    setStatus("Starting " + entry.label + "…", "live");
    await ModelPicker.runModel(entry);
    S.job = null;
    setStatus("Ready: " + entry.label);
    location.reload();
  }
}).catch(error => setStatus(error.message, "error"));
