"use strict";
// A normal multi-turn chat. Every send includes the whole transcript, and each
// reply keeps the token probabilities so a longer memory can be compared.
// Incoming tokens update running sums in O(1) and hit the DOM once per frame.

const KEY = MC.key();
const $ = id => document.getElementById(id);
const CHAT_KEY = "model-clinic-chat";
const RUN_KEY = "model-clinic-chat-run";

const S = {
  info: null,
  messages: [],
  running: false,
  controller: null,
  openId: null,
  sel: null,
  job: null,
  thinkOpen: new Set(),
  spanOn: new Set(),
  spanOff: new Set(),
  paint: new Map(),
  paintOrder: [],
  frame: 0,
  compare: new Set(),
  runId: null,
};
let savedThinking = null;
let saveTimer = 0;

const LEVEL_LABELS = MC.LEVEL_LABELS;
const levelLabel = MC.levelLabel;
const probBucket = MC.probBucket;
const entropyBucket = MC.entropyBucket;
const api = (action, data = {}) => MC.api(action, data);

function uid() {
  return Math.random().toString(36).slice(2, 10);
}
function setStatus(text, kind) {
  MC.setStatus($("status"), text, kind);
}
function assistantTurns() {
  return S.messages.filter(m => m.role === "assistant");
}
function noteToken(m, t) {
  if (typeof t.prob === "number" && Number.isFinite(t.prob)) {
    m.sumProb += t.prob;
    m.nProb += 1;
  }
  if (typeof t.entropy === "number" && Number.isFinite(t.entropy)) {
    m.sumEntropy += t.entropy;
    m.nEntropy += 1;
  }
  if (t.phase === "thinking") m.thinkCount += 1;
  else if (t.phase === "answer") m.answerCount += 1;
}
function tally(m) {
  m.sumProb = 0;
  m.nProb = 0;
  m.sumEntropy = 0;
  m.nEntropy = 0;
  m.thinkCount = 0;
  m.answerCount = 0;
  m.tallied = true;
  for (const t of m.tokens || []) noteToken(m, t);
}
function ensureTallies(m) {
  if (!m.tallied) tally(m);
}
function stats(m) {
  ensureTallies(m);
  return {
    memory: m.memoryTokens || 0,
    entropy: m.nEntropy ? m.sumEntropy / m.nEntropy : null,
    prob: m.nProb ? m.sumProb / m.nProb : null,
  };
}
function contextLimit() {
  return S.info && S.info.llama && S.info.llama.limit ? S.info.llama.limit : null;
}
function backend() {
  if (!S.info) return "";
  if (S.info.runtime === "llama" || S.info.runtime === "transformers") return S.info.runtime;
  if (S.info.llama) return "llama";
  if (S.info.loaded || S.info.source) return "transformers";
  return "";
}
function metaLine(m) {
  if (m.error) return m.error;
  const turns = assistantTurns();
  const idx = turns.findIndex(item => item.id === m.id);
  const st = stats(m);
  const prev = idx > 0 ? stats(turns[idx - 1]) : null;
  const parts = [];
  if (st.memory) {
    const limit = contextLimit();
    parts.push("memory " + st.memory + (limit ? " / " + limit : "") + " tokens");
  }
  if (st.prob != null) parts.push("mean confidence " + Math.round(st.prob * 100) + "%");
  if (st.entropy != null) parts.push("entropy " + st.entropy.toFixed(2));
  if (prev && st.entropy != null && prev.entropy != null) {
    const delta = st.entropy - prev.entropy;
    parts.push((delta > 0 ? "+" : "") + delta.toFixed(2) + " entropy vs previous");
  }
  if (m.timings && typeof m.timings.predicted_per_second === "number") {
    parts.push(m.timings.predicted_per_second.toFixed(1) + " tok/s backend");
  } else if (m.done && m.elapsedMs > 0 && (m.tokens || []).length) {
    parts.push((m.tokens.length / (m.elapsedMs / 1000)).toFixed(1) + " tok/s");
  }
  if (m.timings && typeof m.timings.cache_n === "number" && typeof m.timings.prompt_n === "number") {
    const total = m.timings.cache_n + m.timings.prompt_n;
    if (total > 0) parts.push("KV cache " + Math.round(m.timings.cache_n / total * 100) + "% hit");
  }
  if (!m.done) parts.push("generating");
  else if (m.stop) {
    const names = {eos: "finished", limit: "hit the reply limit", word: "stop word", stopped: "stopped"};
    parts.push(names[m.stop] || m.stop);
  }
  return parts.join(" · ");
}

function thinkingPayload() {
  return MC.thinkingPayload($("thinking").value);
}
function steeringSettings() {
  const path = $("steer-path").value.trim();
  if (!path) return {};
  if (backend() === "llama") {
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
  if (!raw) return {};
  if (backend() === "llama") {
    throw Error("Anomaly stop needs exact entropy; use the transformers backend.");
  }
  const factor = Number(raw);
  if (!Number.isFinite(factor) || factor < 1 || factor > 1000) {
    throw Error("Anomaly stop factor must be a number between 1 and 1000.");
  }
  return {anomaly_factor: factor};
}
function samplingPayload() {
  const num = id => $(id).value === "" ? null : Number($(id).value);
  const out = {};
  const temperature = num("temperature");
  if (temperature !== null && Number.isFinite(temperature)) out.temperature = temperature;
  const seed = num("seed");
  if (seed !== null && Number.isFinite(seed)) out.seed = Math.trunc(seed);
  const topK = num("topk");
  out.top_k = topK !== null && Number.isFinite(topK) ? Math.trunc(topK) : 8;
  return {...out, ...steeringSettings(), ...anomalySettings()};
}
function isControl(t) {
  if (t.special) return true;
  const text = (t.text || "").trim();
  return text.startsWith("<|") && text.endsWith("|>");
}
function assistantText(m) {
  if (m.tokens && m.tokens.length) {
    const answer = m.tokens.filter(t => t.phase === "answer" && !isControl(t)).map(t => t.text || "").join("");
    if (answer.trim()) return answer;
    return m.tokens.filter(t => t.phase === "thinking" && !isControl(t)).map(t => t.text || "").join("");
  }
  return (m.content || "").trim() ? m.content : (m.thinking || "");
}
function colorClass() {
  const mode = $("color").value;
  return mode === "phase" ? "" : "color-" + mode;
}
function requestMessages() {
  const out = [];
  const system = $("system").value.trim();
  if (system) out.push({role: "system", content: system});
  for (const m of S.messages) {
    if (m.role === "user") out.push({role: "user", content: m.content});
    else if (m.role === "assistant" && m.done) {
      const content = assistantText(m);
      if (content.trim()) out.push({role: "assistant", content});
    }
  }
  return out;
}
function blankAssistant() {
  return {
    id: uid(), role: "assistant", content: "", thinking: "", tokens: [],
    promptText: "", promptTokens: [], memoryTokens: 0, backend: "", error: "", stop: "", done: false,
    timings: null, elapsedMs: 0, anomaly: null,
    sumProb: 0, nProb: 0, sumEntropy: 0, nEntropy: 0, thinkCount: 0, answerCount: 0,
    tallied: true,
  };
}
function spanMode(m, lastId) {
  if (!m.done) return true;
  if (S.spanOff.has(m.id)) return false;
  if (S.spanOn.has(m.id)) return true;
  return m.id === lastId;
}
function lastAssistantId() {
  const turns = assistantTurns();
  return turns.length ? turns[turns.length - 1].id : null;
}

function tokenSpan(t, msg, visibleSpace) {
  const node = MC.tokenSpan(t, {msg: msg.id, i: String(t.i)}, {visibleSpace});
  if (t.anomaly) node.classList.add("anomaly");
  if (S.sel && S.sel.id === msg.id && S.sel.i === t.i) node.classList.add("sel");
  return node;
}
function fill(parent, tokens, msg, visibleSpace) {
  const frag = document.createDocumentFragment();
  for (const t of tokens) {
    if (!visibleSpace && (isControl(t) || !(t.text || "").length)) continue;
    frag.append(tokenSpan(t, msg, visibleSpace));
  }
  parent.replaceChildren(frag);
}
function turnRoot(id) {
  return document.querySelector('.turn[data-id="' + CSS.escape(id) + '"]');
}
function stickThread() {
  const thread = $("thread");
  if (thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80) thread.scrollTop = thread.scrollHeight;
}

function renderThread() {
  discardPaint();
  const thread = $("thread");
  const nearBottom = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80;
  thread.replaceChildren();
  if (!S.messages.length) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "Send a message. Each reply is generated with the whole chat in context, and the color on the words is that token's confidence. Open Internals to compare turns as the memory grows.";
    thread.append(empty);
    return;
  }
  const paint = colorClass();
  const lastId = lastAssistantId();
  for (const m of S.messages) thread.append(m.role === "user" ? userTurn(m) : assistantTurn(m, paint, lastId));
  if (nearBottom) thread.scrollTop = thread.scrollHeight;
}
function userTurn(m) {
  const turn = document.createElement("div");
  turn.className = "turn user";
  turn.dataset.id = m.id;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = m.content;
  turn.append(bubble);
  return turn;
}
function assistantTurn(m, paint, lastId) {
  ensureTallies(m);
  const spans = spanMode(m, lastId);
  const turn = document.createElement("div");
  turn.className = "turn assistant";
  turn.dataset.id = m.id;
  if ((m.thinkCount || 0) > 0 || m.thinking) {
    const details = document.createElement("details");
    details.className = "think";
    details.open = S.thinkOpen.has(m.id) || (!m.done && !m.content);
    const summary = document.createElement("summary");
    summary.textContent = "Thinking · " + (m.thinkCount || 0) + " tokens";
    const body = document.createElement("div");
    if (spans) {
      body.className = "think-body " + paint;
      const thinking = (m.tokens || []).filter(t => t.phase === "thinking" || t.phase === "marker");
      fill(body, thinking, m, false);
    } else {
      body.className = "think-body";
      body.textContent = m.thinking || "";
    }
    details.append(summary, body);
    turn.append(details);
  }
  const bubble = document.createElement("div");
  bubble.className = "bubble answer" + (spans ? " " + paint : " plain");
  if (spans) {
    const answers = (m.tokens || []).filter(t => t.phase === "answer");
    fill(bubble, answers, m, false);
    if (!(m.tokens || []).some(t => t.phase === "answer" && t.text) && !m.done) bubble.textContent = "…";
  } else {
    bubble.textContent = m.content || "";
  }
  turn.append(bubble);
  const meta = document.createElement("p");
  meta.className = "turn-meta" + (m.error ? " err" : "");
  meta.textContent = metaLine(m);
  const actions = document.createElement("div");
  actions.className = "turn-actions";
  if (m.done) {
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.dataset.expand = m.id;
    toggle.textContent = spans ? "Plain text" : "Tokens";
    toggle.title = spans ? "Show this reply as plain text" : "Show each token's confidence";
    actions.append(toggle);
    const fork = document.createElement("button");
    fork.type = "button";
    fork.dataset.fork = m.id;
    fork.textContent = "Fork from here";
    fork.title = "Drop later turns and branch from this reply (the original is saved to the run store)";
    actions.append(fork);
    if (m.id === lastId) {
      const regen = document.createElement("button");
      regen.type = "button";
      regen.dataset.regenerate = m.id;
      regen.textContent = "Regenerate";
      regen.title = "Re-run this reply with the current settings";
      actions.append(regen);
    }
    const compare = document.createElement("button");
    compare.type = "button";
    compare.dataset.compare = m.id;
    compare.textContent = S.compare.has(m.id) ? "Comparing…" : "Compare turn";
    compare.title = "Pick two turns to compare confidence and entropy in Internals";
    actions.append(compare);
  }
  const open = document.createElement("button");
  open.type = "button";
  open.dataset.internals = m.id;
  open.textContent = "Internals";
  actions.append(open);
  turn.append(meta, actions);
  return turn;
}

function renderLegend() {
  const legend = $("legend");
  legend.replaceChildren();
  const shared = MC.legendRows($("color").value);
  if (!shared) {
    legend.textContent = "Purple is thinking. Green is the answer.";
    return;
  }
  const label = document.createElement("span");
  label.textContent = shared.label;
  legend.append(label);
  for (const [name, bucket] of shared.rows) {
    const swatch = document.createElement("i");
    swatch.className = "mc-swatch";
    const color = MC.LEGEND_COLORS[bucket];
    swatch.style.background = color;
    if (color === "transparent") swatch.style.boxShadow = "inset 0 0 0 1px #3a4458";
    const text = document.createElement("span");
    text.textContent = name;
    legend.append(swatch, text);
  }
}
function chartLabel(index, m, prev) {
  const st = stats(m);
  const prevSt = prev ? stats(prev) : null;
  const delta = prevSt && st.entropy != null && prevSt.entropy != null
    ? " · " + ((st.entropy - prevSt.entropy) > 0 ? "+" : "") + (st.entropy - prevSt.entropy).toFixed(2) + " entropy vs previous"
    : "";
  return "Turn " + (index + 1) + " · memory " + st.memory
    + " · confidence " + (st.prob == null ? "n/a" : Math.round(st.prob * 100) + "%")
    + " · entropy " + (st.entropy == null ? "n/a" : st.entropy.toFixed(2))
    + delta;
}
function renderChart() {
  const chart = $("memory-chart");
  chart.replaceChildren();
  const turns = assistantTurns();
  if (!turns.length) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = "Send a message. The next reply is the first row you can compare.";
    chart.append(note);
    return;
  }
  const widest = Math.max(...turns.map(m => stats(m).memory), 1);
  turns.forEach((m, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "memory-row" + (m.id === S.openId ? " sel" : "");
    button.dataset.internals = m.id;
    const title = document.createElement("span");
    title.textContent = chartLabel(index, m, index > 0 ? turns[index - 1] : null);
    const bar = document.createElement("span");
    bar.className = "memory-bar";
    const fillBar = document.createElement("i");
    fillBar.style.width = Math.max(4, Math.round(100 * stats(m).memory / widest)) + "%";
    bar.append(fillBar);
    button.append(title, bar);
    chart.append(button);
  });
}
function patchChart() {
  if ($("overlay").hidden) return;
  const turns = assistantTurns();
  const rows = $("memory-chart").querySelectorAll(".memory-row");
  if (rows.length !== turns.length) {
    renderChart();
    return;
  }
  const widest = Math.max(...turns.map(m => stats(m).memory), 1);
  turns.forEach((m, index) => {
    const title = rows[index].querySelector("span");
    if (title) title.textContent = chartLabel(index, m, index > 0 ? turns[index - 1] : null);
    const bar = rows[index].querySelector("i");
    if (bar) bar.style.width = Math.max(4, Math.round(100 * stats(m).memory / widest)) + "%";
    rows[index].classList.toggle("sel", m.id === S.openId);
  });
}
function chatLayerLink(msg, t) {
  const prompt = msg.promptTokens || [];
  if (!prompt.length) return null;
  const promptIds = prompt.map(p => p.id);
  const before = [...promptIds, ...(msg.tokens || []).filter(g => g.i < t.i).map(g => g.id)];
  if (!before.length || before.length > 4096 || before.some(id => !Number.isInteger(id))) return null;
  const runtime = msg.backend === "llama.cpp" ? "llama" : "transformers";
  return "/step#live=" + runtime + ";" + promptIds.length + ";" + before.join(",");
}
function renderInspector(msg, t) {
  const box = $("inspector");
  if (!t) {
    box.replaceChildren();
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = "Click a colored token to see its probability, entropy, and the alternatives the model considered.";
    box.append(note);
    return;
  }
  const generated = t.phase !== "prompt";
  MC.renderTokenInspector(box, t, {
    backend: msg.backend,
    positionLabel: (t.phase || "") + " #" + t.i,
    noTopNote: (t.top && t.top.length) ? "" : "No alternatives reported.",
    onOpenStep: chatLayerLink(msg, t),
    stepLinkNote: " (layers and attention in the Layer stepper)",
    onOpenGraph: (msg.backend === "transformers" && Number.isInteger(t.id)) ? "/#" + t.id : null,
    onFork: generated ? token => forkFromToken(msg, token, null, false) : undefined,
    onForceAlt: generated ? (token, alt) => forkFromToken(msg, token, alt, false) : undefined,
    onBanToken: generated ? token => forkFromToken(msg, token, null, true) : undefined,
    onCloseThinking: generated ? token => forkFromToken(msg, token, null, false, true) : undefined,
    onInsertText: generated ? (token, text) => forkFromToken(msg, token, null, false, false, text) : undefined,
  });
}
function renderPromptSurprise(msg) {
  const wrap = $("prompt-surprise-wrap");
  const box = $("prompt-surprise");
  const scored = (msg.promptTokens || []).filter(t => typeof t.prob === "number" && Number.isFinite(t.prob));
  if (!scored.length) {
    wrap.hidden = true;
    return;
  }
  wrap.hidden = false;
  const key = msg.promptTokens.length + ":" + scored.length;
  if (msg._surpriseKey === key) return;
  msg._surpriseKey = key;
  const logprobs = scored.filter(t => typeof t.logprob === "number");
  $("prompt-ppl").textContent = logprobs.length
    ? "· prompt PPL " + Math.exp(-logprobs.reduce((sum, t) => sum + t.logprob, 0) / logprobs.length).toFixed(2) : "";
  const worst = [...scored].sort((a, b) => a.prob - b.prob).slice(0, 12);
  box.replaceChildren();
  for (const t of worst) {
    const row = document.createElement("div");
    row.className = "surprise-row";
    const where = document.createElement("span");
    where.className = "muted";
    where.textContent = "#" + t.i;
    const text = document.createElement("span");
    text.className = "tok";
    text.textContent = t.text || ("∅#" + t.id);
    const prob = document.createElement("span");
    prob.textContent = (t.prob * 100).toFixed(1) + "%";
    row.append(where, text, prob);
    box.append(row);
  }
}
function updateCompare() {
  const box = $("compare-box");
  const picked = assistantTurns().filter(m => S.compare.has(m.id));
  if (picked.length < 2) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const [a, b] = picked;
  const sa = stats(a), sb = stats(b);
  const delta = (x, y, digits) => (x == null || y == null) ? "n/a"
    : ((y - x) > 0 ? "+" : "") + (y - x).toFixed(digits);
  const turns = assistantTurns();
  const fmtStats = s => "memory " + s.memory + " · confidence "
    + (s.prob == null ? "n/a" : Math.round(s.prob * 100) + "%")
    + " · entropy " + (s.entropy == null ? "n/a" : s.entropy.toFixed(2));
  $("compare-text").textContent =
    "Turn " + (turns.indexOf(a) + 1) + ": " + fmtStats(sa) + "\n"
    + "Turn " + (turns.indexOf(b) + 1) + ": " + fmtStats(sb) + "\n"
    + "Delta (later − earlier): memory " + (sb.memory - sa.memory)
    + " · confidence " + delta(sa.prob, sb.prob, 3)
    + " · entropy " + delta(sa.entropy, sb.entropy, 2);
}
function forkTurn(id) {
  if (S.running) return;
  const index = S.messages.findIndex(m => m.id === id && m.role === "assistant");
  if (index < 0) return;
  saveRun(); // the unfolded chat stays in the run store before we branch
  S.messages = S.messages.slice(0, index + 1);
  S.compare.delete(...[...S.compare].filter(x => !S.messages.some(m => m.id === x)));
  S.openId = id;
  discardPaint();
  renderThread();
  if (!$("overlay").hidden) paintOverlay();
  saveSoon();
  setStatus("Forked from this turn. Change the system note or settings, then send to branch.");
}
async function regenerateTurn(id) {
  if (S.running) return;
  const index = S.messages.findIndex(m => m.id === id && m.role === "assistant");
  if (index <= 0) return;
  const user = S.messages[index - 1];
  if (!user || user.role !== "user") return;
  saveRun();
  S.messages = S.messages.slice(0, index - 1);
  $("draft").value = user.content;
  renderThread();
  await send({preventDefault() {}});
}
async function forkFromToken(msg, t, forcedAlt, banned, closeThinking = false, insertText = "") {
  if (S.running || !t || t.phase === "prompt") return;
  const which = backend();
  if (!which) { setStatus("Choose a model first.", "error"); return; }
  const backendName = which === "llama" ? "llama.cpp" : "transformers";
  if (msg.backend && msg.backend !== backendName) {
    setStatus("This token came from " + msg.backend + ". Switch back to that backend to fork it.", "error");
    return;
  }
  const msgIndex = S.messages.findIndex(m => m.id === msg.id);
  const tokIndex = (msg.tokens || []).findIndex(x => x.i === t.i);
  if (msgIndex < 0 || tokIndex < 0) return;
  const forced = forcedAlt && Number.isInteger(forcedAlt.id) ? forcedAlt : null;
  if ((forced || banned) && !Number.isInteger(t.id)) {
    setStatus("This token has no id to fork from.", "error");
    return;
  }
  try { steeringSettings(); } catch (error) { setStatus(error.message, "error"); return; }
  try { anomalySettings(); } catch (error) { setStatus(error.message, "error"); return; }
  saveRun();
  S.messages = S.messages.slice(0, msgIndex + 1);
  S.compare.delete(...[...S.compare].filter(x => !S.messages.some(m => m.id === x)));
  const forked = blankAssistant();
  const keep = forced || banned ? tokIndex : tokIndex + 1;
  forked.tokens = (msg.tokens || []).slice(0, keep).map(x => ({...x}));
  if (forced) {
    forked.tokens.push({
      type: "token", i: keep, id: forced.id, text: forced.text || "",
      phase: t.phase, logprob: null, prob: null, entropy: null, top: [], forced: true,
    });
  }
  for (const tok of forked.tokens) {
    noteToken(forked, tok);
    if (tok.phase === "answer" && !isControl(tok)) forked.content += tok.text || "";
    else if (tok.phase === "thinking" && !isControl(tok)) forked.thinking += tok.text || "";
  }
  forked.promptTokens = (msg.promptTokens || []).map(x => ({...x}));
  forked.promptText = msg.promptText || "";
  forked.memoryTokens = msg.memoryTokens || 0;
  forked.backend = msg.backend || backendName;
  const prefixIds = [...(msg.promptTokens || []).map(x => x.id), ...forked.tokens.map(x => x.id)];
  if (!prefixIds.length || prefixIds.some(id => !Number.isInteger(id) || id < 0)) {
    setStatus("A kept token has no id to continue from.", "error");
    return;
  }
  const prefixText = (msg.promptText || "") + forked.tokens.map(x => x.text || "").join("");
  const suffix = insertText ? String(insertText)
    : closeThinking ? MC.closeMarkerFor(prefixText) + "\n\n" : "";
  const baseIndex = forked.tokens.length;
  S.messages.push(forked);
  S.openId = forked.id;
  S.sel = null;
  S.running = true;
  syncButtons();
  renderThread();
  if (!$("overlay").hidden) paintOverlay();
  $("thread").scrollTop = $("thread").scrollHeight;
  save();
  setStatus(banned ? "Forking before token #" + t.i + " with it banned…"
    : insertText ? "Forking from token #" + t.i + " with inserted text…"
    : closeThinking ? "Closing thinking after token #" + t.i + " and forking…"
    : "Forking from token #" + t.i + "…", "live");
  S.controller = new AbortController();
  try {
    await MC.streamNdjson("/api/stream", {
      runtime: which,
      source: S.info.source || "",
      prompt: "",
      prefix_ids: prefixIds,
      prefix_text: prefixText,
      suffix,
      logit_bias: banned ? [[t.id, false]] : [],
      mode: "raw",
      kind: "chat",
      ephemeral: true,
      max_tokens: Number($("max-tokens").value) || 1024,
      ...samplingPayload(),
      ...thinkingPayload(),
    }, {
      signal: S.controller.signal,
      onRecord: record => handle(forked, (record.type === "token" || record.type === "anomaly")
        ? {...record, i: baseIndex + record.i} : record),
    });
    if (!forked.done && !forked.error) forked.error = "The stream ended before the model finished.";
  } catch (error) {
    if (error.name === "AbortError") forked.stop = forked.stop || "stopped";
    else forked.error = error.message;
  } finally {
    forked.done = true;
    S.running = false;
    S.controller = null;
    syncButtons();
    renderThread();
    if (!$("overlay").hidden) paintOverlay();
    save();
    saveRun();
    updateContextMeter();
    if (forked.anomaly) setStatus("Anomaly stop at token #" + forked.anomaly.i + ": entropy " + Number(forked.anomaly.entropy).toFixed(2) + " vs baseline " + Number(forked.anomaly.baseline).toFixed(2) + " (x" + forked.anomaly.factor + ")", "error");
    else if (forked.error) setStatus(forked.error, "error");
    else if (forked.stop === "stopped") setStatus("Fork stopped.");
    else setStatus("Fork ready. Memory " + (forked.memoryTokens || 0) + " tokens.");
  }
}
function overlayNote(msg) {
  return msg.backend === "llama.cpp"
    ? "This reply was sampled with the whole chat in context. llama.cpp does not score the memory tokens, so the coloring is on the new tokens only."
    : "This reply was sampled with the whole chat in context. Confidence and entropy are measured on the new tokens.";
}
function paintOverlay() {
  const msg = S.messages.find(m => m.id === S.openId && m.role === "assistant");
  if (!msg) return;
  ensureTallies(msg);
  $("overlay").hidden = false;
  renderChart();
  renderLegend();
  const limit = contextLimit();
  $("memory-count").textContent = (msg.memoryTokens || 0) + (limit ? " / " + limit : "") + " tokens";
  $("memory-text").textContent = msg.promptText || "";
  $("overlay-note").textContent = overlayNote(msg);
  const paint = colorClass();
  const think = $("think-pane");
  const answer = $("answer-pane");
  think.className = "tokens " + paint;
  answer.className = "tokens " + paint;
  const thinking = (msg.tokens || []).filter(t => t.phase === "thinking" || t.phase === "marker");
  const answers = (msg.tokens || []).filter(t => t.phase === "answer");
  fill(think, thinking, msg, true);
  fill(answer, answers, msg, true);
  $("thinking-count").textContent = (msg.thinkCount || 0) + " tokens";
  $("answer-count").textContent = (msg.answerCount || 0) + " tokens";
  renderPromptSurprise(msg);
  updateCompare();
  msg.overlaySynced = (msg.tokens || []).length;
  const selected = (msg.tokens || []).find(t => S.sel && S.sel.id === msg.id && S.sel.i === t.i);
  renderInspector(msg, selected || null);
  markSelection();
}
function openInternals(id) {
  const msg = id
    ? S.messages.find(m => m.id === id && m.role === "assistant")
    : [...S.messages].reverse().find(m => m.role === "assistant");
  if (!msg) return;
  S.openId = msg.id;
  if (!S.sel || S.sel.id !== msg.id) S.sel = null;
  paintOverlay();
}
function markSelection() {
  for (const node of document.querySelectorAll(".tok.sel")) node.classList.remove("sel");
  if (!S.sel) return;
  const selector = '.tok[data-msg="' + CSS.escape(S.sel.id) + '"][data-i="' + S.sel.i + '"]';
  for (const node of document.querySelectorAll(selector)) node.classList.add("sel");
}
function selectToken(msg, t) {
  const same = !$("overlay").hidden && S.openId === msg.id;
  S.sel = {id: msg.id, i: t.i};
  S.openId = msg.id;
  if (same) {
    markSelection();
    renderInspector(msg, t);
  } else {
    paintOverlay();
  }
}
function selectFromNode(node) {
  const id = node.dataset.msg;
  const index = Number(node.dataset.i);
  const msg = S.messages.find(m => m.id === id && m.role === "assistant");
  if (!msg || !Array.isArray(msg.tokens) || !Number.isInteger(index)) return;
  const t = msg.tokens.find(tok => tok.i === index);
  if (t) selectToken(msg, t);
}
function toggleSpans(id) {
  const m = S.messages.find(item => item.id === id);
  if (!m || !m.done) return;
  if (spanMode(m, lastAssistantId())) {
    S.spanOff.add(id);
    S.spanOn.delete(id);
  } else {
    S.spanOn.add(id);
    S.spanOff.delete(id);
  }
  renderThread();
  if (!$("overlay").hidden) paintOverlay();
}

function applyThinkingLevels() {
  const select = $("thinking");
  const llama = backend() === "llama" && S.info.llama;
  const reported = llama ? llama.thinkingLevels
    : (backend() === "transformers" ? ["minimal", "low", "medium", "high"] : null);
  const skip = new Set(["default", "on", "off", "none"]);
  const options = [new Option("Default", "default"), new Option("Off", "off"), new Option("On", "on")];
  if (Array.isArray(reported)) {
    for (const level of reported) if (!skip.has(level)) options.push(new Option(levelLabel(level), level));
  }
  select.replaceChildren(...options);
  const want = savedThinking || select.value;
  select.value = [...select.options].some(option => option.value === want) ? want : "default";
  savedThinking = select.value;
}
function showRuntime() {
  const llama = S.info && S.info.llama;
  const limit = llama && llama.limit;
  $("context-note").textContent = limit ? "Context " + limit : "";
  applyThinkingLevels();
  const which = backend();
  if ($("steer-controls")) $("steer-controls").style.visibility = which === "transformers" ? "visible" : "hidden";
  const chatOk = which === "llama" ? !!(llama && llama.chat) : which === "transformers" && !!S.info.chat;
  if (S.info && which && !chatOk) setStatus("This model has no chat template, so a long chat cannot be formatted.", "error");
  updateContextMeter();
}

function serializeMessage(m, strip) {
  return {
    id: m.id, role: m.role, content: m.content || "", thinking: m.thinking || "",
    tokens: (m.tokens || []).map(t => strip ? {...t, top: undefined} : t),
    promptText: strip ? "" : (m.promptText || ""),
    promptTokens: strip ? [] : (m.promptTokens || []).map(t => strip ? {...t, top: undefined} : t),
    memoryTokens: m.memoryTokens || 0,
    backend: m.backend || "",
    error: m.error || "",
    stop: m.stop || "",
    timings: m.timings || null,
    elapsedMs: m.elapsedMs || 0,
    anomaly: m.anomaly || null,
    done: true,
  };
}
function formSettings() {
  return {
    thinking: $("thinking").value,
    color: $("color").value,
    max_tokens: $("max-tokens").value,
    temperature: $("temperature").value,
    seed: $("seed").value,
    top_k: $("topk").value,
    steering_path: $("steer-path").value,
    steering_layers: $("steer-layers").value,
    steering_strength: $("steer-strength").value,
    anomaly_factor: $("anomaly-factor").value,
  };
}
function pack(strip) {
  return JSON.stringify({
    system: $("system").value,
    draft: $("draft").value,
    thinking: $("thinking").value,
    maxTokens: $("max-tokens").value,
    color: $("color").value,
    temperature: $("temperature").value,
    seed: $("seed").value,
    topk: $("topk").value,
    steering_path: $("steer-path").value,
    steering_layers: $("steer-layers").value,
    steering_strength: $("steer-strength").value,
    anomaly_factor: $("anomaly-factor").value,
    runId: S.runId,
    messages: S.messages.map(m => serializeMessage(m, strip)),
  });
}
function chatExport(strip) {
  return {
    format: "model-clinic-chat/1",
    exportedAt: new Date().toISOString(),
    runId: S.runId,
    system: $("system").value,
    settings: formSettings(),
    turns: S.messages.map(m => serializeMessage(m, strip)),
  };
}
function save() {
  if (saveTimer) { clearTimeout(saveTimer); saveTimer = 0; }
  let body = pack(false);
  if (body.length > 4000000) body = pack(true);
  try { sessionStorage.setItem(CHAT_KEY, body); }
  catch { try { sessionStorage.setItem(CHAT_KEY, pack(true)); } catch { /* the tab can still keep the live chat */ } }
}
// Keystrokes debounce 300 ms instead of serializing the whole chat per input.
function saveSoon() {
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 300);
}
function saveRun() {
  if (!S.messages.length) return;
  if (!S.runId) {
    S.runId = "chat-" + Date.now() + "-" + uid();
    try { localStorage.setItem(RUN_KEY, S.runId); } catch { /* sessionStorage copy still tracks it */ }
  }
  let payload = chatExport(false);
  if (JSON.stringify(payload).length > 7_000_000) payload = chatExport(true);
  api("runs/save", {
    run_id: S.runId,
    kind: "chat",
    label: (S.info && (S.info.llamaLabel || S.info.source)) || "",
    runtime: backend(),
    settings: formSettings(),
    payload,
  }).catch(() => { /* sessionStorage remains the fallback copy */ });
}
function normalizeMessage(m) {
  if (!m || (m.role !== "user" && m.role !== "assistant") || typeof m.content !== "string") return null;
  const message = {
    id: typeof m.id === "string" ? m.id : uid(),
    role: m.role,
    content: m.content,
    thinking: typeof m.thinking === "string" ? m.thinking : "",
    tokens: Array.isArray(m.tokens) ? m.tokens : [],
    promptText: typeof m.promptText === "string" ? m.promptText : "",
    promptTokens: Array.isArray(m.promptTokens) ? m.promptTokens : [],
    memoryTokens: typeof m.memoryTokens === "number" ? m.memoryTokens : 0,
    backend: typeof m.backend === "string" ? m.backend : "",
    error: typeof m.error === "string" ? m.error : "",
    stop: typeof m.stop === "string" ? m.stop : "",
    timings: (m.timings && typeof m.timings === "object") ? m.timings : null,
    elapsedMs: typeof m.elapsedMs === "number" ? m.elapsedMs : 0,
    anomaly: (m.anomaly && typeof m.anomaly === "object") ? m.anomaly : null,
    done: true,
  };
  if (message.role === "assistant") tally(message);
  return message;
}
function applyFormData(data) {
  if (typeof data.system === "string") $("system").value = data.system;
  if (typeof data.draft === "string") $("draft").value = data.draft;
  if (typeof data.maxTokens === "string" || typeof data.maxTokens === "number") $("max-tokens").value = String(data.maxTokens);
  if (typeof data.color === "string" && [...$("color").options].some(option => option.value === data.color)) {
    $("color").value = data.color;
  }
  const settings = (data.settings && typeof data.settings === "object") ? data.settings : data;
  if (typeof settings.temperature === "string" || typeof settings.temperature === "number") $("temperature").value = String(settings.temperature);
  if (typeof settings.seed === "string" || typeof settings.seed === "number") $("seed").value = String(settings.seed);
  const topK = settings.top_k !== undefined ? settings.top_k : settings.topk;
  if (typeof topK === "string" || typeof topK === "number") $("topk").value = String(topK);
  if (typeof settings.steering_path === "string" || typeof settings.steering_path === "number") $("steer-path").value = String(settings.steering_path);
  if (typeof settings.steering_layers === "string" || typeof settings.steering_layers === "number") $("steer-layers").value = String(settings.steering_layers);
  if (typeof settings.steering_strength === "string" || typeof settings.steering_strength === "number") $("steer-strength").value = String(settings.steering_strength);
  if (typeof settings.anomaly_factor === "string" || typeof settings.anomaly_factor === "number") $("anomaly-factor").value = String(settings.anomaly_factor);
  savedThinking = typeof (data.thinking || settings.thinking) === "string" ? (data.thinking || settings.thinking) : null;
  if (savedThinking) $("thinking").value = [...$("thinking").options].some(o => o.value === savedThinking) ? savedThinking : "default";
}
function restore() {
  let data;
  try { data = JSON.parse(sessionStorage.getItem(CHAT_KEY) || ""); }
  catch { return; }
  if (!data || typeof data !== "object") return;
  applyFormData(data);
  if (typeof data.runId === "string" && data.runId) S.runId = data.runId;
  else { try { S.runId = localStorage.getItem(RUN_KEY); } catch { /* optional */ } }
  const turns = Array.isArray(data.messages) ? data.messages : data.turns;
  if (!Array.isArray(turns)) return;
  S.messages = turns.map(normalizeMessage).filter(Boolean);
}
function updateContextMeter() {
  const bar = $("context-meter-bar");
  const text = $("context-meter-text");
  const meter = $("context-meter");
  if (!bar || !text || !meter) return;
  const limit = contextLimit();
  const turns = assistantTurns();
  const memory = turns.length ? (turns[turns.length - 1].memoryTokens || 0) : 0;
  meter.hidden = !limit && !memory;  // no model/limit yet: no empty strip
  if (!limit) {
    bar.style.width = "0%";
    meter.className = "context-meter";
    text.textContent = memory ? ("Memory " + memory + " tokens (no context limit reported)") : "";
    return;
  }
  const pct = Math.min(100, Math.round(memory / limit * 100));
  bar.style.width = pct + "%";
  meter.className = "context-meter" + (pct >= 90 ? " danger" : pct >= 75 ? " warn" : "");
  text.textContent = "Memory " + memory + " / " + limit + " (" + pct + "%)"
    + (pct >= 90 ? " — near the limit; the next reply may not fit" : pct >= 75 ? " — three quarters full" : "");
}

function syncButtons() {
  $("send").disabled = S.running;
  $("stop").disabled = !S.running;
  $("new-chat").disabled = S.running;
  $("internals").disabled = !assistantTurns().length;
}
function discardPaint() {
  if (S.frame) cancelAnimationFrame(S.frame);
  S.frame = 0;
  S.paint = new Map();
  S.paintOrder = [];
}
function takeQueue() {
  const order = S.paintOrder;
  const map = S.paint;
  S.paintOrder = [];
  S.paint = new Map();
  const batches = [];
  for (const id of order) {
    const bucket = map.get(id);
    if (bucket && bucket.tokens.length) batches.push(bucket);
  }
  return batches;
}
function scheduleFrame() {
  if (!S.frame) S.frame = requestAnimationFrame(flushPaint);
}
function queuePaint(msg, t) {
  let bucket = S.paint.get(msg.id);
  if (!bucket) {
    bucket = {msg, tokens: []};
    S.paint.set(msg.id, bucket);
    S.paintOrder.push(msg.id);
  }
  bucket.tokens.push(t);
  scheduleFrame();
}
function refreshLiveMeta() {
  for (const m of S.messages) {
    if (m.role !== "assistant" || m.done) continue;
    const root = turnRoot(m.id);
    const meta = root && root.querySelector(".turn-meta");
    if (meta) meta.textContent = metaLine(m);
    const summary = root && root.querySelector(".think summary");
    if (summary) summary.textContent = "Thinking · " + (m.thinkCount || 0) + " tokens";
  }
}
function refreshOverlayMemory(msg) {
  if ($("overlay").hidden || S.openId !== msg.id) return;
  const limit = contextLimit();
  $("memory-count").textContent = (msg.memoryTokens || 0) + (limit ? " / " + limit : "") + " tokens";
  if (msg.promptText) $("memory-text").textContent = msg.promptText;
  $("overlay-note").textContent = overlayNote(msg);
}
function appendThread(msg, tokens) {
  const root = turnRoot(msg.id);
  if (!root) return false;
  const paint = colorClass();
  const answerFrag = document.createDocumentFragment();
  const thinkFrag = document.createDocumentFragment();
  let answerN = 0;
  let thinkN = 0;
  for (const t of tokens) {
    if (isControl(t) || !(t.text || "").length) continue;
    const span = tokenSpan(t, msg, false);
    if (t.phase === "answer") {
      answerFrag.append(span);
      answerN += 1;
    } else if (t.phase === "thinking" || t.phase === "marker") {
      thinkFrag.append(span);
      thinkN += 1;
    }
  }
  if (answerN) {
    const bubble = root.querySelector(".answer");
    if (bubble) {
      if (bubble.textContent === "…") bubble.textContent = "";
      bubble.className = "bubble answer " + paint;
      bubble.append(answerFrag);
    }
  }
  if (thinkN) {
    const body = root.querySelector(".think-body");
    if (body) body.append(thinkFrag);
  }
  const summary = root.querySelector(".think summary");
  if (summary) summary.textContent = "Thinking · " + (msg.thinkCount || 0) + " tokens";
  const meta = root.querySelector(".turn-meta");
  if (meta) meta.textContent = metaLine(msg);
  return true;
}
function appendOverlay(msg, tokens) {
  if ($("overlay").hidden || S.openId !== msg.id) return;
  if (msg.overlaySynced === (msg.tokens || []).length) return;
  const paint = colorClass();
  const think = $("think-pane");
  const answer = $("answer-pane");
  think.className = "tokens " + paint;
  answer.className = "tokens " + paint;
  const thinkFrag = document.createDocumentFragment();
  const answerFrag = document.createDocumentFragment();
  for (const t of tokens) {
    const span = tokenSpan(t, msg, true);
    if (t.phase === "answer") answerFrag.append(span);
    else if (t.phase === "thinking" || t.phase === "marker") thinkFrag.append(span);
  }
  think.append(thinkFrag);
  answer.append(answerFrag);
  $("thinking-count").textContent = (msg.thinkCount || 0) + " tokens";
  $("answer-count").textContent = (msg.answerCount || 0) + " tokens";
  renderPromptSurprise(msg);
  msg.overlaySynced = (msg.tokens || []).length;
}
function flushPaint() {
  S.frame = 0;
  const batches = takeQueue();
  let rebuilt = false;
  for (const batch of batches) {
    const root = turnRoot(batch.msg.id);
    const needsThink = batch.tokens.some(t => t.phase === "thinking" || t.phase === "marker")
      && (!root || !root.querySelector(".think-body"));
    if (!root || needsThink) {
      rebuilt = true;
      break;
    }
  }
  if (rebuilt) {
    renderThread();
    if (!$("overlay").hidden) paintOverlay();
    updateContextMeter();
    stickThread();
    return;
  }
  for (const batch of batches) {
    if (!appendThread(batch.msg, batch.tokens)) {
      renderThread();
      if (!$("overlay").hidden) paintOverlay();
      updateContextMeter();
      stickThread();
      return;
    }
    appendOverlay(batch.msg, batch.tokens);
    refreshOverlayMemory(batch.msg);
  }
  if (!batches.length) {
    refreshLiveMeta();
    const live = [...S.messages].reverse().find(m => m.role === "assistant" && !m.done);
    if (live) refreshOverlayMemory(live);
  }
  if (!$("overlay").hidden) patchChart();
  updateContextMeter();
  stickThread();
}

function handle(msg, record) {
  if (record.type === "meta") {
    msg.backend = record.backend || "";
    msg.promptText = record.promptText || "";
    scheduleFrame();
  } else if (record.type === "prompt") {
    msg.promptTokens = record.tokens || [];
    msg.memoryTokens = (record.tokens || []).length;
    scheduleFrame();
  } else if (record.type === "token") {
    if (!msg.tallied) tally(msg);
    msg.tokens.push(record);
    noteToken(msg, record);
    if (record.phase === "answer" && !isControl(record)) msg.content += record.text || "";
    else if (record.phase === "thinking" && !isControl(record)) msg.thinking += record.text || "";
    queuePaint(msg, record);
  } else if (record.type === "anomaly") {
    msg.anomaly = record;
    setStatus("Anomaly stop at token #" + record.i + ": entropy " + Number(record.entropy).toFixed(2) + " vs baseline " + Number(record.baseline).toFixed(2) + " (x" + record.factor + ")", "error");
    for (const node of document.querySelectorAll('.tok[data-msg="' + CSS.escape(msg.id) + '"][data-i="' + record.i + '"]')) node.classList.add("anomaly");
  } else if (record.type === "done") {
    msg.done = true;
    msg.stop = record.stop || record.stop_type || "";
    msg.timings = record.backendTimings || null;
    msg.elapsedMs = record.elapsedMs || 0;
  } else if (record.type === "error") {
    msg.done = true;
    msg.error = record.message || "The stream failed.";
  } else if (record.type === "status" && record.message) {
    setStatus(record.message, "live");
  }
}

async function send(event) {
  event.preventDefault();
  if (S.running) return;
  const text = $("draft").value.trim();
  if (!text) { setStatus("Write a message first."); return; }
  const which = backend();
  if (!which) { setStatus("Choose a model first.", "error"); return; }
  const chatOk = which === "llama" ? S.info.llama && S.info.llama.chat : S.info.chat;
  if (!chatOk) { setStatus("This model has no chat template.", "error"); return; }
  const maxTokens = Number($("max-tokens").value);
  if (!Number.isInteger(maxTokens) || maxTokens < 1) { setStatus("Reply limit must be at least 1."); return; }
  try { steeringSettings(); } catch (error) { setStatus(error.message, "error"); return; }
  try { anomalySettings(); } catch (error) { setStatus(error.message, "error"); return; }

  const assistant = blankAssistant();
  S.messages.push({id: uid(), role: "user", content: text, done: true}, assistant);
  $("draft").value = "";
  S.openId = assistant.id;
  S.sel = null;
  S.running = true;
  syncButtons();
  renderThread();
  if (!$("overlay").hidden) paintOverlay();
  $("thread").scrollTop = $("thread").scrollHeight;
  save();
  setStatus("Generating with " + (requestMessages().length) + " turns in context…", "live");
  S.controller = new AbortController();
  try {
    await MC.streamNdjson("/api/stream", {
      runtime: which,
      source: S.info.source || "",
      mode: "chat",
      kind: "chat",
      messages: requestMessages(),
      max_tokens: maxTokens,
      ...samplingPayload(),
      ...thinkingPayload(),
    }, {
      signal: S.controller.signal,
      onRecord: record => handle(assistant, record),
    });
    if (!assistant.done && !assistant.error) {
      assistant.error = "The stream ended before the model finished.";
    }
  } catch (error) {
    if (error.name === "AbortError") assistant.stop = assistant.stop || "stopped";
    else assistant.error = error.message;
  } finally {
    assistant.done = true;
    S.running = false;
    S.controller = null;
    syncButtons();
    renderThread();
    if (!$("overlay").hidden) paintOverlay();
    save();
    saveRun();
    updateContextMeter();
    if (assistant.anomaly) setStatus("Anomaly stop at token #" + assistant.anomaly.i + ": entropy " + Number(assistant.anomaly.entropy).toFixed(2) + " vs baseline " + Number(assistant.anomaly.baseline).toFixed(2) + " (x" + assistant.anomaly.factor + ")", "error");
    else if (assistant.error) setStatus(assistant.error, "error");
    else if (assistant.stop === "stopped") setStatus("Stopped.");
    else {
      const st = stats(assistant);
      setStatus("Turn ready. Memory " + (st.memory || 0) + " tokens"
        + (st.entropy == null ? "." : ", entropy " + st.entropy.toFixed(2) + "."));
    }
  }
}

function newChat() {
  if (S.running) return;
  saveRun(); // keep the finished chat in the run store before clearing it
  S.messages = [];
  S.openId = null;
  S.sel = null;
  S.compare.clear();
  S.runId = null;
  try { localStorage.removeItem(RUN_KEY); } catch { /* optional */ }
  S.thinkOpen.clear();
  S.spanOn.clear();
  S.spanOff.clear();
  $("overlay").hidden = true;
  $("draft").value = "";
  save();
  renderThread();
  syncButtons();
  setStatus("New chat. The system note and thinking setting are still set.");
}
function onThreadClick(event) {
  const tok = event.target.closest(".tok");
  if (tok) {
    selectFromNode(tok);
    return;
  }
  const expand = event.target.closest("[data-expand]");
  if (expand) {
    toggleSpans(expand.dataset.expand);
    return;
  }
  const fork = event.target.closest("[data-fork]");
  if (fork) {
    forkTurn(fork.dataset.fork);
    return;
  }
  const regen = event.target.closest("[data-regenerate]");
  if (regen) {
    regenerateTurn(regen.dataset.regenerate);
    return;
  }
  const compare = event.target.closest("[data-compare]");
  if (compare) {
    toggleCompare(compare.dataset.compare);
    return;
  }
  const internals = event.target.closest("[data-internals]");
  if (internals) openInternals(internals.dataset.internals);
}
function toggleCompare(id) {
  if (S.compare.has(id)) S.compare.delete(id);
  else {
    S.compare.add(id);
    while (S.compare.size > 2) S.compare.delete(S.compare.values().next().value);
  }
  renderThread();
  if (!$("overlay").hidden) paintOverlay();
  else updateCompare();
}
function onThinkToggle(event) {
  const details = event.target;
  if (!details.classList || !details.classList.contains("think")) return;
  const turn = details.closest(".turn");
  if (!turn) return;
  if (details.open) S.thinkOpen.add(turn.dataset.id);
  else S.thinkOpen.delete(turn.dataset.id);
}

$("composer").addEventListener("submit", send);
$("draft").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});
$("stop").addEventListener("click", () => S.controller && S.controller.abort());
$("new-chat").addEventListener("click", newChat);
$("internals").addEventListener("click", () => openInternals());
$("overlay-close").addEventListener("click", () => { $("overlay").hidden = true; });
$("thread").addEventListener("click", onThreadClick);
$("thread").addEventListener("toggle", onThinkToggle, true);
$("overlay").addEventListener("click", event => {
  const tok = event.target.closest(".tok");
  if (tok) selectFromNode(tok);
  const internals = event.target.closest("[data-internals]");
  if (internals && !tok) openInternals(internals.dataset.internals);
});
$("color").addEventListener("change", () => {
  renderThread();
  if (!$("overlay").hidden) paintOverlay();
  saveSoon();
});
$("thinking").addEventListener("change", () => { savedThinking = $("thinking").value; saveSoon(); });
for (const id of ["system", "draft", "max-tokens", "temperature", "seed", "topk", "steer-path", "steer-layers", "steer-strength", "anomaly-factor"]) $(id).addEventListener("input", saveSoon);
window.addEventListener("pagehide", () => { save(); saveRun(); });
$("export-chat").addEventListener("click", () => {
  let payload = chatExport(false);
  let text = JSON.stringify(payload, null, 1);
  if (text.length > 7_000_000) { payload = chatExport(true); text = JSON.stringify(payload, null, 1); }
  const blob = new Blob([text], {type: "application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "chat-" + new Date().toISOString().replace(/[:.]/g, "-") + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});
$("import-chat-btn").addEventListener("click", () => $("import-chat").click());
$("import-chat").addEventListener("change", async () => {
  const file = $("import-chat").files[0];
  if (!file) return;
  try {
    const data = JSON.parse(await file.text());
    const turns = Array.isArray(data.turns) ? data.turns : data.messages;
    if (!Array.isArray(turns)) throw Error("Not a model-clinic chat file (no turns array).");
    const messages = turns.map(normalizeMessage).filter(Boolean);
    if (!messages.length) throw Error("That chat file has no readable turns.");
    if (S.running) throw Error("Stop the current reply before importing.");
    S.messages = messages;
    S.runId = (typeof data.runId === "string" && data.runId) ? data.runId : null;
    S.compare.clear();
    applyFormData(data);
    discardPaint();
    renderThread();
    save();
    saveRun();
    updateContextMeter();
    setStatus("Imported " + file.name + " (" + messages.length + " turns).");
  } catch (error) {
    setStatus(error.message, "error");
  }
  $("import-chat").value = "";
});

restore();
renderThread();
syncButtons();
renderLegend();
updateContextMeter();

api("trace/info").then(info => {
  S.info = info;
  showRuntime();
  renderThread();
  if (window.ModelPicker && ModelPicker.button) ModelPicker.label();
  if (!$("status").classList.contains("err")) {
    setStatus(info.llama || info.source ? "Ready." : "Choose a model, then send a message.");
  }
}).catch(error => setStatus(error.message, "error"));

ModelPicker.init({
  mode: "run",
  current: () => {
    if (!S.info) return "";
    if (S.info.runtime === "llama" && S.info.llamaLabel) return S.info.llamaLabel;
    return S.info.source || S.info.llamaLabel || "";
  },
  onJobUpdate: job => {
    S.job = job;
    if (job.state === "running") setStatus("Starting " + job.label + "…", "live");
    else if (job.state === "error") setStatus(job.error || "Could not start model.", "error");
  },
  onJobDone: job => {
    if (job.state === "ready") location.reload();
  },
  onPick: async entry => {
    setStatus("Starting " + entry.label + "…", "live");
    await ModelPicker.runModel(entry);
    location.reload();
  },
}).then(() => {
  if (S.info && window.ModelPicker) ModelPicker.label();
}).catch(error => setStatus(error.message, "error"));
