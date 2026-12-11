"use strict";
// Trace trajectory overlay + counterfactual Thought Steering on the Embedding Graph.
// Draws a Live Trace path onto #trace-canvas over the WebGL token map, lets you scrub
// through Prompt -> Thinking -> Answer, inspect alternatives, adjust logit biases or
// force tokens, ban semantic neighbors, and stream forked thought trajectories live.

(function () {
  const PHASE_COLORS = {
    prompt: "#7aa2f7",
    thinking: "#c49bff",
    marker: "#ffd866",
    answer: "#6fe0b0",
  };
  const FORK_COLORS = {
    thinking: "#38bdf8",
    marker: "#fde047",
    answer: "#fbbf24",
    prompt: "#7aa2f7",
  };

  const T = {
    visible: false,
    trace: null,
    fork: null, // { fromStep, genStart, prefixIds, tokens, status, error, forced }
    step: 0,
    playing: false,
    playTimer: null,
    which: "both", // "both" | "orig" | "fork"
    biases: new Map(), // token_id -> { id, text, value (false | number) }
    controller: null,
    info: null,
  };

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function tokText(id, fallback = "") {
    if (M.texts && id >= 0 && id < M.n) return M.texts[id];
    return fallback || ("#" + id);
  }

  function shortTok(text) {
    if (text === undefined || text === null || text === "") return "∅";
    const s = String(text).replaceAll("\n", "↵").replaceAll("\t", "⇥");
    return s.length > 16 ? s.slice(0, 15) + "…" : s;
  }

  function allSteps(trace = T.trace) {
    if (!trace) return [];
    const prompt = (trace.prompt || []).map((t, i) => ({...t, phase: t.phase || "prompt", _kind: "prompt", _genIdx: -1, _idx: i}));
    const gen = (trace.tokens || []).map((t, i) => ({...t, phase: t.phase || "answer", _kind: "gen", _genIdx: i, _idx: prompt.length + i}));
    return prompt.concat(gen);
  }

  function biasList() {
    return Array.from(T.biases.values()).map(b => [b.id, b.value]);
  }

  function setBias(id, value, text) {
    const cleanText = text ?? tokText(id);
    if (value === null || value === undefined) T.biases.delete(id);
    else if (value === false) T.biases.set(id, {id, text: cleanText, value: false});
    else {
      const clamped = Math.max(-100, Math.min(100, Number(value) || 0));
      T.biases.set(id, {id, text: cleanText, value: clamped});
    }
    renderBiases();
    drawTraceOverlay();
  }

  function nudgeBias(id, delta, text) {
    const cur = T.biases.get(id);
    const prev = !cur ? 0 : cur.value === false ? -25 : Number(cur.value);
    setBias(id, prev + delta, text);
  }

  // ---------------------------------------------------------------- auto-open & loading
  function findMatchingEntry(trace) {
    if (!trace) return null;
    const raw = (trace.modelPath || "").replace(/[\\/]+$/, "");
    const base = raw ? raw.split(/[\\/]+/).pop() : "";
    let entry = raw ? matchEntry(raw) : null;
    if (!entry && base) {
      entry = M.models.find(m => m.readable && m.kind !== "loaded" && (m.label === base || m.path.endsWith("/" + base) || m.path.endsWith("\\" + base)));
    }
    if (!entry && trace.label) {
      const cleanLabel = trace.label.split(" · ")[0].trim();
      entry = M.models.find(m => m.readable && (m.label.startsWith(cleanLabel) || m.label.includes(cleanLabel)));
    }
    return entry || null;
  }

  function firstGenStep(trace) {
    if (!trace) return 0;
    const pLen = (trace.prompt || []).length;
    return (trace.tokens || []).length ? pLen : 0;
  }

  window.traceDimActive = function () {
    return Boolean(T.visible && T.trace && mapActive() && mapView() && (!$("tr-dim") || $("tr-dim").checked));
  };

  function refreshMapColors() {
    if (typeof recolor === "function" && M.n) recolor();
  }

  window.maybeAutoOpenTraceMap = async function () {
    const wantsTrace = location.search.includes("trace=1") || location.hash.includes("trace=1");
    try {
      const res = await api("trace/last");
      if (res && res.trace && res.trace.tokens && res.trace.tokens.length) {
        T.trace = res.trace;
        T.step = firstGenStep(res.trace);
        if (wantsTrace) {
          T.visible = true;
          const entry = findMatchingEntry(res.trace);
          if (entry) {
            ModelPicker.currentId = entry.id;
            ModelPicker.label(entry.label);
            await openModel(entry.id);
            return true;
          }
        }
      }
    } catch (_) { /* ignore when no trace saved yet */ }
    return false;
  };

  window.onMapReadyForTrace = function () {
    syncRuntimeBanner();
    if (T.trace) {
      renderAll();
      if (T.visible) {
        showUI(true);
        if ($("tr-follow") && $("tr-follow").checked) followStep(T.step);
        else fitTrace();
      }
    } else if (T.visible) {
      loadLastTrace();
    }
  };

  window.onMapTokenChanged = function () {
    if (T.visible && T.trace) renderMapTokenActions();
  };

  async function loadLastTrace() {
    setForkStatus("Loading latest Live Trace…");
    try {
      const res = await api("trace/last");
      if (!res || !res.trace || !(res.trace.tokens || []).length) {
        setForkStatus("No Live Trace recorded yet. Run a prompt on /trace first.", true);
        return false;
      }
      T.trace = res.trace;
      T.fork = null;
      T.step = firstGenStep(res.trace);
      T.visible = true;
      showUI(true);
      renderAll();
      setForkStatus("Loaded trace (" + (res.trace.tokens || []).length + " generated tokens).");
      if (mapActive()) {
        if ($("tr-follow") && $("tr-follow").checked) followStep(T.step);
        else fitTrace();
      }
      return true;
    } catch (error) {
      setForkStatus(error.message, true);
      return false;
    }
  }

  function showUI(on) {
    T.visible = on;
    const btn = $("toggle-trace");
    if (btn) btn.setAttribute("aria-pressed", String(on));
    const bar = $("trace-bar");
    if (bar) bar.hidden = !on;
    const ed = $("thought-editor");
    if (ed) ed.hidden = !(on && T.trace);
    refreshMapColors();
    drawTraceOverlay();
  }

  // ---------------------------------------------------------------- playback & camera
  function followStep(idx) {
    if (!mapActive() || !mapView()) return;
    const steps = allSteps();
    const cur = steps[idx];
    if (!cur || !(cur.id >= 0 && cur.id < M.n)) return;
    if ($("tr-follow") && $("tr-follow").checked) {
      animateTo(M.pos[2 * cur.id], M.pos[2 * cur.id + 1], Math.max(M.view.zoom, 6), 220);
    }
  }

  window.currentTraceTokenId = function () {
    const cur = allSteps()[T.step];
    return cur && Number.isInteger(cur.id) ? cur.id : -1;
  };

  function goToStep(idx, {fromScrub = false} = {}) {
    const steps = allSteps();
    if (!steps.length) return;
    T.step = Math.max(0, Math.min(steps.length - 1, idx));
    renderStepInfo();
    renderStepInspector();
    if (!fromScrub) {
      followStep(T.step);
      if (!mapView() && mapActive() && !T.playing) {
        const cur = steps[T.step];
        if (cur && cur.id >= 0 && cur.id < M.n) selectMapToken(cur.id);
      }
    }
    drawTraceOverlay();
  }

  function stopPlayback() {
    T.playing = false;
    clearInterval(T.playTimer);
    T.playTimer = null;
    if ($("tr-play")) $("tr-play").textContent = "▶";
  }

  function togglePlayback() {
    if (T.playing) {
      stopPlayback();
      return;
    }
    const steps = allSteps();
    if (!steps.length) return;
    if (T.step >= steps.length - 1) T.step = (T.trace.prompt || []).length;
    T.playing = true;
    $("tr-play").textContent = "⏸";
    T.playTimer = setInterval(() => {
      const all = allSteps();
      if (T.step >= all.length - 1) {
        stopPlayback();
        return;
      }
      goToStep(T.step + 1);
    }, 380);
  }

  // ---------------------------------------------------------------- UI rendering
  function renderStrip() {
    const strip = $("tr-strip");
    if (!strip) return;
    const steps = allSteps();
    const buttons = steps.map((t, i) => {
      const b = el("button", "tr-tok " + (t.phase || "answer"), shortTok(t.text ?? tokText(t.id)));
      if (t.anomaly) b.classList.add("anomaly");
      b.type = "button";
      b.title = "Step " + i + " · #" + t.id + " · " + (t.phase || "answer");
      if (i === T.step) b.setAttribute("aria-current", "step");
      b.onclick = () => { stopPlayback(); goToStep(i); };
      return b;
    });
    strip.replaceChildren(...buttons);
    const active = strip.querySelector('[aria-current="step"]');
    if (active) active.scrollIntoView({block: "nearest", inline: "center"});
  }

  function renderStepInfo() {
    const steps = allSteps();
    const scrub = $("tr-scrub");
    if (scrub) {
      scrub.max = Math.max(0, steps.length - 1);
      scrub.value = String(T.step);
    }
    const cur = steps[T.step];
    const info = $("tr-step-info");
    if (info) {
      if (!cur) info.textContent = "0 / 0";
      else info.textContent = (T.step + 1) + " / " + steps.length + " · " + (cur.phase || "answer");
    }
    const strip = $("tr-strip");
    if (strip) {
      for (const [i, btn] of [...strip.children].entries()) {
        if (i === T.step) btn.setAttribute("aria-current", "step");
        else btn.removeAttribute("aria-current");
      }
      const active = strip.children[T.step];
      if (active) active.scrollIntoView({block: "nearest", inline: "center"});
    }
  }

  function renderStepInspector() {
    const steps = allSteps();
    const cur = steps[T.step];
    const head = $("te-step-head");
    const altsBox = $("te-alts");
    if (!head || !altsBox) return;
    if (!cur) {
      head.textContent = "No trace loaded.";
      altsBox.replaceChildren();
      return;
    }
    const prob = cur.prob !== null && cur.prob !== undefined ? (cur.prob * 100).toFixed(1) + "%" : "—";
    const ent = cur.entropy !== null && cur.entropy !== undefined ? " · H=" + cur.entropy.toFixed(2) : "";
    head.textContent = "#" + cur.id + " " + JSON.stringify(cur.text ?? tokText(cur.id))
      + " · " + (cur.phase || "answer") + " · p=" + prob + ent;

    const alts = cur.top || [];
    if (!alts.length) {
      altsBox.replaceChildren(el("div", "muted", cur._kind === "prompt"
        ? "Prompt token (select a generated Thinking/Answer token to inspect alternatives)."
        : "No top-k alternatives recorded for this step."));
    } else {
      altsBox.replaceChildren(...alts.map(alt => {
        const row = el("div", "te-row");
        row.append(
          el("span", "te-tok", shortTok(alt.text ?? tokText(alt.id))),
          el("span", "te-prob", alt.prob != null ? (alt.prob * 100).toFixed(1) + "%" : "—")
        );
        const forkBtn = el("button", "button mini boost", "Fork");
        forkBtn.type = "button";
        forkBtn.title = "Force this token at this step and re-run reasoning";
        forkBtn.onclick = () => runFork({fromCurrentStep: true, forceTokenId: alt.id, forceTokenText: alt.text});

        const plusBtn = el("button", "button mini boost", "+5");
        plusBtn.type = "button";
        plusBtn.onclick = () => nudgeBias(alt.id, 5, alt.text);

        const minusBtn = el("button", "button mini", "-5");
        minusBtn.type = "button";
        minusBtn.onclick = () => nudgeBias(alt.id, -5, alt.text);

        const banBtn = el("button", "button mini ban", "Ban");
        banBtn.type = "button";
        banBtn.onclick = () => setBias(alt.id, false, alt.text);

        row.append(forkBtn, plusBtn, minusBtn, banBtn);
        return row;
      }));
    }
    renderMapTokenActions();
    renderBiases();
    renderComparison();
  }

  function renderMapTokenActions() {
    const box = $("te-map-box");
    const inner = $("te-map-token");
    if (!box || !inner) return;
    if (!(M.selected >= 0 && M.selected < M.n) || !T.trace) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    const id = M.selected;
    const label = tokText(id);
    const title = el("div", "te-tok", "#" + id + " " + JSON.stringify(label)
      + (M.neighbors && M.neighbors.length ? " (" + M.neighbors.length + " neighbors)" : ""));
    const btns = el("div", "te-btn-row");

    const force = el("button", "button mini boost", "Force here");
    force.type = "button";
    force.onclick = () => runFork({fromCurrentStep: true, forceTokenId: id, forceTokenText: label});

    const boost = el("button", "button mini boost", "Boost +5");
    boost.type = "button";
    boost.onclick = () => nudgeBias(id, 5, label);

    const lower = el("button", "button mini", "Lower -5");
    lower.type = "button";
    lower.onclick = () => nudgeBias(id, -5, label);

    const ban = el("button", "button mini ban", "Ban (-∞)");
    ban.type = "button";
    ban.onclick = () => setBias(id, false, label);

    btns.append(force, boost, lower, ban);
    if (M.neighbors && M.neighbors.length) {
      const banGroup = el("button", "button mini ban", "Ban + neighbors");
      banGroup.type = "button";
      banGroup.title = "Ban this token and its " + M.neighbors.length + " nearest semantic neighbors";
      banGroup.onclick = () => {
        setBias(id, false, label);
        for (const nid of M.neighbors) setBias(nid, false, tokText(nid));
        setForkStatus("Banned #" + id + " + " + M.neighbors.length + " semantic neighbors.");
      };
      btns.append(banGroup);
    }
    inner.replaceChildren(title, btns);
  }

  function renderBiases() {
    const box = $("te-biases");
    const clearBtn = $("te-clear-bias");
    if (!box) return;
    const items = Array.from(T.biases.values());
    if (clearBtn) clearBtn.hidden = !items.length;
    if (!items.length) {
      box.replaceChildren(el("div", "muted", "None. Ban or boost tokens from alternatives or the map."));
      return;
    }
    box.replaceChildren(...items.map(b => {
      const row = el("div", "te-row");
      row.append(el("span", "te-tok", "#" + b.id + " " + shortTok(b.text)));
      if (b.value === false) {
        const badge = el("button", "button mini ban", "Ban (-∞)");
        badge.type = "button";
        badge.title = "Click to switch to numeric bias (-20)";
        badge.onclick = () => setBias(b.id, -20, b.text);
        row.append(badge);
      } else {
        const num = document.createElement("input");
        num.type = "number"; num.min = "-100"; num.max = "100"; num.step = "1";
        num.value = String(b.value);
        num.setAttribute("aria-label", "Logit bias for token " + b.id);
        num.onchange = () => setBias(b.id, num.value, b.text);
        row.append(num);
      }
      const del = el("button", "button mini", "×");
      del.type = "button";
      del.onclick = () => setBias(b.id, null);
      row.append(del);
      return row;
    }));
  }

  function renderComparison() {
    const box = $("te-compare");
    if (!box) return;
    if (!T.fork) {
      box.hidden = true;
      if ($("te-promote")) $("te-promote").hidden = true;
      return;
    }
    box.hidden = false;
    if ($("te-promote")) $("te-promote").hidden = !(T.fork.tokens && T.fork.tokens.length && !T.controller);
    const origSlice = (T.trace.tokens || []).slice(T.fork.genStart).map(t => t.text ?? "").join("");
    const forkText = (T.fork.tokens || []).map(t => t.text ?? "").join("");
    box.replaceChildren(
      el("div", "te-subhead", "Original from step " + (T.fork.genStart + 1)),
      el("div", "te-diff-box", origSlice || "(empty)"),
      el("div", "te-subhead", "Fork (" + (T.fork.tokens || []).length + " tokens)"),
      el("div", "te-diff-box", forkText || "(streaming…)")
    );
  }

  async function syncRuntimeBanner() {
    const box = $("te-sync");
    if (!box || !M.entry || M.entry.kind === "loaded") { if (box) box.hidden = true; return; }
    try {
      const info = await api("trace/info");
      const activePath = (info.runtime === "llama" && info.llama && info.llama.path) || info.source || "";
      const mapped = (M.entry.path || "").replace(/[\\/]+$/, "");
      if (activePath && (activePath === mapped || activePath.endsWith("/" + M.entry.label))) {
        box.hidden = true;
        return;
      }
      if (!(M.entry.run && M.entry.run.ok)) { box.hidden = true; return; }
      const msg = el("span", "", activePath ? "Live runtime uses a different model. " : "No live runtime active yet. ");
      const btn = el("button", "button mini boost", "Activate " + M.entry.label);
      btn.type = "button";
      btn.onclick = async () => {
        btn.disabled = true;
        setForkStatus("Activating " + M.entry.label + " for Thought steering…");
        try {
          await ModelPicker.runModel(M.entry);
          setForkStatus("Activated " + M.entry.label + " for live tracing & steering.");
          box.hidden = true;
        } catch (e) {
          setForkStatus(e.message, true);
          btn.disabled = false;
        }
      };
      box.replaceChildren(msg, btn);
      box.hidden = false;
    } catch (_) { box.hidden = true; }
  }

  function renderAll() {
    showUI(T.visible);
    renderStrip();
    renderStepInfo();
    renderStepInspector();
    drawTraceOverlay();
  }

  function setForkStatus(text, isErr = false) {
    const node = $("te-fork-status");
    if (!node) return;
    node.textContent = text;
    node.className = "te-status" + (isErr ? " err" : "");
  }

  function anomalySettings(runtime) {
    const field = $("anomaly-factor");
    const raw = field ? field.value.trim() : "";
    if (!raw) return {};
    if (runtime === "llama") {
      throw Error("Anomaly stop needs exact entropy; use the transformers backend.");
    }
    const factor = Number(raw);
    if (!Number.isFinite(factor) || factor < 1 || factor > 1000) {
      throw Error("Anomaly stop factor must be a number between 1 and 1000.");
    }
    return {anomaly_factor: factor};
  }

  function handleForkAnomaly(ev) {
    if (T.fork) {
      T.fork.anomaly = ev;
      const tok = (T.fork.tokens || []).find(t => t.i === ev.i);
      if (tok) tok.anomaly = true;
    }
    setForkStatus("Anomaly stop at token #" + ev.i + ": entropy "
      + Number(ev.entropy).toFixed(2) + " vs baseline "
      + Number(ev.baseline).toFixed(2) + " (x" + ev.factor + ")", true);
    renderComparison();
    drawTraceOverlay();
  }

  // ---------------------------------------------------------------- streaming fork
  async function runFork({fromCurrentStep = true, forceTokenId = null, forceTokenText = ""} = {}) {
    if (!T.trace) return;
    if (T.controller) { T.controller.abort(); T.controller = null; }
    stopPlayback();

    let info;
    try {
      info = await api("trace/info");
    } catch (error) {
      setForkStatus(error.message, true);
      return;
    }
    let runtime = info.runtime;
    if (!runtime) {
      if (info.llama) runtime = "llama";
      else if (info.loaded || info.source) runtime = "transformers";
    }
    if (!runtime) {
      setForkStatus("No active model runtime. Pick a model on /trace (Choose model) first to re-run.", true);
      return;
    }
    let anomaly;
    try {
      anomaly = anomalySettings(runtime);
    } catch (error) {
      setForkStatus(error.message, true);
      return;
    }

    const steps = allSteps();
    const cur = steps[T.step];
    const genStart = !fromCurrentStep || !cur || cur._kind === "prompt" ? 0 : cur._genIdx;
    const promptTokens = T.trace.prompt || [];
    const genPrefix = (T.trace.tokens || []).slice(0, genStart);
    const prefixItems = promptTokens.concat(genPrefix);
    if (prefixItems.some(t => !Number.isInteger(t.id) || t.id < 0)) {
      setForkStatus("A trace token has no id to continue from.", true);
      return;
    }
    const prefixIds = prefixItems.map(t => t.id);
    if (!prefixIds.length) {
      setForkStatus("Trace prefix has no token IDs to continue from.", true);
      return;
    }

    const forcedText = forceTokenId !== null ? (forceTokenText || tokText(forceTokenId)) : "";
    const injectedSuffix = ($("te-suffix") ? $("te-suffix").value : "") || "";
    const prefixText = (T.trace.meta && T.trace.meta.promptText ? T.trace.meta.promptText : promptTokens.map(t => t.text ?? "").join(""))
      + genPrefix.map(t => t.text ?? "").join("")
      + forcedText;

    const sendIds = forceTokenId !== null ? prefixIds.concat([forceTokenId]) : prefixIds;
    const origSettings = (T.trace.meta && T.trace.meta.settings) || {};

    const syntheticStart = forceTokenId !== null ? [{
      type: "token", i: 0, id: forceTokenId, text: forcedText,
      phase: cur ? (cur.phase || "thinking") : "thinking",
      logprob: null, prob: null, entropy: null, top: [], forced: true,
    }] : [];

    T.fork = {
      fromStep: promptTokens.length + genStart,
      genStart,
      prefixIds,
      tokens: syntheticStart,
      status: "running",
    };
    const controller = new AbortController();
    T.controller = controller;
    if ($("te-stop")) $("te-stop").hidden = false;
    if ($("te-fork-step")) $("te-fork-step").disabled = true;
    if ($("te-fork-prompt")) $("te-fork-prompt").disabled = true;
    setForkStatus("Forking " + (forceTokenId !== null ? "with forced #" + forceTokenId : "from step " + (genStart + 1)) + "…");
    renderComparison();
    drawTraceOverlay();
    const forkStarted = Date.now();
    let waitTimer = setInterval(() => {
      if (T.fork && T.fork.tokens.length <= syntheticStart.length) {
        const sec = Math.floor((Date.now() - forkStarted) / 1000);
        if (sec >= 2) setForkStatus("Waiting for model slot (another request may be busy)… " + sec + "s");
      }
    }, 1000);

    try {
      const response = await fetch("/api/stream", {
        method: "POST",
        signal: controller.signal,
        headers: {"Content-Type": "application/json", "X-Workspace-Key": key, "Accept": "application/x-ndjson"},
        body: JSON.stringify({
          runtime,
          source: runtime === "transformers" ? (info.source || "") : "",
          prompt: "",
          prefix_ids: sendIds,
          prefix_text: prefixText,
          suffix: injectedSuffix,
          logit_bias: biasList(),
          mode: origSettings.mode || "raw",
          thinking: origSettings.thinking || "default",
          thinking_level: origSettings.thinking_level || "default",
          max_tokens: origSettings.max_tokens ?? 1024,
          top_k: origSettings.top_k || 8,
          temperature: origSettings.temperature ?? null,
          seed: origSettings.seed ?? null,
          top_p: origSettings.top_p ?? null,
          lens: false,
          ...anomaly,
          ephemeral: true,
        }),
      });
      if (!response.ok) {
        let msg = "HTTP " + response.status;
        try { msg = (await response.json()).error || msg; } catch (_) {}
        throw new Error(msg);
      }
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      let buffer = "";
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        buffer += value;
        const lines = buffer.split("\n");
        buffer = lines.pop();
        for (const line of lines) {
          if (!line.trim()) continue;
          const ev = JSON.parse(line);
          if (ev.type === "error") throw new Error(ev.message);
          if (ev.type === "token") {
            if (waitTimer) { clearInterval(waitTimer); waitTimer = null; }
            T.fork.tokens.push(ev);
            setForkStatus("Forking… " + T.fork.tokens.length + " tokens");
            renderComparison();
            drawTraceOverlay();
          } else if (ev.type === "anomaly") {
            handleForkAnomaly(ev);
          } else if (ev.type === "done") {
            T.fork.status = "done";
            setForkStatus("Fork done · " + T.fork.tokens.length + " tokens (" + (ev.stop || "done") + ")");
          }
        }
      }
      if (buffer.trim()) {
        const ev = JSON.parse(buffer);
        if (ev.type === "error") throw new Error(ev.message);
        if (ev.type === "anomaly") handleForkAnomaly(ev);
        if (ev.type === "done") {
          T.fork.status = "done";
          setForkStatus("Fork done · " + T.fork.tokens.length + " tokens (" + (ev.stop || "done") + ")");
        }
      }
    } catch (error) {
      if (error.name === "AbortError") setForkStatus("Fork stopped (" + T.fork.tokens.length + " tokens).");
      else setForkStatus(error.message, true);
    } finally {
      if (waitTimer) { clearInterval(waitTimer); waitTimer = null; }
      if (T.controller === controller) T.controller = null;
      if ($("te-stop")) $("te-stop").hidden = true;
      if ($("te-fork-step")) $("te-fork-step").disabled = false;
      if ($("te-fork-prompt")) $("te-fork-prompt").disabled = false;
      renderComparison();
      drawTraceOverlay();
    }
  }

  function promoteFork() {
    if (!T.trace || !T.fork || !T.fork.tokens.length) return;
    const prefix = (T.trace.tokens || []).slice(0, T.fork.genStart);
    T.trace = {
      ...T.trace,
      tokens: prefix.concat(T.fork.tokens),
    };
    const nextStep = T.fork.fromStep;
    T.fork = null;
    T.step = Math.min(allSteps().length - 1, nextStep);
    renderAll();
    setForkStatus("Fork promoted to active trace.");
  }

  // ---------------------------------------------------------------- overlay drawing
  function toPt(id) {
    if (!(id >= 0 && id < M.n)) return null;
    return toScreen(id);
  }

  function visibleRange() {
    const steps = allSteps();
    const includePrompt = $("tr-prompt") && $("tr-prompt").checked;
    const promptLen = (T.trace && T.trace.prompt ? T.trace.prompt.length : 0);
    const startIdx = includePrompt ? 0 : Math.min(promptLen, steps.length);
    return {steps, startIdx};
  }

  function fitTrace() {
    if (!mapActive() || !mapView() || !T.trace) return;
    const {steps, startIdx} = visibleRange();
    let list = steps.slice(startIdx);
    if (T.fork && T.fork.tokens && T.fork.tokens.length) list = list.concat(T.fork.tokens);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, count = 0;
    for (const item of list) {
      if (!(item.id >= 0 && item.id < M.n)) continue;
      const x = M.pos[2 * item.id], y = M.pos[2 * item.id + 1];
      if (x < x0) x0 = x; if (x > x1) x1 = x;
      if (y < y0) y0 = y; if (y > y1) y1 = y;
      count++;
    }
    if (!count) return;
    const span = Math.max(x1 - x0, y1 - y0, 0.04);
    const zoom = Math.max(0.8, Math.min(40, 1.4 / span));
    animateTo((x0 + x1) / 2, (y0 + y1) / 2, zoom, 350);
  }

  function drawArrow(ctx, ax, ay, bx, by, size = 6) {
    const dx = bx - ax, dy = by - ay;
    const dist = Math.hypot(dx, dy);
    if (dist < 14) return;
    const ux = dx / dist, uy = dy / dist;
    const tipX = bx - ux * 5, tipY = by - uy * 5;
    ctx.beginPath();
    ctx.moveTo(tipX, tipY);
    ctx.lineTo(tipX - ux * size - uy * (size * 0.55), tipY - uy * size + ux * (size * 0.55));
    ctx.lineTo(tipX - ux * size + uy * (size * 0.55), tipY - uy * size - ux * (size * 0.55));
    ctx.closePath();
    ctx.fill();
  }

  function drawPolyline(ctx, pts, colorFor, width, alpha, arrows = false) {
    if (pts.length < 2) return;
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], b = pts[i];
      if (!a.pt || !b.pt) continue;
      const color = colorFor(b);
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(a.pt[0], a.pt[1]);
      ctx.lineTo(b.pt[0], b.pt[1]);
      ctx.stroke();
      if (arrows) drawArrow(ctx, a.pt[0], a.pt[1], b.pt[0], b.pt[1]);
    }
    ctx.restore();
  }

  function drawDots(ctx, pts, colorFor, radius, alpha) {
    ctx.save();
    ctx.globalAlpha = alpha;
    for (const item of pts) {
      if (!item.pt) continue;
      ctx.fillStyle = colorFor(item);
      ctx.beginPath();
      ctx.arc(item.pt[0], item.pt[1], radius, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  function drawPill(ctx, x, y, text, bg, fg) {
    ctx.save();
    ctx.font = '11px ui-monospace, Consolas, monospace';
    const w = ctx.measureText(text).width + 10;
    const h = 18;
    const rx = Math.round(x + 8), ry = Math.round(y - h - 4);
    ctx.fillStyle = bg;
    ctx.strokeStyle = fg;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(rx, ry, w, h, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = fg;
    ctx.fillText(text, rx + 5, ry + 13);
    ctx.restore();
  }

  window.drawTraceOverlay = function () {
    const canvas = $("trace-canvas");
    const mapCanvas = $("map-canvas");
    if (!canvas || !mapCanvas) return;
    const dpr = window.devicePixelRatio || 1;
    const w = mapCanvas.clientWidth, h = mapCanvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (!T.visible || !T.trace || !mapActive() || !mapView()) return;

    const {steps, startIdx} = visibleRange();
    const origPts = steps.map(t => ({...t, pt: toPt(t.id)}));
    const shownPts = origPts.slice(startIdx);
    const localStep = Math.max(0, T.step - startIdx);
    const showOrig = T.which !== "fork";
    const showFork = T.which !== "orig" && T.fork && T.fork.tokens.length;

    if (showOrig && shownPts.length) {
      drawPolyline(ctx, shownPts, t => PHASE_COLORS[t.phase] || "#c49bff", 1.2, showFork ? 0.16 : 0.22);
      const upto = T.step >= startIdx ? shownPts.slice(0, localStep + 1) : [];
      if (upto.length) {
        drawPolyline(ctx, upto, t => PHASE_COLORS[t.phase] || "#c49bff", 2.0, showFork ? 0.45 : 0.65);
        const recent = upto.slice(Math.max(0, upto.length - 12));
        drawPolyline(ctx, recent, t => PHASE_COLORS[t.phase] || "#c49bff", 3.0, showFork ? 0.65 : 0.98, !showFork);
        drawDots(ctx, upto, t => PHASE_COLORS[t.phase] || "#c49bff", 3.4, showFork ? 0.55 : 0.92);
      }
    }

    if (showFork) {
      const anchor = origPts[Math.max(0, T.fork.fromStep - 1)];
      const fPts = T.fork.tokens.map(t => ({...t, pt: toPt(t.id)}));
      const joined = anchor && anchor.pt ? [anchor, ...fPts] : fPts;
      drawPolyline(ctx, joined, t => FORK_COLORS[t.phase] || "#38bdf8", 3.0, 0.98, true);
      drawDots(ctx, fPts, t => FORK_COLORS[t.phase] || "#38bdf8", 4.4, 1.0);
    }

    // Anomaly-flagged tokens: recorded anomaly:true (original trace re-render)
    // or a live fork entropy-spike stop. Red ring around the map dot.
    const anomalyPts = origPts.filter(t => t.anomaly && t.pt).concat(
      T.fork && T.fork.tokens
        ? T.fork.tokens.filter(t => t.anomaly).map(t => ({...t, pt: toPt(t.id)})).filter(t => t.pt)
        : []);
    for (const t of anomalyPts) {
      ctx.save();
      ctx.strokeStyle = "#ff5252";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(t.pt[0], t.pt[1], 8, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // Active biases shown as clear rings on the semantic map
    for (const b of T.biases.values()) {
      const p = toPt(b.id);
      if (!p) continue;
      const bad = b.value === false || b.value < 0;
      ctx.save();
      ctx.strokeStyle = bad ? "#ff6b6b" : "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(p[0], p[1], 8.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = bad ? "#ff6b6b" : "#38bdf8";
      ctx.font = 'bold 11px ui-monospace, Consolas, monospace';
      ctx.fillText(bad ? "✕" : "+", p[0] - 3.5, p[1] + 4);
      ctx.restore();
    }

    // Current step + candidate alternatives rays
    const cur = origPts[T.step];
    const prev = T.step > 0 ? origPts[T.step - 1] : null;
    if (cur && cur.pt) {
      const originPt = prev && prev.pt ? prev.pt : cur.pt;
      const alts = (cur.top || []).slice(0, 6);
      ctx.save();
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1.4;
      for (const alt of alts) {
        if (alt.id === cur.id) continue;
        const ap = toPt(alt.id);
        if (!ap) continue;
        ctx.strokeStyle = "rgba(255, 216, 102, 0.6)";
        ctx.beginPath();
        ctx.moveTo(originPt[0], originPt[1]);
        ctx.lineTo(ap[0], ap[1]);
        ctx.stroke();
        ctx.fillStyle = "#ffd866";
        ctx.beginPath();
        ctx.arc(ap[0], ap[1], 3.5, 0, Math.PI * 2);
        ctx.fill();
        if (alt.prob != null && alt.prob >= 0.03) {
          drawPill(ctx, ap[0], ap[1], shortTok(alt.text) + " " + Math.round(alt.prob * 100) + "%", "#151922e8", "#ffd866");
        }
      }
      ctx.restore();

      const cColor = PHASE_COLORS[cur.phase] || "#7cc4ff";
      ctx.save();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(cur.pt[0], cur.pt[1], 9, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = cColor;
      ctx.beginPath();
      ctx.arc(cur.pt[0], cur.pt[1], 5, 0, Math.PI * 2);
      ctx.fill();
      const probLabel = cur.prob != null ? " " + Math.round(cur.prob * 100) + "%" : "";
      drawPill(ctx, cur.pt[0], cur.pt[1], "#" + (T.step + 1) + " " + shortTok(cur.text ?? tokText(cur.id)) + probLabel, "#0f1218f0", cColor);
      ctx.restore();
    }
  };

  // ---------------------------------------------------------------- event wiring
  if ($("toggle-trace")) {
    $("toggle-trace").onclick = async () => {
      if (T.visible) {
        stopPlayback();
        showUI(false);
        return;
      }
      if (!T.trace) {
        const ok = await loadLastTrace();
        if (!ok) showUI(true);
      } else {
        showUI(true);
        renderAll();
      }
    };
  }
  if ($("tr-play")) $("tr-play").onclick = togglePlayback;
  if ($("tr-prev")) $("tr-prev").onclick = () => { stopPlayback(); goToStep(T.step - 1); };
  if ($("tr-next")) $("tr-next").onclick = () => { stopPlayback(); goToStep(T.step + 1); };
  if ($("tr-scrub")) $("tr-scrub").oninput = e => { stopPlayback(); goToStep(Number(e.target.value), {fromScrub: true}); };
  if ($("tr-which")) $("tr-which").onchange = e => { T.which = e.target.value; drawTraceOverlay(); };
  if ($("tr-dim")) $("tr-dim").onchange = () => { refreshMapColors(); drawTraceOverlay(); };
  if ($("tr-prompt")) $("tr-prompt").onchange = () => drawTraceOverlay();
  if ($("tr-fit")) $("tr-fit").onclick = fitTrace;
  if ($("tr-reload")) $("tr-reload").onclick = loadLastTrace;
  if ($("tr-clear")) $("tr-clear").onclick = () => { stopPlayback(); showUI(false); };
  if ($("te-clear-bias")) $("te-clear-bias").onclick = () => { T.biases.clear(); renderBiases(); drawTraceOverlay(); };
  if ($("te-fork-step")) $("te-fork-step").onclick = () => runFork({fromCurrentStep: true});
  if ($("te-close-think")) $("te-close-think").onclick = () => {
    if (!T.trace || !$("te-suffix")) return;
    const steps = allSteps();
    const cur = steps[T.step];
    if (!cur || cur.phase !== "thinking") {
      setForkStatus("Current step is not in thinking; nothing to close.", true);
      return;
    }
    const promptTokens = T.trace.prompt || [];
    const genPrefix = (T.trace.tokens || []).slice(0, cur._genIdx + 1);
    const text = (T.trace.meta && T.trace.meta.promptText
      ? T.trace.meta.promptText
      : promptTokens.map(t => t.text ?? "").join(""))
      + genPrefix.map(t => t.text ?? "").join("");
    $("te-suffix").value = MC.closeMarkerFor(text) + "\n\n";
    setForkStatus("Inject box set to close thinking here. Re-run from step to continue as the answer.");
  };
  if ($("te-fork-prompt")) $("te-fork-prompt").onclick = () => runFork({fromCurrentStep: false});
  if ($("te-stop")) $("te-stop").onclick = () => T.controller && T.controller.abort();
  if ($("te-promote")) $("te-promote").onclick = promoteFork;
})();
