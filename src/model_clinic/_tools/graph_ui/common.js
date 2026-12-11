"use strict";
// Shared primitives for the workspace pages (graph, trace, step, chat).
// Zero build step: loaded as a classic deferred script before each page script.
// Everything here is framework-free and DOM/textContent based (no innerHTML),
// so token text from a model or an imported file can never inject markup.
window.MC = (() => {
  const RESTARTED = "Workspace restarted — refresh this tab (Ctrl+Shift+R) to reconnect.";

  function key() {
    const meta = document.querySelector('meta[name="workspace-key"]');
    return meta ? meta.content : "";
  }

  async function api(action, data = {}) {
    const response = await fetch("/api/" + action, {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Workspace-Key": key()},
      body: JSON.stringify(data),
    });
    if (response.status === 403) throw Error(RESTARTED);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Request failed");
    return result;
  }

  async function apiBinary(action, data = {}) {
    const response = await fetch("/api/" + action, {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Workspace-Key": key()},
      body: JSON.stringify(data),
    });
    if (response.status === 403) throw Error(RESTARTED);
    if (!response.ok) {
      let message = "Request failed";
      try { message = (await response.json()).error || message; } catch { /* keep default */ }
      throw new Error(message);
    }
    return response.arrayBuffer();
  }

  // POST an NDJSON stream, calling onRecord(parsed) per line. onRecord may
  // throw to abort handling; the reader is always cancelled afterwards.
  async function streamNdjson(path, body, {signal, onRecord} = {}) {
    const response = await fetch(path, {
      method: "POST", signal,
      headers: {"Content-Type": "application/json", "X-Workspace-Key": key(), "Accept": "application/x-ndjson"},
      body: JSON.stringify(body),
    });
    if (response.status === 403) throw Error(RESTARTED);
    if (!response.ok) {
      let message = "HTTP " + response.status;
      try { message = (await response.json()).error || message; } catch { /* keep status */ }
      throw new Error(message);
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    try {
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        buffer += value;
        const lines = buffer.split("\n");
        buffer = lines.pop();
        for (const line of lines) if (line.trim()) onRecord(JSON.parse(line));
      }
      if (buffer.trim()) onRecord(JSON.parse(buffer));
    } finally {
      await reader.cancel().catch(() => {});
    }
  }

  function probBucket(p) {
    if (p === null || p === undefined) return "";
    return p < 0.2 ? "0" : p < 0.5 ? "1" : p < 0.8 ? "2" : p < 0.97 ? "3" : "4";
  }
  function entropyBucket(h) {
    if (h === null || h === undefined) return "";
    return h < 0.1 ? "0" : h < 0.5 ? "1" : h < 1.5 ? "2" : h < 3 ? "3" : "4";
  }
  const LEGEND_COLORS = ["rgba(255,85,85,.55)", "rgba(255,140,70,.42)", "rgba(240,200,80,.30)",
    "rgba(140,200,120,.14)", "transparent"];
  function legendRows(mode) {
    if (mode === "prob") return {label: "Confidence of the emitted token",
      rows: [["<20%", 0], ["20–50%", 1], ["50–80%", 2], ["80–97%", 3], ["≥97%", 4]]};
    if (mode === "entropy") return {label: "Entropy of the next-token distribution (nats)",
      rows: [[">3", 0], ["1.5–3", 1], ["0.5–1.5", 2], ["0.1–0.5", 3], ["<0.1", 4]]};
    return null;
  }

  const LEVEL_LABELS = {
    default: "Default", off: "Off", on: "On", none: "None",
    minimal: "Minimal", low: "Low", medium: "Medium", high: "High", xhigh: "Extra high", max: "Max",
  };
  function levelLabel(level) {
    const name = String(level || "");
    return LEVEL_LABELS[name] || (name.charAt(0).toUpperCase() + name.slice(1));
  }
  function thinkingPayload(value) {
    if (value === "off" || value === "none") return {thinking: "off", thinking_level: "default"};
    if (value === "on") return {thinking: "on", thinking_level: "default"};
    if (value === "default" || !value) return {thinking: "default", thinking_level: "default"};
    return {thinking: "on", thinking_level: value};
  }
  // The marker that closes this model's thinking span, inferred from the text
  // already in context (mirrors THINK_CLOSE in token_stream.py). Harmony
  // channels close with <|end|>; anything else falls back to </think>.
  function closeMarkerFor(text) {
    const s = String(text || "");
    const pairs = [["<think>", "</think>"], ["<|begin_of_thought|>", "<|end_of_thought|>"],
                   ["<seed:think>", "</seed:think>"]];
    let best = null, bestPos = -1;
    for (const [open, close] of pairs) {
      for (const m of [open, close]) {
        const pos = s.lastIndexOf(m);
        if (pos > bestPos) { bestPos = pos; best = close; }
      }
    }
    if (best) return best;
    return s.includes("<|channel|>") ? "<|end|>" : "</think>";
  }

  // Chat-style status line: the element itself carries err/live classes.
  function setStatus(el, text, kind = "") {
    if (!el) return;
    el.textContent = text;
    el.className = kind === "error" ? "err" : kind === "live" ? "live" : "";
  }
  // Trace-style status: text in one node, kind class on a dot/indicator node.
  function setDotStatus(dotEl, textEl, text, kind = "") {
    if (textEl) textEl.textContent = text;
    if (dotEl) dotEl.className = kind ? "status-dot " + kind : "status-dot";
  }

  function esc(text) {
    return String(text).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  }
  function fmt(value, digits = 3) {
    return value === null || value === undefined || !Number.isFinite(value) ? null : value.toFixed(digits);
  }
  function pct(p) {
    if (p === null || p === undefined || !Number.isFinite(p)) return null;
    if (p >= 0.9995) return "100%";
    if (p < 0.0001) return p.toExponential(1);
    return (p * 100).toFixed(p < 0.01 ? 3 : 1) + "%";
  }

  function visible(text) {
    return JSON.stringify(text ?? "");
  }

  // One token <span>. dataset carries the page's click keys (chat: msg/i,
  // trace: k). visibleSpace dots whitespace-only tokens (trace always,
  // chat only in the Internals overlay).
  function tokenSpan(t, dataset = {}, {visibleSpace = false} = {}) {
    const node = document.createElement("span");
    node.className = "tok" + (t.phase ? " " + t.phase : "");
    if (t.phase === "marker") node.classList.add("marker");
    if (t.special) node.classList.add("special");
    for (const [name, value] of Object.entries(dataset)) node.dataset[name] = String(value);
    const pb = probBucket(t.prob), hb = entropyBucket(t.entropy);
    if (pb) node.dataset.pb = pb;
    if (hb) node.dataset.hb = hb;
    const text = t.text ?? "";
    if (text === "") {
      node.textContent = "∅#" + t.id;
      node.classList.add("special");
    } else if (visibleSpace && !text.trim()) {
      const ws = document.createElement("span");
      ws.className = "ws";
      ws.textContent = text.replaceAll(" ", "·").replaceAll("\t", "⇥");
      node.append(ws);
    } else if (text.includes("\n")) {
      const parts = text.split("\n");
      parts.forEach((part, i) => {
        if (part) node.append(part);
        if (i < parts.length - 1) {
          const mark = document.createElement("span");
          mark.className = "nl";
          mark.textContent = "↵";
          node.append(mark, "\n");
        }
      });
    } else {
      node.textContent = text;
    }
    return node;
  }

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  // Shared token inspector for /trace and /chat. opts:
  //   positionLabel, backend, prev (previous generated token, for gap timing),
  //   promptUnavailableNote (string shown instead of n/a for prompt tokens),
  //   noTopNote, noLensNote, onOpenStep (href), onOpenGraph (href),
  //   onFork (fn(token) -> adds a Fork button), onForceAlt (fn(token, alt) ->
  //   per-alternative Force buttons), onBanToken (fn(token) -> Ban+fork button),
  //   onCloseThinking (fn(token) -> Close-thinking+fork button, thinking only),
  //   onInsertText (fn(token, text) -> fork with operator text inserted at
  //   this token; the input is rendered next to its button).
  function renderTokenInspector(container, t, opts = {}) {
    container.replaceChildren();
    if (!t) {
      container.append(el("p", "muted", "Hover or click a token to see its probability, entropy, and alternatives."));
      return;
    }
    const promptNote = t.phase === "prompt" && opts.promptUnavailableNote ? opts.promptUnavailableNote : "n/a";
    const head = el("div", "token-head");
    head.append(document.createTextNode(visible(t.text ?? "")));
    head.append(el("span", "phase-tag " + (t.phase || ""), t.phase || ""));
    container.append(head);

    const facts = el("dl", "facts");
    const row = (name, value) => {
      facts.append(el("dt", "", name));
      const dd = el("dd");
      if (typeof value === "string") dd.textContent = value;
      else if (value) dd.append(value);
      facts.append(dd);
    };
    const naSpan = text => el("span", "na", text);
    row("Position", opts.positionLabel || (t.phase === "prompt" ? "prompt #" + t.i : "generated #" + t.i));
    row("Token id", String(t.id));
    row("Probability", pct(t.prob) ?? promptNote);
    row("Log prob", fmt(t.logprob, 4) ?? promptNote);
    if (t.entropy === null || t.entropy === undefined) {
      row("Entropy", t.phase === "prompt" ? promptNote : "n/a");
    } else {
      const parts = [(t.entropyKind === "lower-bound" ? "≥ " : "") + fmt(t.entropy) + " nats"];
      const dd = document.createDocumentFragment();
      dd.append(document.createTextNode(parts[0]));
      if (t.entropyKind === "lower-bound") dd.append(" ", naSpan("(lower bound from top-k)"));
      row("Entropy", dd);
    }
    row("Rank", t.rank ? "#" + t.rank + " of top " + (t.top ? t.top.length : 0)
      : (t.top && t.top.length ? "outside top " + t.top.length : "n/a"));
    if (t.t !== null && t.t !== undefined && t.phase !== "prompt") {
      row("Arrived", fmt(t.t / 1000, 3) + " s");
      if (opts.prev) row("Gap", fmt(t.t - opts.prev.t, 1) + " ms");
    }
    if (t.piece) row("Piece", t.piece);
    container.append(facts);

    if (t.top && t.top.length) {
      const max = Math.max(...t.top.map(a => a.prob || 0), 1e-9);
      container.append(el("h2", "", "Top " + t.top.length + " alternatives"));
      const table = el("table");
      const headRow = el("tr");
      const labels = ["#", "Token", "id", "p", ""];
      if (typeof opts.onForceAlt === "function") labels.push("Edit");
      for (const label of labels) {
        const th = el("th", label === "#" || label === "id" || label === "p" ? "n" : "", label);
        headRow.append(th);
      }
      table.append(headRow);
      t.top.forEach((a, i) => {
        const tr = el("tr", a.id === t.id ? "chosen" : "");
        tr.append(el("td", "n", String(i + 1)));
        const tokenCell = el("td", "t", visible(a.text));
        tokenCell.title = visible(a.text);
        tr.append(tokenCell);
        tr.append(el("td", "n", String(a.id)));
        tr.append(el("td", "n", pct(a.prob) ?? "n/a"));
        const cell = el("td");
        cell.style.width = "60px";
        const bar = el("div", "bar");
        bar.style.width = ((a.prob || 0) / max * 100).toFixed(1) + "%";
        cell.append(bar);
        tr.append(cell);
        if (typeof opts.onForceAlt === "function") {
          const editCell = el("td");
          const forceBtn = el("button", "", "Force");
          forceBtn.type = "button";
          forceBtn.title = "Fork the turn with this alternative forced at this step";
          forceBtn.addEventListener("click", () => opts.onForceAlt(t, a));
          editCell.append(forceBtn);
          tr.append(editCell);
        }
        table.append(tr);
      });
      container.append(table);
      if (t.topRest !== undefined) {
        container.append(el("p", "note", "Probability outside the top " + t.top.length + ": " + (pct(t.topRest) ?? "—")));
      }
    } else if (opts.noTopNote) {
      container.append(el("p", "note", opts.noTopNote));
    }

    if (t.lens && t.lens.length) {
      container.append(el("h2", "", "Logit lens (top token at each layer)"));
      const table = el("table");
      const headRow = el("tr");
      for (const label of ["Layer", "Top", "p", "p(emitted)"]) headRow.append(el("th", label === "Layer" || label === "p" ? "n" : "", label));
      table.append(headRow);
      for (const l of t.lens) {
        const tr = el("tr", l.id === t.id ? "chosen" : "");
        tr.append(el("td", "n", l.layer === 0 ? "emb" : String(l.layer)));
        tr.append(el("td", "t", visible(l.text)));
        tr.append(el("td", "n", pct(l.prob) ?? "n/a"));
        const cell = el("td");
        cell.style.width = "70px";
        const bar = el("div", "bar");
        bar.style.width = ((l.chosenProb || 0) * 100).toFixed(1) + "%";
        cell.append(bar);
        tr.append(cell);
        table.append(tr);
      }
      container.append(table);
    } else if (opts.noLensNote) {
      container.append(el("p", "note", opts.noLensNote));
    }

    const linkHref = value => (typeof value === "function" ? value(t) : value) || null;
    const stepHref = linkHref(opts.onOpenStep);
    if (stepHref) {
      const p = el("p", "note");
      const a = el("a", "", "Inspect this token’s forward pass ↗");
      a.href = stepHref;
      a.target = "_blank";
      a.rel = "noopener";
      p.append(a);
      if (opts.stepLinkNote) p.append(document.createTextNode(opts.stepLinkNote));
      container.append(p);
    }
    const graphHref = linkHref(opts.onOpenGraph);
    if (graphHref) {
      const p = el("p", "note");
      const a = el("a", "", "Find #" + t.id + " in the embedding graph ↗");
      a.href = graphHref;
      a.target = "_blank";
      a.rel = "noopener";
      p.append(a);
      container.append(p);
    }
    if (typeof opts.onFork === "function") {
      const button = el("button", "", "Fork here");
      button.type = "button";
      button.addEventListener("click", () => opts.onFork(t));
      container.append(button);
    }
    if (typeof opts.onBanToken === "function") {
      const banButton = el("button", "", "Ban token + fork before it");
      banButton.type = "button";
      banButton.addEventListener("click", () => opts.onBanToken(t));
      container.append(banButton);
    }
    if (typeof opts.onCloseThinking === "function" && t.phase === "thinking") {
      const closeButton = el("button", "", "Close thinking + fork here");
      closeButton.type = "button";
      closeButton.title = "Insert this model's end-of-thinking marker after this token and continue as the answer";
      closeButton.addEventListener("click", () => opts.onCloseThinking(t));
      container.append(closeButton);
    }
    if (typeof opts.onInsertText === "function") {
      const wrap = el("div", "");
      const input = el("input", "");
      input.type = "text";
      input.placeholder = "Text to insert here, e.g. Wait — recheck…";
      input.setAttribute("aria-label", "Text to insert at this token");
      const insertButton = el("button", "", "Fork with this text inserted");
      insertButton.type = "button";
      insertButton.disabled = true;
      input.addEventListener("input", () => { insertButton.disabled = !input.value.trim(); });
      insertButton.addEventListener("click", () => opts.onInsertText(t, input.value));
      wrap.append(input, insertButton);
      container.append(wrap);
    }
  }

  return {
    key, api, apiBinary, streamNdjson,
    probBucket, entropyBucket, LEGEND_COLORS, legendRows,
    LEVEL_LABELS, levelLabel, thinkingPayload, closeMarkerFor,
    setStatus, setDotStatus, esc, fmt, pct, visible,
    tokenSpan, renderTokenInspector,
  };
})();
