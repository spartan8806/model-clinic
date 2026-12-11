"use strict";
// The model picker shared by the graph, the Layer stepper, the Live trace and Long chats.
// It lists what the workspace scanned (this PC and the ssh machine) plus paths added by hand.
// mode "map": entries open the every-token map. mode "run": entries become the model that
// the Layer stepper and Live trace run, and each row says how it will run (or why it can't).
(function () {
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const post = (action, data = {}) => MC.api(action, data);
  const finiteNumber = value => Number.isFinite(value) ? value : null;
  const asObject = value => value && typeof value === "object" && !Array.isArray(value) ? value : null;
  const asString = value => typeof value === "string" ? value : "";
  const stepsText = job => {
    const steps = asObject(job) && Array.isArray(job.steps)
      ? job.steps.filter(step => typeof step === "string") : [];
    return steps.join("\n");
  };
  const size = bytes => {
    const value = finiteNumber(bytes);
    if (value === null || value < 0) return "";
    return value >= 1e9 ? (value / 1e9).toFixed(1) + " GB" : value >= 1e6 ? Math.round(value / 1e6) + " MB" : "";
  };

  const P = {
    mode: "map", entries: [], info: {}, filter: "", current: () => "", onPick: null, device: "cpu", showUnavailable: false,
    poll: null, panel: null, button: null, browsing: null, message: null, job: null, _watching: null,
    onJobUpdate: null, onJobDone: null,
    api: post,
    async init({mode, mount, current, onPick, onJobUpdate, onJobDone} = {}) {
      Object.assign(P, {
        mode, current: current || (() => ""), onPick,
        onJobUpdate: onJobUpdate || null, onJobDone: onJobDone || null,
      });
      const wrap = el("div", "mm-wrap");
      P.button = el("button", "mm-button");
      P.button.id = "model-picker";
      P.button.type = "button";
      P.button.setAttribute("aria-haspopup", "dialog");
      P.button.setAttribute("aria-expanded", "false");
      P.panel = el("div", "mm-panel");
      P.panel.id = "model-panel";
      P.panel.hidden = true;
      P.panel.setAttribute("role", "dialog");
      P.panel.setAttribute("aria-label", "Choose a model");
      wrap.append(P.button);
      document.body.append(P.panel);
      const mountEl = mount || document.getElementById("model-menu");
      if (mountEl) mountEl.replaceWith(wrap);
      else document.body.append(wrap);
      P.button.onclick = () => (P.panel.hidden ? P.open() : P.close());
      document.addEventListener("keydown", e => { if (e.key === "Escape") P.close(); });
      document.addEventListener("mousedown", e => {
        if (!P.panel.hidden && !P.panel.contains(e.target) && !P.button.contains(e.target)) P.close();
      });
      P.label();
      await P.refresh();
      P.watch();
    },
    label(text) {
      if (!P.button) return;
      let currentName = "";
      try { currentName = P.current() || ""; } catch (_) { currentName = ""; }
      const name = text || currentName || "Choose a model";
      P.button.replaceChildren(el("small", "", "Model"), name + " ▾");
      P.button.title = "Scan results for this PC and the ssh machine; add a path by hand";
    },
    open() {
      P.panel.hidden = false;
      P.button.setAttribute("aria-expanded", "true");
      P.render();
      P.refresh().catch(() => {});
    },
    close() {
      P.panel.hidden = true;
      P.button.setAttribute("aria-expanded", "false");
    },
    async refresh(call = "models", data = {}) {
      const result = await post(call, data);
      const safe = asObject(result) || {};
      P.info = safe;
      if (Array.isArray(safe.models)) {
        P.entries = safe.models.filter(entry => entry && typeof entry === "object");
      } else if ("models" in safe) {
        P.entries = [];
      } else if (!Array.isArray(P.entries)) {
        P.entries = [];
      }
      const activeJob = asObject(safe.activeJob);
      if (P.mode === "run" && activeJob && activeJob.job && P._watching !== activeJob.job) {
        P.job = activeJob;
        P.watchJob(activeJob.job);
      }
      if (P.onEntries) P.onEntries(P.entries, safe);
      if (P.panel && !P.panel.hidden) P.render();
      return safe;
    },
    // keep scan/ssh progress current while the panel is open or a scan is running
    watch() {
      clearInterval(P.poll);
      P.poll = setInterval(async () => {
        if (P.mode === "run") P.label();
        const info = asObject(P.info) || {};
        const busy = info.scan && info.scan.state === "running"
          || info.remote && ["checking", "scanning"].includes(info.remote.state);
        if (!busy) return;
        try {
          const s = asObject(await post("models/status"));
          if (!s) return;
          const was = info;
          P.info = {...was, ...s};
          const done = was.scan && was.scan.state === "running" && s.scan?.state !== "running"
            || was.remote && ["checking", "scanning"].includes(was.remote.state) && !["checking", "scanning"].includes(s.remote?.state);
          if (done) await P.refresh();
          else if (P.panel && !P.panel.hidden) P.renderStatus();
        } catch (_) { /* transient */ }
      }, 1500);
    },
    scanText() {
      const info = asObject(P.info) || {};
      const s = asObject(info.scan) || {};
      const parts = [];
      if (s.state === "running") parts.push("Scanning this PC… " + (finiteNumber(s.dirs) ?? 0).toLocaleString() + " folders, " + (finiteNumber(s.found) ?? 0) + " models found · " + (finiteNumber(s.seconds) ?? 0) + "s · " + asString(s.current));
      else if (s.finished) parts.push("PC scan: " + (finiteNumber(s.found) ?? 0) + " models" + (s.truncated ? " (time cap reached; rescan to continue)" : "") + " · " + (finiteNumber(s.finished) === null ? "unknown time" : new Date(s.finished * 1000).toLocaleString()));
      else parts.push("PC not scanned yet.");
      if (s.error) parts.push("Scan error: " + asString(s.error));
      return parts.join(" ");
    },
    remoteText() {
      const info = asObject(P.info) || {};
      const r = asObject(info.remote) || {};
      if (!r.host) return ["No ssh machine set. Enter a host from your ssh config (for example gpu-host).", ""];
      if (r.state === "checking") return ["Checking ssh to " + r.host + "…", ""];
      if (r.state === "scanning") return ["Scanning " + r.host + " over ssh…", ""];
      if (r.state === "error") return [r.host + ": " + (asString(r.reason) || "unknown error"), "err"];
      if (r.state === "ok") return [r.host + ": connected over ssh (keys only) · " + (finiteNumber(r.found) ?? 0) + " models", ""];
      return [r.host + ": not checked yet. Press Rescan.", "warn"];
    },
    renderStatus() {
      if (!P.statusNode || !P.remoteNode || !P.barNode) return;
      const info = asObject(P.info) || {};
      P.statusNode.textContent = P.scanText();
      const [text, cls] = P.remoteText();
      P.remoteNode.textContent = text;
      P.remoteNode.className = "mm-status " + cls;
      P.barNode.hidden = !(info.scan && info.scan.state === "running" || info.remote && ["checking", "scanning"].includes(info.remote.state));
    },
    render() {
      const panel = P.panel;
      if (!panel) return;
      const info = asObject(P.info) || {};
      const remoteHost = asString(asObject(info.remote)?.host);
      const scrollTop = panel.scrollTop;
      const keep = document.activeElement && panel.contains(document.activeElement) ? document.activeElement.id : null;
      const filter = el("input");
      filter.type = "text"; filter.id = "mm-filter"; filter.placeholder = "Filter models"; filter.value = P.filter;
      filter.setAttribute("aria-label", "Filter models");
      filter.oninput = () => { P.filter = filter.value; P.render(); };
      const rescan = el("button", "", "Rescan");
      rescan.id = "mm-rescan"; rescan.type = "button";
      rescan.title = "Search every fixed drive and the known model folders again, and the ssh machine";
      rescan.onclick = () => P.refresh("models/rescan").catch(e => P.say((e && e.message) || "Request failed", "err"));
      const top = el("div", "mm-row"); top.append(filter, rescan);

      P.statusNode = el("p", "mm-status"); P.remoteNode = el("p", "mm-status");
      P.barNode = el("div", "mm-bar"); P.barNode.append(el("i"));

      const add = el("input");
      add.type = "text"; add.id = "mm-add"; add.placeholder = "Add model path: C:\\models\\x.gguf, a folder, or gpu-host:/srv/x.gguf";
      add.setAttribute("aria-label", "Add model path");
      add.value = P.addText || "";
      add.oninput = () => { P.addText = add.value; };
      const addBtn = el("button", "", "Add model path");
      addBtn.id = "mm-add-button"; addBtn.type = "button";
      const browse = el("button", "", "Browse…");
      browse.id = "mm-browse"; browse.type = "button";
      const doAdd = async () => {
        const text = add.value.trim();
        if (!text) return;
        try {
          await P.refresh("models", {add: text});
          P.say("Added " + text + ". It is remembered in " + (asString(asObject(P.info)?.config) || "your config folder") + ".");
          add.value = P.addText = "";
        } catch (e) { P.say((e && e.message) || "Request failed", "err"); }
      };
      addBtn.onclick = doAdd;
      add.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); doAdd(); } };
      browse.onclick = () => P.browse(null, null, add);
      const addRow = el("div", "mm-row"); addRow.append(add, addBtn, browse);

      const host = el("input");
      host.type = "text"; host.id = "mm-host"; host.value = remoteHost;
      host.placeholder = "ssh host (gpu-host), or none"; host.setAttribute("aria-label", "ssh host");
      if (P.hostText !== undefined) host.value = P.hostText;
      host.oninput = () => { P.hostText = host.value; };
      const hostBtn = el("button", "", "Use host");
      hostBtn.id = "mm-host-button"; hostBtn.type = "button";
      hostBtn.onclick = () => { P.hostText = undefined; P.refresh("models/remote", {host: host.value}).catch(e => P.say((e && e.message) || "Request failed", "err")); };
      const hostRow = el("div", "mm-row"); hostRow.append(el("span", "", "ssh machine"), host, hostBtn);

      P.messageNode = el("p", "mm-status");
      P.messageNode.id = "mm-message";
      if (P.message) { P.messageNode.textContent = P.message.text; P.messageNode.className = "mm-status " + P.message.cls; }

      const parts = [top, P.barNode, P.statusNode, hostRow, P.remoteNode, addRow, P.messageNode];
      if (P.browsing) parts.push(P.browsing);
      if (P.mode === "run") parts.push(...P.runControls());
      const needle = asString(P.filter).trim().toLowerCase();
      const entries = Array.isArray(P.entries)
        ? P.entries.filter(m => m && typeof m === "object") : [];
      const matched = entries.filter(m => !needle
        || [m.label, m.path, m.detail].map(asString).join(" ").toLowerCase().includes(needle));
      const hideUnrunnable = P.mode === "run" && !P.showUnavailable;
      const shown = hideUnrunnable ? matched.filter(m => !m.run || m.run.ok) : matched;
      const hiddenCount = matched.length - shown.length;
      const groups = [["PC", "This PC"], [remoteHost || "remote", "On " + (remoteHost || "the ssh machine")]];
      for (const [source, title] of groups) {
        const list = shown.filter(m => (asString(m.source) || "PC") === source);
        if (!list.length) continue;
        parts.push(el("div", "mm-group", title + " (" + list.length + ")"));
        for (const m of list) parts.push(P.item(m));
      }
      if (!shown.length) parts.push(el("p", "mm-status", entries.length ? "No model matches the filter." : "No models found yet. The scan is running, or add a path above."));
      if (P.mode === "run" && (hiddenCount > 0 || P.showUnavailable)) {
        const toggleRow = el("div", "mm-row");
        const toggleBtn = el("button", "", P.showUnavailable ? "Hide unavailable models" : "Show " + hiddenCount + " unavailable model" + (hiddenCount === 1 ? "" : "s"));
        toggleBtn.type = "button";
        toggleBtn.onclick = () => { P.showUnavailable = !P.showUnavailable; P.render(); };
        toggleRow.append(toggleBtn);
        parts.push(toggleRow);
      }
      panel.replaceChildren(...parts);
      P.renderStatus();
      panel.scrollTop = scrollTop;
      if (keep) { const node = document.getElementById(keep); if (node) node.focus(); }
    },
    say(text, cls = "") {
      const safeText = text == null ? "" : String(text);
      P.message = {text: safeText, cls};
      if (P.messageNode) { P.messageNode.textContent = safeText; P.messageNode.className = "mm-status " + cls; }
    },
    item(raw) {
      const m = raw && typeof raw === "object" ? raw : {};
      const run = asObject(m.run);
      const mapMode = P.mode === "map";
      const usable = m.kind === "loaded" || m.kind === "llama-remote" ? (mapMode ? m.readable : (run ? run.ok : true))
        : mapMode ? m.readable : (run ? run.ok : true);
      const node = el("button", "mm-item");
      node.type = "button";
      node.setAttribute("aria-disabled", String(!usable));
      node.dataset.id = m.id == null ? "" : String(m.id);
      if (m.id != null && m.id === P.currentId) node.setAttribute("aria-current", "true");
      const label = asString(m.label) || asString(m.path) || asString(m.id) || "Unknown model";
      const name = el("b", "", label);
      const source = (asString(m.source) || "PC") === "PC" ? "PC" : asString(m.source);
      const kindLabel = m.kind === "hf" ? "HF" : m.kind === "gguf" ? "GGUF" : (asString(m.kind) || "model");
      name.append(el("span", "mm-tag " + (source === "PC" ? "" : "remote"), source),
                  el("span", "mm-tag", kindLabel));
      const meta = el("div", "mm-meta", [size(m.size), asString(m.detail), asString(m.path)].filter(Boolean).join(" · "));
      node.append(name, meta);
      if (mapMode && !m.readable) node.append(el("div", "mm-why", "Can't map: " + (asString(m.reason) || "its embedding matrix is not readable.")));
      if (!mapMode) {
        if (run && run.ok) node.append(el("div", "mm-how", asString(run.how)));
        else if (run) node.append(el("div", "mm-why", "Can't run here: " + (asString(run.reason) || "unknown reason")));
      }
      if (m.manual) {
        const forget = el("button", "mm-forget", "forget");
        forget.type = "button";
        forget.onclick = e => { e.stopPropagation(); P.refresh("models/forget", {path: asString(m.manual_text)}); };
        node.append(forget);
      }
      node.onclick = () => {
        if (!usable) {
          P.say((mapMode ? asString(m.reason) : (run ? asString(run.reason) : "")) || "This entry can't be used here.", "err");
          return;
        }
        P.choose(m);
      };
      return node;
    },
    async choose(m) {
      if (!m || typeof m !== "object") return;
      P.currentId = m.id;
      if (P.onPick) {
        try { await P.onPick(m); } catch (e) { P.say((e && e.message) || "Request failed", "err"); }
      }
      if (P.mode === "map") { P.label(m.label); P.close(); }
    },
    // --- run mode: start the model for stepping, show what the workspace is doing
    runControls() {
      const out = [];
      const info = asObject(P.info) || {};
      const deviceList = Array.isArray(info.devices)
        ? info.devices.filter(d => typeof d === "string" && d) : [];
      const devices = deviceList.length ? deviceList : ["cpu"];
      const row = el("div", "mm-row");
      const select = el("select");
      select.id = "mm-device"; select.setAttribute("aria-label", "Device for Hugging Face checkpoints");
      for (const d of devices) select.append(new Option(d === "cuda" ? "CUDA (GPU)" : "CPU", d));
      select.value = devices.includes(P.device) ? P.device : devices[0];
      select.onchange = () => { P.device = select.value; };
      row.append(el("span", "", "Hugging Face checkpoints run on"), select);
      out.push(row);
      const llamaServer = asString(info.llamaServer);
      out.push(el("p", "mm-status", llamaServer ? "llama-server for local GGUF files: " + llamaServer
        : "llama-server for local GGUF files: not found on this PC."));
      const job = asObject(P.job);
      if (job) {
        const box = el("div", "mm-steps", stepsText(job) + (job.error ? "\nERROR: " + asString(job.error) : ""));
        box.id = "mm-steps";
        out.push(box);
      }
      return out;
    },
    watchJob(jobId) {
      if (!jobId || P._watching === jobId) return;
      P._watching = jobId;
      (async () => {
        try {
          let job = asObject((P.job && P.job.job === jobId) ? P.job : await post("runtime/status", {job: jobId}));
          while (job && job.state === "running") {
            P.job = job;
            if (P.onJobUpdate) P.onJobUpdate(job);
            if (P.panel && !P.panel.hidden) {
              const box = document.getElementById("mm-steps");
              if (box) box.textContent = stepsText(job);
            }
            await new Promise(r => setTimeout(r, 1000));
            job = asObject(await post("runtime/status", {job: jobId}));
          }
          if (job) {
            P.job = job;
            if (P.onJobUpdate) P.onJobUpdate(job);
          }
          if (P.panel && !P.panel.hidden) P.render();
          if (job && P.onJobDone) P.onJobDone(job);
        } catch (_) {
          /* transient */
        } finally {
          if (P._watching === jobId) P._watching = null;
        }
      })();
    },
    async runModel(m) {
      if (!m || typeof m !== "object") throw new Error("No model was selected.");
      let job = asObject(await post("runtime/use", {model: m.id, device: P.device}));
      if (!job) throw new Error("The workspace did not return a model job.");
      const jobId = job.job;
      P.job = job;
      P._watching = jobId;
      P.render();
      if (P.onJobUpdate) P.onJobUpdate(job);
      try {
        while (job && job.state === "running") {
          await new Promise(r => setTimeout(r, 1000));
          job = asObject(await post("runtime/status", {job: job.job}));
          if (!job) break;
          P.job = job;
          if (P.onJobUpdate) P.onJobUpdate(job);
          if (P.panel && !P.panel.hidden) {
            const box = document.getElementById("mm-steps");
            if (box) box.textContent = stepsText(job);
          }
        }
      } finally {
        if (P._watching === jobId) P._watching = null;
      }
      P.render();
      if (!job) throw new Error("The workspace did not return a model job status.");
      if (job.state === "error") throw new Error(asString(job.error) || "Could not start model.");
      return job;
    },
    // --- Browse
    async browse(host, path, input) {
      try {
        const listing = asObject(await post("fs/list", {host, path}));
        if (!listing) throw new Error("The workspace did not return a folder listing.");
        const listingHost = asString(listing.host);
        const listingPath = asString(listing.path);
        const listingParent = asString(listing.parent);
        const items = Array.isArray(listing.items)
          ? listing.items.filter(item => item && typeof item === "object") : [];
        const info = asObject(P.info) || {};
        const remoteHost = asString(asObject(info.remote)?.host);
        const box = el("div", "mm-browse");
        const head = el("div", "mm-row");
        const up = el("button", "", "↑ Up");
        up.type = "button";
        up.disabled = !listingParent && !listingPath;
        up.onclick = () => P.browse(host, listingParent || "", input);
        const where = el("span", "mm-meta", (listingHost ? listingHost + ":" : "") + (listingPath || "Drives"));
        const use = el("button", "", "Use this folder");
        use.type = "button";
        use.disabled = !listingPath;
        use.onclick = () => { if (!input) return; input.value = P.addText = (listingHost ? listingHost + ":" : "") + listingPath; P.browsing = null; P.render(); };
        head.append(up, where, use);
        const hostSwitch = el("button", "", host ? "Browse this PC" : (remoteHost ? "Browse " + remoteHost : ""));
        hostSwitch.type = "button";
        hostSwitch.hidden = !host && !remoteHost;
        hostSwitch.onclick = () => P.browse(host ? null : remoteHost, null, input);
        head.append(hostSwitch);
        const list = el("div", "mm-list");
        const join = name => {
          const safeName = asString(name);
          return listing.drives ? safeName : listingPath.replace(/[\\/]+$/, "") + (listingPath.includes("\\") ? "\\" : "/") + safeName;
        };
        for (const item of items) {
          const itemName = asString(item.name) || "?";
          const row = el("button", "mm-entry", (item.dir ? "📁 " : "🧊 ") + itemName + (item.dir ? "" : "  " + size(item.size)));
          row.type = "button";
          row.onclick = () => {
            if (item.dir) P.browse(host, join(itemName), input);
            else { if (!input) return; input.value = P.addText = (listingHost ? listingHost + ":" : "") + join(itemName); P.browsing = null; P.render(); }
          };
          list.append(row);
        }
        if (!items.length) list.append(el("p", "mm-status", "No sub-folders or .gguf files here."));
        box.append(head, list);
        P.browsing = box;
        P.render();
      } catch (e) { P.say((e && e.message) || "Request failed", "err"); }
    }
  };
  window.ModelPicker = P;
})();
