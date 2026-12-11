"""Hardening checks for the Layer stepper and shared model picker.

DOM execution is not available in this test environment, so these follow the
string-assertion style used for the other UI surfaces: they pin the guards that
keep missing/null API fields and non-finite numbers out of the DOM.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).parent.parent / "src/model_clinic/_tools/graph_ui"
STEP = (UI / "step.js").read_text(encoding="utf-8")
MODELS = (UI / "models.js").read_text(encoding="utf-8")


def segment(source, start, end):
    begin = source.index(start)
    finish = source.index(end, begin)
    return source[begin:finish]


# ------------------------------------------------------------------ step.js helpers
def test_step_token_display_tolerates_missing_text_and_token():
    display = segment(STEP, "function displayToken", "function span")
    assert 'if (!token || typeof token !== "object") return "#?";' in display
    assert 'const text = typeof token.text === "string" ? token.text : "";' in display
    assert "(token.id ?? \"?\")" in display
    assert "token.text.includes" not in display


def test_step_numeric_rendering_never_shows_nan_or_infinity():
    numeric = segment(STEP, "function numeric", "function percent")
    percent = segment(STEP, "function percent", "function meter")
    meter = segment(STEP, "function meter", "function renderBranches")
    assert "finiteNumber(value)" in numeric
    assert 'return number === null ? "—"' in numeric
    assert "finiteNumber(fraction)" in percent
    assert 'return number === null ? "—"' in percent
    assert "fraction * 100" not in percent
    assert "Math.min(1, Math.max(0, finiteNumber(value) ?? 0))" in meter


def test_step_source_names_tolerate_non_string_api_fields():
    assert 'if (typeof source !== "string" || !source) return "";' in STEP
    assert 'state.source = typeof source === "string" ? source : "";' in STEP


# ------------------------------------------------------------------ step.js frames
def test_step_frame_data_is_normalized_before_use():
    normalize = segment(STEP, "function normalizeFrameData", "async function trace")
    assert 'if (!data || typeof data !== "object" || Array.isArray(data)) return null;' in normalize
    assert "tokens: Array.isArray(data.tokens) ? data.tokens : []" in normalize
    assert "layers: Array.isArray(data.layers)" in normalize
    assert "choices: Array.isArray(data.choices)" in normalize

    show = segment(STEP, "function showFrame", '$("head").onchange')
    assert show.index("normalizeFrameData(frame.data)") < show.index("state.current = frame")
    assert "if (!normalized) return false;" in show


def test_step_empty_choices_cannot_advance_or_be_clicked_through():
    controls = segment(STEP, "function controls", "async function activity")
    assert "!!frame?.data?.choices?.[0]" in controls

    advance = segment(STEP, "async function advance", '$("step").onclick')
    assert "if (!token || typeof token !== \"object\"" in advance
    assert "token.id === undefined || token.id === null" in advance
    assert "frame && frame.chosen && frame.chosen.id === token.id" in advance
    assert "if (!Array.isArray(parent.children)) parent.children = [];" in advance

    assert "advance(state.current?.data?.choices?.[0])" in STEP
    assert "const next = state.current?.data?.choices?.[0];" in STEP
    assert "Number.isFinite(parsedCount)" in STEP


def test_step_stream_records_tolerate_null_and_missing_counts():
    trace = segment(STEP, "async function trace", "function setStatus")
    assert 'if (!event || typeof event !== "object") return;' in trace
    assert "finiteNumber(event.index)" in trace
    assert "finiteNumber(event.count)" in trace
    assert "normalizeFrameData(result)" in trace
    assert '(index === null ? "?" : index + 1)' in trace


def test_step_renderers_tolerate_missing_arrays_and_non_finite_values():
    context = segment(STEP, "function renderContext", "function renderLayers")
    assert "Array.isArray(data?.tokens)" in context
    assert "finiteNumber(data?.contextLimit)" in context
    assert "finiteNumber(data?.promptLength) ?? tokens.length" in context

    layers = segment(STEP, "function renderLayers", "function renderAttention")
    assert "Array.isArray(data?.layers)" in layers
    assert "finiteNumber(layer.delta) ?? 0" in layers
    assert "const ratio = Math.min(1, Math.max(0, delta / maximum));" in layers
    assert "...data.layers.map" not in layers

    attention = segment(STEP, "function renderAttention", "function renderCandidates")
    assert "layers.find(entry => entry && entry.index === state.layer)" in attention
    assert "if (!layer || typeof layer !== \"object\")" in attention
    assert "Array.isArray(layer.heads) ? layer.heads : []" in attention
    assert "Array.isArray(routesRaw) ? routesRaw : []" in attention
    assert "if (context) {" in attention

    candidates = segment(STEP, "function renderCandidates", "function showFrame")
    assert "Array.isArray(data?.choices)" in candidates
    assert "finiteNumber(token.probability) ?? 0" in candidates
    assert "data.choices.reduce" not in candidates


def test_step_info_and_saved_state_shapes_are_validated():
    boot = segment(STEP, 'api("trace/info")', "ModelPicker.init")
    assert 'rawInfo && typeof rawInfo === "object" && !Array.isArray(rawInfo)' in boot
    assert 'info.llama && typeof info.llama === "object"' in boot
    assert '["transformers", "llama"].includes(info.runtime)' in boot
    assert 'typeof saved.run === "string"' in boot
    assert 'typeof saved.model === "string"' in boot

    form = segment(STEP, "function readStepperForm", "function frameCursor")
    assert 'parsed && typeof parsed === "object" && !Array.isArray(parsed)' in form

    restore = segment(STEP, "function restoreStepperView", '$("trace-form").addEventListener')
    assert "normalizeFrameData(data.root.data)" in restore
    assert "Array.isArray(data.cursor) ? data.cursor : []" in restore
    assert "finiteNumber(data.layer) ?? 0" in restore

    flatten = segment(STEP, "function flattenFrames", "function restoreStepperView")
    assert 'if (!frame || typeof frame !== "object") return;' in flatten


# ------------------------------------------------------------------ models.js
def test_models_size_never_formats_non_finite_bytes():
    size = segment(MODELS, "const size", "const P = {")
    assert "finiteNumber(bytes)" in size
    assert 'if (value === null || value < 0) return "";' in size
    assert "Infinity GB" not in MODELS


def test_models_refresh_tolerates_null_and_non_array_models_payloads():
    refresh = segment(MODELS, "async refresh", "// keep scan/ssh")
    assert "const safe = asObject(result) || {};" in refresh
    assert "Array.isArray(safe.models)" in refresh
    assert 'P.entries = safe.models.filter(entry => entry && typeof entry === "object");' in refresh
    assert 'else if ("models" in safe)' in refresh
    assert "const activeJob = asObject(safe.activeJob);" in refresh
    assert "result.models || P.entries" not in refresh


def test_models_scan_status_never_renders_nan_or_invalid_date():
    scan = segment(MODELS, "scanText()", "remoteText()")
    assert "finiteNumber(s.dirs) ?? 0" in scan
    assert "finiteNumber(s.found) ?? 0" in scan
    assert "finiteNumber(s.seconds) ?? 0" in scan
    assert '"unknown time"' in scan
    assert "s.dirs.toLocaleString" not in scan

    remote = segment(MODELS, "remoteText()", "renderStatus()")
    assert "finiteNumber(r.found) ?? 0" in remote
    assert 'asString(r.reason) || "unknown error"' in remote

    status = segment(MODELS, "renderStatus()", "render()")
    assert "if (!P.statusNode || !P.remoteNode || !P.barNode) return;" in status


def test_models_render_and_items_tolerate_missing_entry_fields():
    render = segment(MODELS, "render() {", "say(text, cls")
    assert "Array.isArray(P.entries)" in render
    assert "[m.label, m.path, m.detail].map(asString)" in render
    assert 'remoteHost || "the ssh machine"' in render

    item = segment(MODELS, "item(raw)", "async choose(m)")
    assert 'const m = raw && typeof raw === "object" ? raw : {};' in item
    assert "const run = asObject(m.run);" in item
    assert '"Unknown model"' in item
    assert 'asString(m.kind) || "model"' in item
    assert 'asString(run.reason) || "unknown reason"' in item


def test_models_run_controls_and_jobs_tolerate_bad_shapes():
    controls = segment(MODELS, "runControls()", "watchJob(jobId)")
    assert "Array.isArray(info.devices)" in controls
    assert 'const devices = deviceList.length ? deviceList : ["cpu"];' in controls
    assert "devices.includes(P.device) ? P.device : devices[0]" in controls
    assert "stepsText(job)" in controls

    helper = segment(MODELS, "const stepsText", "const size")
    assert "Array.isArray(job.steps)" in helper
    assert 'typeof step === "string"' in helper

    watch = segment(MODELS, "watchJob(jobId)", "async runModel(m)")
    assert "job = asObject(await post(\"runtime/status\"" in watch
    assert "stepsText(job)" in watch

    run = segment(MODELS, "async runModel(m)", "// --- Browse")
    assert 'if (!m || typeof m !== "object") throw new Error("No model was selected.");' in run
    assert 'if (!job) throw new Error("The workspace did not return a model job.");' in run
    assert "while (job && job.state === \"running\")" in run
    assert 'asString(job.error) || "Could not start model."' in run
    assert "(job.steps || []).join" not in MODELS


def test_models_browse_tolerates_missing_listing_fields():
    browse = segment(MODELS, "async browse(host, path, input)", "window.ModelPicker")
    assert "const listing = asObject(await post(\"fs/list\"" in browse
    assert 'if (!listing) throw new Error("The workspace did not return a folder listing.");' in browse
    assert "Array.isArray(listing.items)" in browse
    assert "listingPath.replace" in browse
    assert "for (const item of listing.items)" not in browse
    assert "listing.items.length" not in browse


# ------------------------------------------------------------------ syntax
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not available")
def test_step_and_models_pass_node_check():
    for name in ("step.js", "models.js"):
        result = subprocess.run(
            ["node", "--check", str(UI / name)],
            capture_output=True, text=True, timeout=60,
        )
        assert result.returncode == 0, result.stderr
