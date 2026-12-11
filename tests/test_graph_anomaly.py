"""Graph-page (embedding workspace) anomaly-stop parity: factor only, no pause.

String-assertion style like tests/test_ui_surfaces.py and
tests/test_anomaly_pause_ui.py: DOM execution is not available here, so these
pin the #anomaly-factor input in index.html, anomalySettings() in
graph_trace.js, its spread into the /api/stream payload, the error/status
path, and the 'anomaly' record handling / token marking.

Note on "both payloads": the graph page has exactly one fetch("/api/stream")
-- inside runFork(), which backs both the "Re-run from step" and "From
prompt" buttons -- so the single spread covers every stream that page
starts. These tests assert that fact explicitly rather than assuming two
fetch sites.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).parent.parent / "src/model_clinic/_tools/graph_ui"
INDEX_HTML = (UI / "index.html").read_text(encoding="utf-8")
GRAPH_TRACE_JS = (UI / "graph_trace.js").read_text(encoding="utf-8")
COMMON_CSS = (UI / "common.css").read_text(encoding="utf-8")


def segment(source, start, end):
    begin = source.index(start)
    finish = source.index(end, begin)
    return source[begin:finish]


# ------------------------------------------------------------------ index.html
def test_index_html_has_anomaly_factor_input_matching_trace_copy():
    match = re.search(r'<input[^>]*id="anomaly-factor"[^>]*>', INDEX_HTML)
    assert match, "anomaly-factor input missing from index.html"
    tag = match.group(0)
    assert 'type="number"' in tag
    assert 'min="1"' in tag
    assert 'step="0.1"' in tag
    assert 'placeholder="off"' in tag
    assert "median entropy of the previous 16 tokens" in tag
    assert "transformers only" in tag
    assert "Anomaly stop factor" in INDEX_HTML
    # Sits in the thought-steering panel with the other fork controls.
    assert INDEX_HTML.index('id="te-suffix"') < INDEX_HTML.index('id="anomaly-factor"')
    assert INDEX_HTML.index('id="anomaly-factor"') < INDEX_HTML.index('id="te-fork-step"')


def test_index_html_has_no_pause_control():
    assert 'id="anomaly-pause"' not in INDEX_HTML
    assert 'id="anomaly-resume"' not in INDEX_HTML
    assert "Pause on anomaly" not in INDEX_HTML


# ------------------------------------------------------------------ settings
def test_anomaly_settings_mirrors_trace_validation():
    seg = segment(GRAPH_TRACE_JS, "function anomalySettings(runtime)", "function handleForkAnomaly")
    assert '$("anomaly-factor")' in seg
    assert "if (!raw) return {};" in seg
    assert 'runtime === "llama"' in seg
    assert 'throw Error("Anomaly stop needs exact entropy; use the transformers backend.");' in seg
    assert "factor < 1 || factor > 1000" in seg
    assert 'throw Error("Anomaly stop factor must be a number between 1 and 1000.");' in seg
    assert "return {anomaly_factor: factor};" in seg
    # Factor only: no pause/stream_id machinery on this page.
    assert "anomaly_pause" not in seg
    assert "stream_id" not in seg


def test_both_fork_entry_points_share_the_single_stream_payload():
    # Both re-run buttons route through runFork({fromCurrentStep: ...}).
    assert '$("te-fork-step").onclick = () => runFork({fromCurrentStep: true});' in GRAPH_TRACE_JS
    assert '$("te-fork-prompt").onclick = () => runFork({fromCurrentStep: false});' in GRAPH_TRACE_JS
    # The graph page starts streams from exactly one fetch site: runFork's.
    assert GRAPH_TRACE_JS.count('fetch("/api/stream"') == 1
    run_fork = segment(GRAPH_TRACE_JS, "async function runFork(", "function promoteFork()")
    assert "...anomaly," in run_fork
    # The spread sits inside the fetch body (after the fetch call opens).
    assert run_fork.index('fetch("/api/stream"') < run_fork.index("...anomaly,") < run_fork.index("ephemeral: true,")


def test_anomaly_validation_aborts_before_fetch_via_status_path():
    run_fork = segment(GRAPH_TRACE_JS, "async function runFork(", "function promoteFork()")
    call = run_fork.index("anomaly = anomalySettings(runtime);")
    fetch_at = run_fork.index('fetch("/api/stream"')
    assert call < fetch_at
    guard = run_fork[call:fetch_at]
    assert "catch (error)" in guard
    assert "setForkStatus(error.message, true);" in guard
    assert "return;" in guard


# ------------------------------------------------------------------ display
def test_anomaly_record_sets_status_with_entropy_and_baseline():
    seg = segment(GRAPH_TRACE_JS, "function handleForkAnomaly(ev)", "// ---------------------------------------------------------------- streaming fork")
    assert '"Anomaly stop at token #" + ev.i' in seg
    assert "Number(ev.entropy).toFixed(2)" in seg
    assert "Number(ev.baseline).toFixed(2)" in seg
    assert '" (x" + ev.factor + ")"' in seg
    assert "setForkStatus(" in seg
    # The flagged fork token is recorded so the overlay ring can mark it.
    assert "T.fork.anomaly = ev;" in seg
    assert "tok.anomaly = true;" in seg


def test_stream_loop_dispatches_anomaly_records():
    # Both the per-line dispatch and the trailing-buffer flush handle it.
    assert GRAPH_TRACE_JS.count('ev.type === "anomaly"') == 2
    loop = segment(GRAPH_TRACE_JS, 'if (ev.type === "token") {', '} else if (ev.type === "done") {')
    assert 'else if (ev.type === "anomaly")' in loop
    assert "handleForkAnomaly(ev);" in loop


def test_marked_token_is_classed_and_ringed_on_both_render_paths():
    # Re-render path: strip buttons for a loaded trace with anomaly:true.
    strip = segment(GRAPH_TRACE_JS, "function renderStrip()", "function renderStepInfo()")
    assert 'if (t.anomaly) b.classList.add("anomaly");' in strip
    assert ".tr-tok.anomaly" in COMMON_CSS
    # Live-append / overlay path: canvas rings for original + fork tokens.
    overlay = segment(GRAPH_TRACE_JS, "window.drawTraceOverlay = function ()", "// ---------------------------------------------------------------- event wiring")
    assert "t.anomaly && t.pt" in overlay
    assert "T.fork.tokens.filter(t => t.anomaly)" in overlay
    assert '"#ff5252"' in overlay


def test_unknown_record_types_are_ignored_not_fatal():
    # The dispatch is an if/else-if chain with no throw on unknown types:
    # an unrecognised record falls through and the stream continues.
    loop = segment(GRAPH_TRACE_JS, 'if (ev.type === "error") throw new Error(ev.message);',
                   "function promoteFork()")
    assert 'ev.type === "anomaly"' in loop
    assert 'ev.type === "done"' in loop
    # Only "error" records throw (once per dispatch site: the line loop and
    # the trailing-buffer flush); unknown types fall through both.
    assert loop.count("throw new Error(ev.message)") == 2


# ------------------------------------------------------------------ syntax
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not available")
def test_graph_trace_js_passes_node_check():
    result = subprocess.run(
        ["node", "--check", str(UI / "graph_trace.js")],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
