"""Trace-page pause-on-anomaly controls.

String-assertion style like tests/test_ui_surfaces.py: DOM execution is not
available here, so these pin the checkbox/button ids, the anomalySettings()
payload (anomaly_pause + per-run stream_id), the Resume wiring to
POST /api/stream/resume via the api() helper, the show/hide logic around
S.pausedAnomaly, and the stop-releases-pause handling.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).parent.parent / "src/model_clinic/_tools/graph_ui"
TRACE_HTML = (UI / "trace.html").read_text(encoding="utf-8")
TRACE_JS = (UI / "trace.js").read_text(encoding="utf-8")
TRACE_CSS = (UI / "trace.css").read_text(encoding="utf-8")


def segment(source, start, end):
    begin = source.index(start)
    finish = source.index(end, begin)
    return source[begin:finish]


# ------------------------------------------------------------------ trace.html
def test_trace_html_has_pause_checkbox_next_to_anomaly_factor():
    assert 'id="anomaly-pause"' in TRACE_HTML
    assert 'id="anomaly-factor"' in TRACE_HTML
    assert "Pause on anomaly" in TRACE_HTML
    checkbox = re.search(r'id="anomaly-pause"[^>]*type="checkbox"|type="checkbox"[^>]*id="anomaly-pause"', TRACE_HTML)
    assert checkbox, "anomaly-pause must be a checkbox"
    # Inside #steer-controls, next to the anomaly-factor input.
    assert TRACE_HTML.index('id="steer-controls"') < TRACE_HTML.index('id="anomaly-pause"')
    assert TRACE_HTML.index('id="anomaly-factor"') < TRACE_HTML.index('id="anomaly-pause"')
    assert TRACE_HTML.index('id="anomaly-pause"') < TRACE_HTML.index('id="start"')


def test_trace_html_has_hidden_resume_button_in_toolbar():
    match = re.search(r'<button[^>]*id="anomaly-resume"[^>]*>', TRACE_HTML)
    assert match, "anomaly-resume button missing"
    assert "hidden" in match.group(0)
    # In the stream toolbar, not buried in the run-settings form.
    assert TRACE_HTML.index('class="toolbar"') < TRACE_HTML.index('id="anomaly-resume"')
    assert TRACE_HTML.index('id="anomaly-resume"') < TRACE_HTML.index('id="stats"')


def test_resume_button_has_warning_style():
    assert "#anomaly-resume" in TRACE_CSS
    assert "#anomaly-resume[hidden]" in TRACE_CSS


# ------------------------------------------------------------------ settings payload
def test_anomaly_settings_send_pause_and_stream_id_when_checked():
    seg = segment(TRACE_JS, "function anomalySettings()", "function settings()")
    assert '$("anomaly-pause").checked' in seg
    assert "anomaly_factor: factor" in seg
    assert "anomaly_pause: true" in seg
    assert "stream_id: S.streamId" in seg
    # settings() still spreads anomalySettings() into every request.
    settings = segment(TRACE_JS, "function settings()", "async function start(event)")
    assert "...anomalySettings()," in settings


def test_stream_id_is_per_run_without_math_random():
    assert "Math.random" not in TRACE_JS
    assert "streamCounter" in TRACE_JS
    gen = segment(TRACE_JS, "function newStreamId()", "const NA =")
    assert '"stream-" + Date.now()' in gen
    assert "streamCounter" in gen
    # start() regenerates before streaming, so settings() picks the fresh id up.
    start = segment(TRACE_JS, "async function start(event)", '$("run-form").onsubmit = start;')
    assert "S.streamId = newStreamId();" in start
    assert start.index("S.streamId = newStreamId();") < start.index("MC.streamNdjson(")
    # A fork is a new stream: fresh id there too, before its settings() spread.
    fork = segment(TRACE_JS, "async function forkFromToken(", "// ---------------------------------------------------------------- export / import")
    assert "S.streamId = newStreamId();" in fork
    assert fork.index("S.streamId = newStreamId();") < fork.index("MC.streamNdjson(")


# ------------------------------------------------------------------ resume wiring
def test_resume_button_posts_stream_id_and_keeps_visible_on_error():
    assert '$("anomaly-resume").onclick' in TRACE_JS
    # MC.api convention: api(action, data) posts to /api/<action>.
    assert 'api("stream/resume", {stream_id: S.streamId})' in TRACE_JS
    handler = segment(TRACE_JS, '$("anomaly-resume").onclick', "// ---------------------------------------------------------------- fork")
    assert 'await api("stream/resume", {stream_id: S.streamId});' in handler
    assert 'setStatus("Resumed…", "live")' in handler
    assert "S.pausedAnomaly = false;" in handler
    assert "btn.hidden = true;" in handler
    # On error the button stays visible so the user can retry the resume.
    catch = handler.split("catch (error) {", 1)[1]
    assert 'setStatus(error.message, "error")' in catch
    assert "hidden = true" not in catch
    assert "hidden = false" not in catch


def test_anomaly_record_shows_resume_only_in_pause_mode():
    seg = segment(TRACE_JS, 'event.type === "anomaly"', 'event.type === "done"')
    assert '$("anomaly-pause").checked' in seg
    assert "S.pausedAnomaly = true;" in seg
    assert '$("anomaly-resume").hidden = false;' in seg


def test_paused_anomaly_cleared_on_done_and_error():
    done = segment(TRACE_JS, 'event.type === "done"', 'event.type === "error"')
    assert "S.pausedAnomaly = false;" in done
    assert '$("anomaly-resume").hidden = true;' in done
    error = segment(TRACE_JS, 'event.type === "error"', "function thinkingPayload()")
    assert "S.pausedAnomaly = false;" in error
    assert '$("anomaly-resume").hidden = true;' in error


def test_paused_anomaly_is_distinct_from_view_pause():
    # S.paused (freeze the view) is a different existing flag; do not conflate.
    assert "pausedAnomaly: false" in TRACE_JS
    assert "function togglePause()" in TRACE_JS
    assert "S.paused = !S.paused;" in TRACE_JS
    assert "S.pausedAnomaly = true;" in TRACE_JS


def test_stop_releases_pause_before_aborting():
    seg = segment(TRACE_JS, '$("stop").onclick', '$("anomaly-resume").onclick')
    assert "S.pausedAnomaly" in seg
    assert 'api("stream/resume", {stream_id: S.streamId})' in seg
    assert ".catch(() => {})" in seg
    assert seg.index('api("stream/resume"') < seg.index("S.controller.abort()")


# ------------------------------------------------------------------ persistence
def test_pause_checkbox_persists_like_lens():
    save = segment(TRACE_JS, "function saveTraceForm()", "function restoreTraceForm()")
    assert 'lens: $("lens").checked' in save
    assert 'anomalyPause: $("anomaly-pause").checked' in save
    restore = segment(TRACE_JS, "function restoreTraceForm()", "function saveTraceView()")
    assert 'typeof data.anomalyPause === "boolean"' in restore
    assert '$("anomaly-pause").checked = data.anomalyPause;' in restore


# ------------------------------------------------------------------ syntax
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not available")
def test_trace_js_passes_node_check():
    result = subprocess.run(
        ["node", "--check", str(UI / "trace.js")],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
