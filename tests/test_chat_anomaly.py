"""Chat-page anomaly-stop controls, mirroring the Live Trace page (stop only).

String-assertion style like tests/test_chat_steering.py: DOM execution is not
available here, so these pin the input, anomalySettings() validation, its
spread into samplingPayload(), the persistence wiring, and the anomaly
record display / final-status handling.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).parent.parent / "src/model_clinic/_tools/graph_ui"
CHAT_HTML = (UI / "chat.html").read_text(encoding="utf-8")
CHAT_JS = (UI / "chat.js").read_text(encoding="utf-8")
CHAT_CSS = (UI / "chat.css").read_text(encoding="utf-8")
TRACE_HTML = (UI / "trace.html").read_text(encoding="utf-8")
TRACE_JS = (UI / "trace.js").read_text(encoding="utf-8")
TRACE_CSS = (UI / "trace.css").read_text(encoding="utf-8")


def segment(source, start, end):
    begin = source.index(start)
    finish = source.index(end, begin)
    return source[begin:finish]


def title_for(page, element_id):
    match = re.search(r'id="' + re.escape(element_id) + r'"[^>]*\btitle="([^"]*)"', page)
    assert match, element_id
    return match.group(1)


# ------------------------------------------------------------------ chat.html
def test_chat_html_has_anomaly_factor_input_with_trace_copy():
    assert 'id="anomaly-factor"' in CHAT_HTML
    tag = re.search(r'<input id="anomaly-factor"[^>]*>', CHAT_HTML).group(0)
    assert 'type="number"' in tag
    assert 'min="1"' in tag
    assert 'step="0.1"' in tag
    assert 'placeholder="off"' in tag
    assert "Anomaly stop factor" in CHAT_HTML
    assert "Anomaly stop factor" in TRACE_HTML
    assert title_for(CHAT_HTML, "anomaly-factor") == title_for(TRACE_HTML, "anomaly-factor")


def test_anomaly_input_sits_inside_the_backend_gated_steer_controls():
    # showRuntime() hides #steer-controls unless transformers, so placing the
    # input inside it hides it on llama exactly like the steering controls.
    assert CHAT_HTML.index('id="steer-controls"') < CHAT_HTML.index('id="anomaly-factor"')
    gated = segment(CHAT_HTML, 'id="steer-controls"', 'id="export-chat"')
    assert 'id="anomaly-factor"' in gated
    assert CHAT_HTML.index('id="topk"') < CHAT_HTML.index('id="anomaly-factor"') < CHAT_HTML.index('id="export-chat"')
    show = segment(CHAT_JS, "function showRuntime()", "function serializeMessage")
    assert '$("steer-controls").style.visibility = which === "transformers" ? "visible" : "hidden"' in show


def test_chat_has_no_anomaly_pause_control():
    assert 'id="anomaly-pause"' not in CHAT_HTML
    assert "anomaly-pause" not in CHAT_JS
    assert "anomaly_pause" not in CHAT_JS


# ------------------------------------------------------------------ chat.js validation
def test_chat_anomaly_settings_mirrors_trace_validation():
    anomaly = segment(CHAT_JS, "function anomalySettings()", "function samplingPayload()")
    trace = segment(TRACE_JS, "function anomalySettings()", "function settings()")
    assert 'const raw = $("anomaly-factor").value.trim();' in anomaly
    assert "if (!raw) return {};" in anomaly
    assert 'backend() === "llama"' in anomaly  # chat has no runtime <select>
    assert '$("runtime").value === "llama"' not in anomaly
    assert 'throw Error("Anomaly stop needs exact entropy; use the transformers backend.");' in anomaly
    assert "Anomaly stop needs exact entropy" in trace
    assert "const factor = Number(raw);" in anomaly
    assert "if (!Number.isFinite(factor) || factor < 1 || factor > 1000) {" in anomaly
    assert 'throw Error("Anomaly stop factor must be a number between 1 and 1000.");' in anomaly
    assert "Anomaly stop factor must be a number between 1 and 1000." in trace
    assert "return {anomaly_factor: factor};" in anomaly
    assert "anomaly_factor: factor" in trace


def test_sampling_payload_spreads_anomaly_and_both_senders_use_it():
    payload = segment(CHAT_JS, "function samplingPayload()", "function isControl")
    assert "...steeringSettings()" in payload
    assert "...anomalySettings()" in payload
    assert "anomaly_factor" not in payload  # keys come from anomalySettings() itself
    send = segment(CHAT_JS, "async function send(event)", "function newChat()")
    fork = segment(CHAT_JS, "async function forkFromToken", "function overlayNote")
    assert "...samplingPayload()," in send
    assert "...samplingPayload()," in fork


def test_bad_anomaly_factor_is_rejected_before_any_request_is_sent():
    guard = 'try { anomalySettings(); } catch (error) { setStatus(error.message, "error"); return; }'
    # send() validates before pushing the user/assistant turns.
    send = segment(CHAT_JS, "async function send(event)", "function newChat()")
    assert guard in send
    assert send.index(guard) < send.index("const assistant = blankAssistant();")
    assert send.index(guard) < send.index("S.messages.push")
    # forkFromToken() validates before saveRun()/mutating the transcript.
    fork = segment(CHAT_JS, "async function forkFromToken", "function overlayNote")
    assert guard in fork
    assert fork.index(guard) < fork.index("saveRun();")


# ------------------------------------------------------------------ persistence
def test_anomaly_field_persists_like_the_steering_fields():
    form = segment(CHAT_JS, "function formSettings()", "function pack(")
    assert 'anomaly_factor: $("anomaly-factor").value,' in form
    pack = segment(CHAT_JS, "function pack(strip)", "function chatExport")
    assert 'anomaly_factor: $("anomaly-factor").value,' in pack
    applied = segment(CHAT_JS, "function applyFormData(data)", "function restore()")
    assert '$("anomaly-factor").value = String(settings.anomaly_factor)' in applied
    assert '"anomaly-factor"' in CHAT_JS
    assert '"steer-strength", "anomaly-factor"' in CHAT_JS  # same saveSoon listener list


# ------------------------------------------------------------------ anomaly display
def test_anomaly_record_is_stored_and_reported_by_handle():
    handle = segment(CHAT_JS, "function handle(msg, record)", "async function send(event)")
    assert 'record.type === "anomaly"' in handle
    assert "msg.anomaly = record;" in handle
    assert '"Anomaly stop at token #" + record.i' in handle
    assert 'Number(record.entropy).toFixed(2)' in handle
    assert 'Number(record.baseline).toFixed(2)' in handle
    assert '" (x" + record.factor + ")"' in handle
    assert '"error"' in handle


def test_flagged_tokens_get_the_anomaly_class_and_css():
    span = segment(CHAT_JS, "function tokenSpan(t, msg, visibleSpace)", "function fill(")
    assert 'if (t.anomaly) node.classList.add("anomaly");' in span
    rule = ".tok.anomaly { outline: 2px solid #ff5252; outline-offset: -1px; }"
    assert rule in CHAT_CSS
    assert rule in TRACE_CSS


def test_anomaly_message_wins_the_final_status_in_send_and_fork():
    send = segment(CHAT_JS, "async function send(event)", "function newChat()")
    assert 'if (assistant.anomaly) setStatus("Anomaly stop at token #" + assistant.anomaly.i' in send
    assert send.index("if (assistant.anomaly)") < send.index("else if (assistant.error)")
    fork = segment(CHAT_JS, "async function forkFromToken", "function overlayNote")
    assert 'if (forked.anomaly) setStatus("Anomaly stop at token #" + forked.anomaly.i' in fork
    assert fork.index("if (forked.anomaly)") < fork.index("else if (forked.error)")
    # Forked continuation tokens are re-indexed; the anomaly record follows suit.
    assert '(record.type === "token" || record.type === "anomaly")' in fork
    assert "baseIndex + record.i" in fork


def test_anomaly_record_survives_serialize_and_normalize():
    assert "anomaly: m.anomaly || null," in CHAT_JS
    assert 'anomaly: (m.anomaly && typeof m.anomaly === "object") ? m.anomaly : null,' in CHAT_JS


# ------------------------------------------------------------------ syntax
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not available")
def test_chat_js_passes_node_check():
    result = subprocess.run(
        ["node", "--check", str(UI / "chat.js")],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
