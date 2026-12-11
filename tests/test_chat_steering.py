"""Chat-page activation-steering controls, mirroring the Live Trace page.

String-assertion style like tests/test_ui_surfaces.py: DOM execution is not
available here, so these pin the ids, the steeringSettings() validation, its
spread into samplingPayload(), and the persistence wiring.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

UI = Path(__file__).parent.parent / "src/model_clinic/_tools/graph_ui"
CHAT_HTML = (UI / "chat.html").read_text(encoding="utf-8")
CHAT_JS = (UI / "chat.js").read_text(encoding="utf-8")
TRACE_HTML = (UI / "trace.html").read_text(encoding="utf-8")
TRACE_JS = (UI / "trace.js").read_text(encoding="utf-8")


def segment(source, start, end):
    begin = source.index(start)
    finish = source.index(end, begin)
    return source[begin:finish]


def title_for(page, element_id):
    match = re.search(r'id="' + re.escape(element_id) + r'"[^>]*\btitle="([^"]*)"', page)
    assert match, element_id
    return match.group(1)


# ------------------------------------------------------------------ chat.html
def test_chat_html_has_the_three_steering_inputs():
    for element_id in ("steer-path", "steer-layers", "steer-strength", "steer-controls"):
        assert f'id="{element_id}"' in CHAT_HTML
    # Sitting with the other sampling controls (temperature/seed/topk).
    assert CHAT_HTML.index('id="topk"') < CHAT_HTML.index('id="steer-path"') < CHAT_HTML.index('id="export-chat"')


def test_chat_steering_copy_matches_the_trace_page():
    for element_id in ("steer-path", "steer-layers", "steer-strength"):
        assert title_for(CHAT_HTML, element_id) == title_for(TRACE_HTML, element_id)
    assert 'placeholder="none"' in CHAT_HTML
    assert 'placeholder="last"' in CHAT_HTML


# ------------------------------------------------------------------ chat.js steering
def test_chat_steering_settings_mirrors_trace_validation():
    steering = segment(CHAT_JS, "function steeringSettings()", "function samplingPayload()")
    trace = segment(TRACE_JS, "function steeringSettings()", "function settings()")
    assert 'const path = $("steer-path").value.trim();' in steering
    assert "if (!path) return {};" in steering
    if 'backend() === "llama"' in steering:  # chat has no runtime <select>
        assert '$("runtime").value === "llama"' not in steering
    assert 'throw Error("Steering needs hidden-state access; use the transformers backend.");' in steering
    assert "Steering needs hidden-state access" in trace
    assert 'layers = rawLayers.split(",").map(s => s.trim()).filter(Boolean).map(Number);' in steering
    assert "layers.some(v => !Number.isInteger(v) || v < 0)" in steering
    assert 'throw Error("Steering layers must be comma-separated non-negative layer numbers.");' in steering
    assert 'const strength = rawStrength === "" ? 1.0 : Number(rawStrength);' in steering
    assert "if (!Number.isFinite(strength))" in steering
    assert 'throw Error("Steering strength must be a finite number.");' in steering
    assert "return {steering_path: path, steering_layers: layers, steering_strength: strength};" in steering


def test_sampling_payload_spreads_steering_and_both_senders_use_it():
    payload = segment(CHAT_JS, "function samplingPayload()", "function isControl")
    assert "...steeringSettings()" in payload
    assert "steering_path" not in payload  # keys come from steeringSettings() itself
    send = segment(CHAT_JS, "async function send(event)", "function newChat()")
    fork = segment(CHAT_JS, "async function forkFromToken", "function overlayNote")
    assert "...samplingPayload()," in send
    assert "...samplingPayload()," in fork


def test_bad_steering_is_rejected_before_any_request_is_sent():
    # send() validates before pushing the user/assistant turns.
    send = segment(CHAT_JS, "async function send(event)", "function newChat()")
    guard = 'try { steeringSettings(); } catch (error) { setStatus(error.message, "error"); return; }'
    assert guard in send
    assert send.index(guard) < send.index("const assistant = blankAssistant();")
    # forkFromToken() validates before saveRun()/mutating the transcript, so a
    # fork inherits the current controls but never streams on bad ones.
    fork = segment(CHAT_JS, "async function forkFromToken", "function overlayNote")
    assert guard in fork
    assert fork.index(guard) < fork.index("saveRun();")


# ------------------------------------------------------------------ persistence / gating
def test_steering_fields_persist_like_temperature_and_seed():
    form = segment(CHAT_JS, "function formSettings()", "function pack(")
    assert 'steering_path: $("steer-path").value,' in form
    assert 'steering_layers: $("steer-layers").value,' in form
    assert 'steering_strength: $("steer-strength").value,' in form
    pack = segment(CHAT_JS, "function pack(strip)", "function chatExport")
    assert 'steering_path: $("steer-path").value,' in pack
    assert 'steering_layers: $("steer-layers").value,' in pack
    assert 'steering_strength: $("steer-strength").value,' in pack
    applied = segment(CHAT_JS, "function applyFormData(data)", "function restore()")
    assert '$("steer-path").value = String(settings.steering_path)' in applied
    assert '$("steer-layers").value = String(settings.steering_layers)' in applied
    assert '$("steer-strength").value = String(settings.steering_strength)' in applied
    assert '"steer-path", "steer-layers", "steer-strength"' in CHAT_JS


def test_show_runtime_hides_steering_for_llama_like_trace():
    show = segment(CHAT_JS, "function showRuntime()", "function serializeMessage")
    assert '$("steer-controls").style.visibility = which === "transformers" ? "visible" : "hidden"' in show
    assert '$("steer-controls").style.visibility = hf ? "visible" : "hidden"' in TRACE_JS


# ------------------------------------------------------------------ syntax
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not available")
def test_chat_js_passes_node_check():
    result = subprocess.run(
        ["node", "--check", str(UI / "chat.js")],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
