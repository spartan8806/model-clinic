"""Hardening tests for graph_workspace error sanitization and route framing.

_client_error must never leak local paths, stack details or parser internals
to HTTP clients; every POST/GET-export route must answer with the same JSON
error shape; and Content-Length framing must be strict (one fixed message).
"""

import json
import re
import socket
import threading
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path

import pytest

from model_clinic._tools import graph_workspace
from model_clinic._tools.graph_workspace import (
    _INTERNAL_ERROR,
    _MAX_CLIENT_ERROR,
    Workspace,
    _client_error,
    _client_error_details,
    _content_length,
    _sanitize_client_text,
    create_server,
)

WIN_SECRET = r"C:\Users\alice\secret\model.gguf"
POSIX_SECRET = "/srv/secret/model.bin"


# ------------------------------------------------------------------ unit: sanitize
def test_clean_authored_errors_pass_through():
    assert _client_error(ValueError("Unknown token #5.")) == "Unknown token #5."
    assert _client_error_details(ValueError("Unknown token #5.")) == ("Unknown token #5.", 400)
    assert _sanitize_client_text("Choose a runtime.") == "Choose a runtime."


@pytest.mark.parametrize("message", [
    rf"{WIN_SECRET} is not a folder.",
    rf"Cannot read {WIN_SECRET}: Access is denied",
    f"Missing {POSIX_SECRET}",
    r"\\server\share\secret\file.txt missing",
    r'open "C:\Users\alice\secret\x.bin" failed',
    f"in {Path.home()}/secret/file.txt gone",
    "Missing /home/alice smith/secret/model.bin",
    r"Cannot read D:\model-clinic fixed\secret\config.json: Access is denied",
    "log: file:///srv/secret/llama.log",
])
def test_absolute_paths_never_reach_the_client(message):
    cleaned = _client_error(ValueError(message))
    for leaked in ("alice", "secret", "server", "share", str(Path.home())):
        assert leaked not in cleaned, cleaned
    assert "<path>" in cleaned


def test_useful_tail_of_path_errors_survives_sanitizing():
    cleaned = _client_error(ValueError(rf"Cannot read {WIN_SECRET}: Access is denied"))
    assert cleaned.startswith("Cannot read <path>:") and "Access is denied" in cleaned


def test_oserror_uses_strerror_not_the_filename_it_carries():
    missing = FileNotFoundError(2, "No such file or directory", WIN_SECRET)
    assert _client_error(missing) == "No such file or directory"
    denied = PermissionError(13, "Permission denied", WIN_SECRET)
    assert _client_error(denied) == "Permission denied"
    # Transport failures the user must hear about keep their text (no filename).
    reset = ConnectionResetError(10054, "An existing connection was forcibly closed")
    assert "forcibly closed" in _client_error(reset)
    plain = OSError("failed at /srv/private/thing.bin")
    cleaned = _client_error(plain)
    assert "private" not in cleaned and "thing.bin" not in cleaned


def test_url_credentials_are_redacted():
    cleaned = _client_error(ValueError("failed at http://alice:hunter2@127.0.0.1:9/x"))
    assert "hunter2" not in cleaned and "alice" not in cleaned


def test_internal_errors_are_generic_logged_and_500(capsys):
    message, status = _client_error_details(RuntimeError(rf"boom {WIN_SECRET}"))
    assert (message, status) == (_INTERNAL_ERROR, 500)
    assert "alice" not in message and "boom" not in message
    assert "RuntimeError" in capsys.readouterr().err  # still traced server-side


@pytest.mark.parametrize("error", [
    ValueError(""),
    ValueError('Traceback (most recent call last):\n  File "C:\\x\\y.py", line 3\nValueError: bad'),
    ValueError('  File "/srv/private/y.py", line 3, in f'),
])
def test_empty_or_traceback_shaped_value_errors_are_internal(error):
    assert _client_error_details(error) == (_INTERNAL_ERROR, 500)


def test_json_and_encoding_errors_get_fixed_messages():
    with pytest.raises(json.JSONDecodeError) as caught:
        json.loads("{oops")
    assert _client_error_details(caught.value) == ("Invalid JSON.", 400)
    error = UnicodeDecodeError("utf-8", b"\xff\xfe", 0, 1, "invalid start byte")
    assert _client_error_details(error) == ("Invalid request encoding.", 400)


def test_missing_field_keyerror_is_a_clean_400():
    assert _client_error_details(KeyError("source")) == ("Missing required field: source.", 400)
    assert _client_error_details(KeyError("not a field!")) == (_INTERNAL_ERROR, 500)


def test_long_and_control_laden_messages_are_capped():
    cleaned = _client_error(ValueError("x" * 5000))
    assert len(cleaned) == _MAX_CLIENT_ERROR and cleaned.endswith("...")
    messy = _client_error(ValueError("bad\nline\t\x1b[31mred\x1b[0m"))
    assert "\n" not in messy and "\x1b" not in messy and "bad line" in messy and "red" in messy


def test_broken_str_exception_cannot_break_the_error_path():
    class BadStr(ValueError):
        def __str__(self):
            raise RuntimeError("no str")

    assert _client_error_details(BadStr()) == (_INTERNAL_ERROR, 500)


# ------------------------------------------------------------------ unit: framing
def _headers(**headers):
    message = Message()
    for name, value in headers.items():
        message[name.replace("_", "-")] = value
    return message


@pytest.mark.parametrize("headers", [
    _headers(),                                            # missing
    _headers(Content_Length=""),                          # empty
    _headers(Content_Length="abc"),                       # not a number (must not echo it)
    _headers(Content_Length="-1"),                        # negative
    _headers(Content_Length="0"),                         # zero
    _headers(Content_Length="+5"),                        # sign is not a plain decimal
    _headers(Content_Length="1_0"),                       # underscore literal
    _headers(Content_Length="5.0"),                       # fraction
    _headers(Content_Length=str(8_000_001)),              # oversized
    _headers(Content_Length="999999999999999999999"),     # absurd
    _headers(**{"Content-Length": "5", "Transfer-Encoding": "chunked"}),
])
def test_content_length_rejects_bad_framing_with_one_fixed_message(headers):
    with pytest.raises(ValueError, match="Invalid request size.") as caught:
        _content_length(headers)
    assert "abc" not in str(caught.value)


def test_content_length_accepts_plain_decimals_and_identical_duplicates():
    assert _content_length(_headers(Content_Length="42")) == 42
    assert _content_length(_headers(Content_Length=" 42 ")) == 42
    assert _content_length(_headers(Content_Length=str(8_000_000))) == 8_000_000
    duplicate = Message()
    duplicate["Content-Length"] = "5"
    duplicate["Content-Length"] = "5"
    assert _content_length(duplicate) == 5
    conflicting = Message()
    conflicting["Content-Length"] = "5"
    conflicting["Content-Length"] = "6"
    with pytest.raises(ValueError, match="Invalid request size."):
        _content_length(conflicting)


# ------------------------------------------------------------------ HTTP surface
@pytest.fixture
def served_server(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_CLINIC_NO_DISCOVERY", "1")  # never touch a real workspace.json
    monkeypatch.setenv("MODEL_CLINIC_CACHE", str(tmp_path / "cache"))  # nor the real run store
    server = create_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_port
    page = urllib.request.urlopen(f"http://127.0.0.1:{port}/step", timeout=30).read().decode()
    key = re.search(r'name="workspace-key" content="([^"]+)"', page).group(1)
    yield port, key
    server.shutdown()
    server.server_close()


def _post(port, path, body, key=None):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["X-Workspace-Key"] = key
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(), headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


def _raw_post(port, header_lines, body=b"{}", shutdown_write=False):
    lines = [f"POST /api/config HTTP/1.1", f"Host: 127.0.0.1:{port}", "Connection: close"]
    lines += header_lines
    request = ("\r\n".join(lines) + "\r\n\r\n").encode()
    with socket.create_connection(("127.0.0.1", port), timeout=30) as sock:
        sock.sendall(request + body)
        if shutdown_write:
            sock.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    head, _, payload = b"".join(chunks).partition(b"\r\n\r\n")
    status = int(head.split()[1])
    return status, json.loads(payload) if payload.strip() else {}


def _key_headers(key, extra=()):
    return [f"X-Workspace-Key: {key}", "Content-Type: application/json", *extra]


@pytest.mark.parametrize("header_lines,body", [
    (["Content-Length: abc"], b"{}"),
    (["Content-Length: -3"], b"{}"),
    (["Content-Length: 0"], b""),
    (["Content-Length: +5"], b"{}"),
    (["Content-Length: 8000001"], b"{}"),          # rejected from the header, body never read
    (["Content-Length: 2", "Content-Length: 5"], b"{}"),
    (["Transfer-Encoding: chunked"], b"0\r\n\r\n"),
    ([], b"{}"),                                    # no Content-Length at all
], ids=["alpha", "negative", "zero", "plus", "oversized", "conflicting-dup", "chunked", "missing"])
def test_http_content_length_framing_is_strict(served_server, header_lines, body):
    port, key = served_server
    status, payload = _raw_post(port, _key_headers(key, header_lines), body)
    assert status == 400
    assert payload == {"error": "Invalid request size."}


def test_http_short_body_is_rejected(served_server):
    port, key = served_server
    status, payload = _raw_post(
        port, _key_headers(key, ["Content-Length: 100"]), b"{}", shutdown_write=True)
    assert status == 400
    assert payload == {"error": "Invalid request size."}


def test_http_bad_json_and_non_object_get_fixed_messages(served_server):
    port, key = served_server
    status, payload = _raw_post(
        port, _key_headers(key, ["Content-Length: 5"]), b"{oops")
    assert (status, payload) == (400, {"error": "Invalid JSON."})
    status, payload = _post(port, "/api/config", [1, 2], key)
    assert (status, payload) == (400, {"error": "Expected a JSON object."})


def test_http_auth_failure_is_json_403(served_server):
    port, _key = served_server
    status, payload = _post(port, "/api/config", {}, key="wrong-key")
    assert (status, payload) == (403, {"error": "Forbidden."})


def test_http_unknown_post_route_is_404_regardless_of_state(served_server):
    port, key = served_server
    # Nothing is loaded: this must not degrade into "Load a checkpoint first."
    status, payload = _post(port, "/api/nope", {}, key)
    assert (status, payload) == (404, {"error": "Unknown action."})


def test_http_missing_and_typed_fields_are_clean_400s(served_server):
    port, key = served_server
    status, payload = _post(port, "/api/load", {}, key)
    assert (status, payload) == (400, {"error": "Missing required field: source."})
    status, payload = _post(port, "/api/load", {"source": 123}, key)
    assert status == 400 and "checkpoint folder" in payload["error"]
    status, payload = _post(port, "/api/graph", {"limit": "NaN-ish"}, key)
    assert (status, payload) == (400, {"error": "Load a checkpoint first."})  # state check first, still clean


def test_http_route_errors_sanitize_paths_and_split_status(served_server, monkeypatch):
    port, key = served_server

    def raising(exc):
        def factory(source, device="cpu"):
            raise exc
        return factory

    monkeypatch.setattr(graph_workspace, "Checkpoint", raising(
        ValueError(rf"Cannot load {WIN_SECRET}")))
    status, payload = _post(port, "/api/load", {"source": "m"}, key)
    assert status == 400 and "alice" not in payload["error"] and "secret" not in payload["error"]

    monkeypatch.setattr(graph_workspace, "Checkpoint", raising(
        FileNotFoundError(2, "No such file or directory", rf"C:\Users\alice\secret\config.json")))
    status, payload = _post(port, "/api/load", {"source": "m"}, key)
    assert (status, payload) == (400, {"error": "No such file or directory"})

    monkeypatch.setattr(graph_workspace, "Checkpoint", raising(
        RuntimeError(rf"boom in {WIN_SECRET}")))
    status, payload = _post(port, "/api/load", {"source": "m"}, key)
    assert (status, payload) == (500, {"error": _INTERNAL_ERROR})
    assert "alice" not in json.dumps(payload) and "boom" not in json.dumps(payload)


def test_http_graph_limit_type_error_is_a_clean_400(served_server, monkeypatch):
    port, key = served_server
    # Load a checkpoint double so dispatch reaches the limit parsing.
    checkpoint = type("C", (), {})()
    monkeypatch.setattr(graph_workspace, "Checkpoint", lambda source, device="cpu": checkpoint)
    monkeypatch.setattr(graph_workspace.Workspace, "first_token",
                        staticmethod(lambda clinic: {"count": 0, "first": 0}))
    status, _payload = _post(port, "/api/load", {"source": "m"}, key)
    assert status == 200
    status, payload = _post(port, "/api/graph", {"table": "input", "id": 1, "limit": [1]}, key)
    assert (status, payload) == (400, {"error": "Limit must be a number."})


def test_http_stream_error_event_is_sanitized(served_server, monkeypatch):
    port, key = served_server

    def factory(source, device="cpu"):
        raise RuntimeError(rf"boom in {POSIX_SECRET}")

    monkeypatch.setattr(graph_workspace, "Checkpoint", factory)
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/stream",
        data=json.dumps({"runtime": "transformers", "source": "some-model",
                         "prompt": "hi", "mode": "raw", "max_tokens": 4}).encode(),
        headers={"Content-Type": "application/json", "X-Workspace-Key": key})
    with urllib.request.urlopen(request, timeout=30) as response:
        events = [json.loads(line) for line in response if line.strip()]
    errors = [e for e in events if e["type"] == "error"]
    assert len(errors) == 1 and errors[0]["message"] == _INTERNAL_ERROR
    assert "alice" not in json.dumps(events) and "boom" not in json.dumps(events)


def test_get_export_errors_are_json_and_query_is_decoded(served_server):
    port, key = served_server
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/runs/export?run_id=nope&key=wrong", timeout=30)
    assert caught.value.code == 403
    assert json.loads(caught.value.read()) == {"error": "Forbidden."}

    # Percent-decoding applies (parse_qs), unlike the old manual split.
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/runs/export?run_id=no%70e&key={key}", timeout=30)
    assert caught.value.code == 400
    assert json.loads(caught.value.read()) == {"error": "Unknown run 'nope'."}


def test_missing_asset_is_a_generic_500_without_the_path(served_server, monkeypatch, tmp_path):
    port, _key = served_server
    monkeypatch.setattr(graph_workspace, "ASSETS", tmp_path / "no-assets-here")
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/step", timeout=30)
    assert caught.value.code == 500
    body = caught.value.read().decode()
    assert json.loads(body) == {"error": _INTERNAL_ERROR}
    assert str(tmp_path) not in body and "no-assets-here" not in body


# ------------------------------------------------------------------ unhashable inputs
def test_set_last_trace_tolerates_unhashable_kind():
    workspace = Workspace()
    workspace.set_last_trace(["chat"], {"x": 1})  # used to raise TypeError: unhashable
    assert workspace.last_trace_by_kind["trace"] == {"x": 1}
    assert workspace.last_trace == {"x": 1}


def test_trace_step_tolerates_unhashable_revision():
    workspace = Workspace()
    workspace.checkpoint = object()
    with pytest.raises(ValueError, match="checkpoint changed"):
        workspace.dispatch("/api/trace/step",
                           {"revision": ["x"], "ids": [], "token": 1, "promptLength": 0})


def test_http_unhashable_kind_inputs_are_clean(served_server):
    port, key = served_server
    status, payload = _post(port, "/api/trace/last", {"kind": ["chat"]}, key)
    assert (status, payload) == (200, {"trace": None})  # defaults to trace, like unknown strings
    status, payload = _post(port, "/api/runs/list", {"kind": ["chat"]}, key)
    assert (status, payload) == (400, {"error": "Kind must be text."})
    status, payload = _post(port, "/api/runs/save",
                            {"kind": ["chat"], "payload": {"tokens": []}}, key)
    assert status == 200 and payload["ok"] is True and payload["kind"] == "chat"
    status, payload = _post(port, "/api/runs/list", {"kind": "bogus"}, key)
    assert status == 400 and "Unknown run kind" in payload["error"]
