"""Hardening tests for the report/dashboard CLI wrappers.

Covers clean (traceback-free) exits on missing/empty/corrupt checkpoints,
output-path clobber protection, port validation/binding, the dashboard
Host check and empty-report guard, and HTML escaping of hostile tensor
names in the report file and in what the dashboard serves.
"""

import argparse
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest
import torch

from model_clinic._tools import dashboard as dashboard_mod
from model_clinic._tools import report as report_mod
from model_clinic._tools.dashboard import _SingleFileHandler


def _save(tmp_path, name="good.pt", sd=None):
    path = tmp_path / name
    torch.save(sd if sd is not None else {"w": torch.randn(8, 8)}, str(path))
    return path


def _assert_clean_exit(exc_info, capsys, code=1):
    assert exc_info.value.code == code
    captured = capsys.readouterr()
    assert "Traceback" not in captured.out + captured.err
    return captured


# --------------------------------------------------------------------- report

class TestReportErrorPaths:
    def test_missing_checkpoint_exits_cleanly(self, tmp_path, capsys):
        missing = tmp_path / "definitely_missing_12345.pt"
        with pytest.raises(SystemExit) as exc:
            report_mod.main([str(missing), "-o", str(tmp_path / "r.html")])
        captured = _assert_clean_exit(exc, capsys)
        assert "model-clinic: error:" in captured.err
        assert "Checkpoint not found" in captured.err
        assert not (tmp_path / "r.html").exists()

    @pytest.mark.parametrize("sd", [
        {},                                  # empty checkpoint
        {"config": "not a tensor"},          # no tensors at all
        {"epoch": torch.tensor(3)},          # metadata tensor only
    ])
    def test_empty_or_weightless_checkpoint_exits_cleanly(self, tmp_path, capsys, sd):
        path = tmp_path / "empty.pt"
        torch.save(sd, str(path))
        with pytest.raises(SystemExit) as exc:
            report_mod.main([str(path), "-o", str(tmp_path / "r.html")])
        captured = _assert_clean_exit(exc, capsys)
        assert "model-clinic: error:" in captured.err
        assert not (tmp_path / "r.html").exists()

    def test_corrupt_checkpoint_exits_cleanly(self, tmp_path, capsys):
        path = tmp_path / "corrupt.pt"
        path.write_bytes(b"this is not a checkpoint")
        with pytest.raises(SystemExit) as exc:
            report_mod.main([str(path), "-o", str(tmp_path / "r.html")])
        captured = _assert_clean_exit(exc, capsys)
        assert "model-clinic: error:" in captured.err

    def test_empty_model_arg_is_usage_error(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as exc:
            report_mod.main(["", "-o", str(tmp_path / "r.html")])
        captured = _assert_clean_exit(exc, capsys, code=2)
        assert "model path must not be empty" in captured.err

    def test_runtime_flag_on_plain_checkpoint_exits_cleanly(self, tmp_path, capsys):
        # A bare state dict cannot be loaded as a runnable model; that
        # must be a clean error (and no half-written report), not a traceback.
        path = _save(tmp_path)
        out = tmp_path / "r.html"
        with pytest.raises(SystemExit) as exc:
            report_mod.main([str(path), "--runtime", "-o", str(out)])
        captured = _assert_clean_exit(exc, capsys)
        assert "model-clinic: error:" in captured.err
        assert not out.exists()


class TestReportOutputPath:
    def test_output_is_directory_refused_and_input_untouched(self, tmp_path, capsys):
        path = _save(tmp_path)
        before = path.read_bytes()
        with pytest.raises(SystemExit) as exc:
            report_mod.main([str(path), "-o", str(tmp_path)])
        captured = _assert_clean_exit(exc, capsys)
        assert "is a directory" in captured.err
        assert path.read_bytes() == before

    def test_output_parent_missing_refused(self, tmp_path, capsys):
        path = _save(tmp_path)
        with pytest.raises(SystemExit) as exc:
            report_mod.main([str(path), "-o", str(tmp_path / "nope" / "r.html")])
        captured = _assert_clean_exit(exc, capsys)
        assert "does not exist" in captured.err

    def test_output_same_as_input_refused(self, tmp_path, capsys):
        path = _save(tmp_path)
        before = path.read_bytes()
        with pytest.raises(SystemExit) as exc:
            report_mod.main([str(path), "-o", str(path)])
        captured = _assert_clean_exit(exc, capsys)
        assert "refusing to overwrite" in captured.err
        # The checkpoint must survive byte-for-byte (previously -- the
        # report happily overwrote it with HTML and exited 0).
        assert path.read_bytes() == before

    def test_output_same_as_input_via_dotdot_spelling_refused(self, tmp_path, capsys):
        path = _save(tmp_path)
        before = path.read_bytes()
        sneaky = str(tmp_path / "sub" / ".." / "good.pt")
        with pytest.raises(SystemExit) as exc:
            report_mod.main([str(path), "-o", sneaky])
        _assert_clean_exit(exc, capsys)
        assert path.read_bytes() == before

    def test_validate_output_path_parent_is_file(self, tmp_path):
        path = _save(tmp_path)
        with pytest.raises(ValueError, match="not a directory"):
            report_mod._validate_output_path(str(path), str(path) + "/r.html")


class TestReportHappyPath:
    def test_writes_html_report(self, tmp_path, capsys):
        path = _save(tmp_path)
        out = tmp_path / "r.html"
        report_mod.main([str(path), "-o", str(out)])
        html = out.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in html
        captured = capsys.readouterr()
        assert "Done." in captured.out

    def test_auto_filename_used_when_no_output(self, tmp_path, monkeypatch):
        path = _save(tmp_path, "mymodel.pt")
        monkeypatch.chdir(tmp_path)
        report_mod.main([str(path)])
        generated = list(tmp_path.glob("mymodel_*.html"))
        assert len(generated) == 1

    def test_hostile_tensor_names_are_escaped_in_html(self, tmp_path):
        evil = '<script>alert("xss")</script>'
        evil2 = '<img src=x onerror=alert(2)>'
        path = _save(tmp_path, "evil.pt",
                     sd={evil: torch.randn(8, 8), f"{evil2}.weight": torch.ones(4)})
        out = tmp_path / "evil.html"
        report_mod.main([str(path), "-o", str(out), "--debug"])
        html = out.read_text(encoding="utf-8")
        assert evil not in html
        assert evil2 not in html
        assert "&lt;script&gt;" in html


class TestAutoFilename:
    @pytest.mark.parametrize("model,expected_prefix", [
        ("model.pt", "model_"),
        ("dir/model.pth", "model_"),
        (".pt", "report_"),
        ("..", "report_"),
        ("", "report_"),
    ])
    def test_prefix(self, model, expected_prefix):
        name = report_mod._auto_filename(model)
        assert name.startswith(expected_prefix)
        assert name.endswith(".html")
        assert "<" not in name and ">" not in name

    def test_long_name_truncated(self):
        name = report_mod._auto_filename("a" * 200 + ".pt")
        assert len(name) <= 60 + len("_2026-01-01_0000.html")


# ------------------------------------------------------------------ dashboard

class TestPortType:
    @pytest.mark.parametrize("value,expected", [("0", 0), ("7860", 7860), ("65535", 65535)])
    def test_valid(self, value, expected):
        assert dashboard_mod._port_type(value) == expected

    @pytest.mark.parametrize("value", ["99999", "-1", "65536", "abc", "80.5", ""])
    def test_invalid(self, value):
        with pytest.raises(argparse.ArgumentTypeError):
            dashboard_mod._port_type(value)


class TestIsLocalHost:
    @pytest.mark.parametrize("host", [
        "127.0.0.1", "127.0.0.1:7860", "localhost", "localhost:1234",
        "LOCALHOST", "localhost.", "::1", "[::1]", "[::1]:7860",
    ])
    def test_local_hosts_accepted(self, host):
        assert dashboard_mod._is_local_host(host)

    @pytest.mark.parametrize("host", [
        "", None, "evil.example", "evil.example:80", "localhost.evil.example",
        "127.0.0.1.evil.example", "localhost:80:90", "[::1", "0.0.0.0",
    ])
    def test_foreign_hosts_refused(self, host):
        assert not dashboard_mod._is_local_host(host)


class TestInjectBanner:
    def test_banner_after_plain_body(self):
        out = dashboard_mod._inject_banner(b"<html><body>hi</body></html>")
        assert out.startswith(b"<html><body><div ")
        assert out.endswith(b"hi</body></html>")

    def test_banner_after_body_with_attributes(self):
        out = dashboard_mod._inject_banner(b'<body class="x">hi</body>')
        assert b'<body class="x"><div ' in out

    def test_no_body_tag_left_unchanged(self):
        raw = b"<html>hi</html>"
        assert dashboard_mod._inject_banner(raw) == raw


@pytest.fixture
def handler_server():
    """Serve _SingleFileHandler on an ephemeral port; restore class state."""
    saved = _SingleFileHandler.report_bytes
    server = HTTPServer(("127.0.0.1", 0), _SingleFileHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        _SingleFileHandler.report_bytes = saved


def _request(port, path="/", headers=None, method="GET"):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                   headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read()


class TestDashboardHandler:
    def test_serves_report_with_security_headers(self, handler_server):
        body = b"<html><body>report</body></html>"
        _SingleFileHandler.report_bytes = body
        status, headers, payload = _request(handler_server.server_port)
        assert status == 200
        assert payload == body
        assert headers["Content-Type"] == "text/html; charset=utf-8"
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
        assert headers["Content-Length"] == str(len(body))

    def test_empty_report_is_500_not_blank_200(self, handler_server):
        _SingleFileHandler.report_bytes = b""
        status, _, _ = _request(handler_server.server_port)
        assert status == 500

    def test_unloaded_report_is_500(self, handler_server):
        _SingleFileHandler.report_bytes = None
        status, _, _ = _request(handler_server.server_port)
        assert status == 500

    @pytest.mark.parametrize("host", ["::1", "[::1]", "[::1]:9999", "localhost."])
    def test_bare_ipv6_and_trailing_dot_hosts_served(self, handler_server, host):
        _SingleFileHandler.report_bytes = b"<html><body>x</body></html>"
        status, _, _ = _request(handler_server.server_port, headers={"Host": host})
        assert status == 200

    @pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example"])
    def test_foreign_host_refused(self, handler_server, host):
        _SingleFileHandler.report_bytes = b"<html><body>x</body></html>"
        status, _, _ = _request(handler_server.server_port, headers={"Host": host})
        assert status == 403

    def test_head_returns_headers_without_body(self, handler_server):
        body = b"<html><body>report</body></html>"
        _SingleFileHandler.report_bytes = body
        status, headers, payload = _request(handler_server.server_port, method="HEAD")
        assert status == 200
        assert payload == b""
        assert headers["Content-Length"] == str(len(body))

    def test_served_html_escapes_hostile_tensor_names(self, handler_server, tmp_path):
        # Build the interactive report exactly as dashboard main does and
        # confirm what the handler serves carries no raw payload.
        from model_clinic._health_score import compute_health_score
        from model_clinic._loader import build_meta
        from model_clinic._report import generate_report
        from model_clinic.clinic import diagnose, prescribe

        evil = '<script>alert("xss")</script>'
        sd = {evil: torch.randn(8, 8)}
        meta = build_meta(sd, source="checkpoint")
        findings = diagnose(sd)
        out = tmp_path / "dash.html"
        generate_report(sd, findings, prescribe(findings),
                        compute_health_score(findings), meta, str(out),
                        interactive=True)
        _SingleFileHandler.report_bytes = dashboard_mod._inject_banner(
            out.read_bytes())
        status, _, payload = _request(handler_server.server_port)
        assert status == 200
        text = payload.decode("utf-8", errors="replace")
        assert evil not in text
        assert "&lt;script&gt;" in text
        assert "model-clinic dashboard" in text  # banner present


class TestDashboardErrorPaths:
    def test_missing_checkpoint_exits_cleanly(self, tmp_path, capsys):
        missing = tmp_path / "definitely_missing_12345.pt"
        with pytest.raises(SystemExit) as exc:
            dashboard_mod.main([str(missing), "--no-browser"])
        captured = _assert_clean_exit(exc, capsys)
        assert "model-clinic: error:" in captured.err
        assert "Checkpoint not found" in captured.err

    def test_empty_checkpoint_exits_cleanly(self, tmp_path, capsys):
        path = tmp_path / "empty.pt"
        torch.save({}, str(path))
        with pytest.raises(SystemExit) as exc:
            dashboard_mod.main([str(path), "--no-browser"])
        captured = _assert_clean_exit(exc, capsys)
        assert "model-clinic: error:" in captured.err

    @pytest.mark.parametrize("port", ["99999", "-1", "abc"])
    def test_invalid_port_is_usage_error_not_traceback(self, tmp_path, capsys, port):
        path = _save(tmp_path)
        with pytest.raises(SystemExit) as exc:
            dashboard_mod.main([str(path), "--no-browser", "--port", port])
        _assert_clean_exit(exc, capsys, code=2)

    def test_empty_model_arg_is_usage_error(self, capsys):
        with pytest.raises(SystemExit) as exc:
            dashboard_mod.main(["", "--no-browser"])
        captured = _assert_clean_exit(exc, capsys, code=2)
        assert "model path must not be empty" in captured.err

    def test_generate_failure_cleans_temp_and_exits_cleanly(self, tmp_path, capsys, monkeypatch):
        import model_clinic._report as report_module

        path = _save(tmp_path)
        seen = {}

        def boom(*args, **kwargs):
            seen["report_path"] = args[5] if len(args) > 5 else kwargs.get("output_path")
            raise OSError("disk full")

        monkeypatch.setattr(report_module, "generate_report", boom)
        with pytest.raises(SystemExit) as exc:
            dashboard_mod.main([str(path), "--no-browser"])
        captured = _assert_clean_exit(exc, capsys)
        assert "disk full" in captured.err
        # The NamedTemporaryFile(delete=False) must not be leaked.
        assert seen["report_path"]
        assert not Path(seen["report_path"]).exists()

    def test_all_ports_busy_exits_cleanly(self, tmp_path, capsys, monkeypatch):
        path = _save(tmp_path)

        class BusyServer:
            def __init__(self, *args, **kwargs):
                raise OSError("address in use")

        monkeypatch.setattr(dashboard_mod, "HTTPServer", BusyServer)
        with pytest.raises(SystemExit) as exc:
            dashboard_mod.main([str(path), "--no-browser", "--port", "7860"])
        captured = _assert_clean_exit(exc, capsys)
        assert "Could not bind" in captured.err

    def test_port_65535_busy_does_not_overflow(self, tmp_path, capsys, monkeypatch):
        # Incrementing past 65535 used to raise OverflowError from bind().
        path = _save(tmp_path)

        class BusyServer:
            def __init__(self, *args, **kwargs):
                raise OSError("address in use")

        monkeypatch.setattr(dashboard_mod, "HTTPServer", BusyServer)
        with pytest.raises(SystemExit) as exc:
            dashboard_mod.main([str(path), "--no-browser", "--port", "65535"])
        captured = _assert_clean_exit(exc, capsys)
        assert "Could not bind" in captured.err


class TestDashboardServing:
    """Drive main() with serve_forever replaced by a one-request fetch."""

    def _run_main_capturing_body(self, monkeypatch, argv):
        seen = {}

        def fake_serve_forever(server):
            seen["port"] = server.server_address[1]
            result = {}

            def fetch():
                try:
                    with urllib.request.urlopen(
                            f"http://127.0.0.1:{seen['port']}/", timeout=10) as resp:
                        result["status"] = resp.status
                        result["body"] = resp.read()
                except Exception as error:  # noqa: BLE001 - surfaced below
                    result["error"] = error

            thread = threading.Thread(target=fetch, daemon=True)
            thread.start()
            server.handle_request()  # serve the one fetch, then "return"
            thread.join(timeout=10)
            seen.update(result)

        monkeypatch.setattr(HTTPServer, "serve_forever", fake_serve_forever)
        dashboard_mod.main(argv)
        return seen

    def test_ephemeral_port_zero_advertises_actual_port(self, tmp_path, capsys, monkeypatch):
        path = _save(tmp_path)
        seen = self._run_main_capturing_body(
            monkeypatch, [str(path), "--no-browser", "--port", "0"])
        assert seen["port"] != 0
        assert seen["status"] == 200
        assert b"model-clinic dashboard" in seen["body"]  # banner injected
        captured = capsys.readouterr()
        assert f"localhost:{seen['port']}" in captured.out

    def test_busy_port_falls_back_to_next(self, tmp_path, monkeypatch):
        import socket

        path = _save(tmp_path)
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        busy_port = blocker.getsockname()[1]
        try:
            if busy_port + 1 > 65535:
                pytest.skip("no next port available")
            seen = self._run_main_capturing_body(
                monkeypatch,
                [str(path), "--no-browser", "--port", str(busy_port)])
        finally:
            blocker.close()
        assert seen["port"] == busy_port + 1
        assert seen["status"] == 200
