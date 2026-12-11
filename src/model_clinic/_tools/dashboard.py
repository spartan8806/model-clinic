"""Dashboard: Serve an interactive model health report in a local browser.

Usage:
    model-clinic dashboard checkpoint.pt
    model-clinic dashboard checkpoint.pt --port 8080
    model-clinic dashboard model_name --hf
    model-clinic dashboard checkpoint.pt --no-browser
"""

import argparse
import os
import re
import sys
import tempfile
import threading
import webbrowser
from datetime import datetime
from http.server import HTTPServer, SimpleHTTPRequestHandler

# Errors a user can hit with a bad/missing/corrupt checkpoint. main()
# turns these into a clean exit instead of a traceback (same tuple the
# other _tools CLIs use).
_ERRORS = (ImportError, OSError, RuntimeError, ValueError)


def _auto_filename(model_path):
    """Generate report filename from model name."""
    base = os.path.basename(str(model_path))
    name = re.sub(r'\.(pt|pth|safetensors|bin|ckpt)$', '', base)
    name = re.sub(r'[^\w\-.]', '_', name)
    if len(name) > 60:
        name = name[:60]
    name = name.strip(".") or "report"
    return f"{name}_dashboard.html"


def _port_type(value):
    """argparse type for --port: 0 (ephemeral) to 65535, nothing else.

    Without this, ``--port 99999``/``-1`` reached HTTPServer and died
    with an uncaught OverflowError traceback from socket.bind.
    """
    try:
        port = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"invalid port number: {value!r}")
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError(
            f"port out of range (0-65535): {port}")
    return port


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _is_local_host(host_header):
    """True when a Host header names this machine (DNS-rebinding guard).

    Handles the forms browsers actually send: ``name``, ``name:port``,
    ``[::1]``, ``[::1]:port``, and bare ``::1``. The old
    ``rsplit(":", 1)`` parsing falsely rejected bare/bracketed-no-port
    IPv6 (``::1`` -> ``":"``). A trailing dot (``localhost.``) is the
    same local host. Anything else — foreign names, lookalikes like
    ``127.0.0.1.evil.example``, missing/empty Host — is refused.
    """
    host = (host_header or "").strip().lower()
    if not host:
        return False
    if host.startswith("["):
        end = host.find("]")
        if end == -1:
            return False
        host = host[1:end]
    elif host.count(":") == 1:
        host = host.split(":", 1)[0]
    # Multiple colons and no brackets: bare IPv6 literal, use as-is.
    return host.rstrip(".") in _LOCAL_HOSTS


_BANNER = (
    b'<div style="position:fixed;top:0;left:0;right:0;z-index:9999;'
    b'background:#0d2040;border-bottom:1px solid #2a4a7a;padding:.4rem 1rem;'
    b'font-size:.78rem;color:#64b5f6;font-family:sans-serif;display:flex;'
    b'justify-content:space-between;align-items:center">'
    b'<span>model-clinic dashboard &mdash; live</span>'
    b'<span style="color:#555">Ctrl+C in terminal to stop</span></div>'
    b'<div style="height:2rem"></div>'
)


def _inject_banner(report_bytes):
    """Insert the live-dashboard banner just after the opening <body> tag.

    Tolerates attributes (``<body class=...>``) and reports with no body
    tag (returned unchanged) instead of relying on an exact ``<body>``.
    """
    return re.sub(rb"<body[^>]*>",
                  lambda m: m.group(0) + _BANNER, report_bytes, count=1)


class _SingleFileHandler(SimpleHTTPRequestHandler):
    """HTTP handler that serves a single HTML file for all GET requests."""

    report_path = None  # Set before server starts
    report_bytes = None

    def _serve(self, send_body):
        # Refuse requests whose Host is not this machine (DNS rebinding).
        if not _is_local_host(self.headers.get("Host", "")):
            self.send_error(403, "Forbidden host")
            return
        # Empty bytes is as unloaded as None: serving it would return a
        # blank 200 page instead of telling the user something is wrong.
        if not self.report_bytes:
            self.send_error(500, "Report not loaded")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(self.report_bytes)))
        self.end_headers()
        if send_body:
            try:
                self.wfile.write(self.report_bytes)
            except ConnectionError:
                # Client went away mid-response (closed tab); the next
                # request is unaffected — don't dump a traceback for it.
                pass

    def do_GET(self):
        self._serve(send_body=True)

    def do_HEAD(self):
        self._serve(send_body=False)

    def log_message(self, format, *args):
        # Suppress per-request logs; dashboard prints its own status line
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="model-clinic dashboard",
        description="Serve an interactive model health dashboard on localhost",
    )
    parser.add_argument("model", help="Path to .pt checkpoint or HF model name")
    parser.add_argument("--port", "-p", type=_port_type, default=7860,
                        help="Port to serve on (default: 7860; 0 = pick a free port)")
    parser.add_argument("--hf", action="store_true",
                        help="Load as HuggingFace model")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not auto-open browser")
    parser.add_argument("--debug", action="store_true",
                        help="Include raw tensor stats in the report")
    args = parser.parse_args(argv)
    if not str(args.model).strip():
        parser.error("model path must not be empty")

    from model_clinic._loader import load_state_dict, build_meta
    from model_clinic.clinic import diagnose, prescribe
    from model_clinic._health_score import compute_health_score
    from model_clinic._report import generate_report

    try:
        print(f"Loading: {args.model}")
        state_dict, raw_meta = load_state_dict(args.model, hf=args.hf)
        raw_meta = raw_meta or {}
        if not state_dict:
            raise ValueError(
                f"Cannot assess {args.model}: checkpoint contains no tensors.")
        meta = build_meta(state_dict, source=raw_meta.get("source") or "unknown",
                          extra=raw_meta)

        print("Diagnosing...")
        findings = diagnose(state_dict, meta=raw_meta)
        prescriptions = prescribe(findings)
        health = compute_health_score(findings)

        # Write to a temp file then read back as bytes
        tmp = tempfile.NamedTemporaryFile(suffix=".html", delete=False)
        tmp.close()
        report_path = tmp.name

        print("Building interactive report...")
        try:
            generate_report(
                state_dict, findings, prescriptions, health, meta,
                report_path,
                interactive=True,
                debug=args.debug,
            )
            with open(report_path, "rb") as f:
                report_bytes = f.read()
        finally:
            # Clean up temp file (we hold the content in memory) — also
            # on generate_report failure, which used to leak it.
            try:
                os.unlink(report_path)
            except OSError:
                pass
    except _ERRORS as error:
        print(f"model-clinic: error: {error}", file=sys.stderr)
        sys.exit(1)

    # Inject a small banner at top of page noting it is the live dashboard
    report_bytes = _inject_banner(report_bytes)

    _SingleFileHandler.report_bytes = report_bytes

    # Find a free port if the requested one is busy
    server = None
    port = args.port
    for attempt in range(5):
        if port > 65535:
            break
        try:
            server = HTTPServer(("127.0.0.1", port), _SingleFileHandler)
            break
        except (OSError, OverflowError):
            port += 1
    if server is None:
        print(f"Could not bind to port {args.port} or nearby ports.", file=sys.stderr)
        sys.exit(1)
    # Report the port actually bound (matters for --port 0 and busy-port
    # increments; previously the URL kept pointing at the requested port).
    port = server.server_address[1]

    url = f"http://localhost:{port}"
    print(f"\nDashboard running at {url}  (Ctrl+C to stop)\n")
    print(f"  Health: {getattr(health, 'overall', '?')}/100  Grade: {getattr(health, 'grade', '?')}")
    print(f"  Findings: {len(findings)}  |  {getattr(meta, 'num_params', 0):,} params\n")

    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
