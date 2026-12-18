"""The browser fallback for scripted shell pages: wiring, gating, and the child.

No test reaches the network or a real site: DNS is faked, the child chromium
step is a stub, and the one live-browser test serves its page from localhost.
"""
from __future__ import annotations

import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from xiaozhi import links, render_page

GOOD_IP = "93.184.216.34"

# A scripted shell: no text at all until its own JavaScript runs.
SHELL_PAGE = (b"<html><head><title>shell</title></head><body>"
              b"<div id='app'></div>"
              b"<script>document.getElementById('app').textContent = '"
              + b"word " * 300 + b"'</script></body></html>")


def _good_dns(monkeypatch, extra=None):
    mapping = {"good.example": [GOOD_IP]}
    mapping.update(extra or {})

    def getaddrinfo(host, port, *args, **kwargs):
        ips = mapping.get(host)
        if ips is None:
            raise socket.gaierror("unknown test host")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in ips]

    monkeypatch.setattr(links.socket, "getaddrinfo", getaddrinfo)


def _shell_pull(monkeypatch):
    monkeypatch.setattr(links, "pull",
                        lambda *a, **k: (200, {"content-type": "text/html"}, SHELL_PAGE))


@pytest.fixture(autouse=True)
def _limits():
    links.configure({})
    yield
    links.configure({})


@pytest.fixture(autouse=True)
def _browser_still_hoped_for():
    render_page._launch_broken = False
    yield
    render_page._launch_broken = False


def test_a_shell_page_is_tried_again_in_a_browser(monkeypatch):
    _good_dns(monkeypatch)
    _shell_pull(monkeypatch)
    asked = []
    monkeypatch.setattr(render_page, "read",
                        lambda url, timeout=25.0: asked.append(url) or "标题\nword word word")
    assert links.read("http://good.example/shell") == "标题\nword word word"
    assert asked == ["http://good.example/shell"]


def test_a_page_the_plain_reader_lifts_never_wakes_a_browser(monkeypatch):
    _good_dns(monkeypatch)
    body = b"<html><body><article><p>" + b"readable text. " * 100 + b"</p></article></body></html>"
    monkeypatch.setattr(links, "pull",
                        lambda *a, **k: (200, {"content-type": "text/html"}, body))
    asked = []
    monkeypatch.setattr(render_page, "read", lambda url, timeout=25.0: asked.append(url) or None)
    assert links.read("http://good.example/plain")
    assert asked == []


def test_a_page_that_reads_as_only_its_title_is_tried_again(monkeypatch):
    _good_dns(monkeypatch)
    body = b"<html><head><title>only the title</title></head><body><div id='app'></div></body></html>"
    monkeypatch.setattr(links, "pull",
                        lambda *a, **k: (200, {"content-type": "text/html"}, body))
    asked = []
    monkeypatch.setattr(render_page, "read",
                        lambda url, timeout=25.0: asked.append(url) or "only the title\nword word word")
    assert links.read("http://good.example/shell") == "only the title\nword word word"
    assert asked == ["http://good.example/shell"]


def test_the_browser_is_not_tried_when_it_is_turned_off(monkeypatch):
    links.configure({"render_fallback": False})
    _good_dns(monkeypatch)
    _shell_pull(monkeypatch)
    asked = []
    monkeypatch.setattr(render_page, "read", lambda url, timeout=25.0: asked.append(url) or None)
    assert links.read("http://good.example/shell") == "shell"  # its bare title stands
    assert asked == []


def test_a_private_address_never_reaches_a_browser(monkeypatch):
    asked = []
    monkeypatch.setattr(render_page, "read", lambda url, timeout=25.0: asked.append(url) or None)
    assert links.read("http://127.0.0.1/secret") is None  # fails check before the browser
    assert asked == []


def test_an_unresolvable_page_never_reaches_a_browser(monkeypatch):
    def nowhere(host, port, *args, **kwargs):
        raise socket.gaierror("unknown test host")

    monkeypatch.setattr(links.socket, "getaddrinfo", nowhere)
    asked = []
    monkeypatch.setattr(render_page, "read", lambda url, timeout=25.0: asked.append(url) or None)
    assert links.read("http://inside.example/secret") is None
    assert asked == []


def test_the_browser_answer_is_cut_like_a_page(monkeypatch):
    _good_dns(monkeypatch)
    _shell_pull(monkeypatch)
    monkeypatch.setattr(render_page, "read", lambda url, timeout=25.0: "x" * 7000)
    assert len(links.read("http://good.example/shell")) == 6000


def test_read_runs_the_module_as_a_child_and_returns_its_printed_text(monkeypatch):
    seen = {}

    def run(argv, **kwargs):
        seen["argv"], seen["kwargs"] = argv, kwargs
        return subprocess.CompletedProcess(argv, 0, stdout="标题\nword " * 50, stderr="")

    monkeypatch.setattr(render_page.subprocess, "run", run)
    assert "word" in render_page.read("http://good.example/shell")
    assert seen["argv"][:3] == [sys.executable, "-m", "xiaozhi.render_page"]
    assert seen["argv"][3] == "http://good.example/shell"
    assert seen["kwargs"]["timeout"] == 25.0


def test_a_hung_child_is_a_page_not_read(monkeypatch):
    def run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 25.0)

    monkeypatch.setattr(render_page.subprocess, "run", run)
    assert render_page.read("http://good.example/shell") is None


def test_a_short_child_answer_is_passed_through(monkeypatch):
    monkeypatch.setattr(render_page.subprocess, "run",
                        lambda argv, **k: subprocess.CompletedProcess(argv, 0, stdout="短文", stderr=""))
    assert render_page.read("http://good.example/shell") == "短文"


def test_a_short_page_keeps_its_plain_text_when_the_browser_adds_nothing(monkeypatch):
    _good_dns(monkeypatch)
    body = b"<html><head><title>notice</title></head><body><p>meeting moved to 3pm</p></body></html>"
    monkeypatch.setattr(links, "pull",
                        lambda *a, **k: (200, {"content-type": "text/html"}, body))
    monkeypatch.setattr(render_page, "read", lambda url, timeout=25.0: None)
    assert "meeting moved" in links.read("http://good.example/notice")


def test_a_child_without_a_browser_turns_the_fallback_off(monkeypatch):
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 2, stdout="", stderr="")

    monkeypatch.setattr(render_page.subprocess, "run", run)
    assert render_page.read("http://good.example/a") is None
    assert render_page.read("http://good.example/b") is None  # never launches again
    assert len(calls) == 1


def test_the_child_declines_a_private_page_without_a_browser(tmp_path):
    src = str(Path(render_page.__file__).parent.parent)
    env = {"PYTHONPATH": src, "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    proc = subprocess.run(
        [sys.executable, "-m", "xiaozhi.render_page", "http://127.0.0.1/secret"],
        capture_output=True, text=True, timeout=60, cwd=str(tmp_path), env=env)
    assert proc.returncode != 0
    assert proc.stdout.strip() == ""


def _have_chromium() -> bool:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            executable = Path(p.chromium.executable_path)
        return executable.exists()
    except Exception:
        return False


@pytest.mark.skipif(not _have_chromium(), reason="no headless chromium on this machine")
def test_a_scripted_page_gives_up_its_words_to_the_browser(tmp_path):
    class _Shell(BaseHTTPRequestHandler):
        def do_GET(self):
            body = (b"<html><head><title>rendered shell</title></head><body>"
                    b"<div id='app'></div><script>document.getElementById('app')"
                    b".textContent = '" + b"spoken word. " * 100 + b"'</script></body></html>")
            self.send_response(200)
            self.send_header("content-type", "text/html")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Shell)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        text = render_page.render(f"http://127.0.0.1:{server.server_port}/shell")
    finally:
        server.shutdown()
    assert text is not None
    assert text.startswith("rendered shell\n")
    assert "spoken word." in text
