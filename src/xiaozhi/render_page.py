"""Headless-browser fallback for pages the plain reader cannot lift.

A scripted page hands the plain reader an empty shell — an ``<div id="app">``
whose words only exist after its own JavaScript runs — so the words are tried
for once more in a headless chromium. It is read-only like the plain reader:
no clicks, no scrolling, no logins. It gains nothing against a site that
walls itself off (zhihu and reddit both keep a fresh browser out exactly as
they keep curl out, verified 2026-12-14); it only lifts pages that are open
but scripted.

The browser runs in a child process, as the cover render does: a crash or a
hang there cannot take the bot down, and the child dies with the same
deadline the bot waits on.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import threading

from . import links  # noqa: F401  import side effect: PLAYWRIGHT_BROWSERS_PATH

log = logging.getLogger("render_page")

# A real article is paragraphs; a wall's refusal is a line or two. A rendered
# page under this counts as not read (live 2026-12-14: zhihu's block notice is
# 118 characters of JSON, reddit's is 222).
MIN_CHARS = 200

_lock = threading.Lock()  # one chromium at a time; a crowd of links must not
_launch_broken = False    # set once the browser cannot start (not installed);


def read(url: str, timeout: float = 25.0) -> str | None:
    """The page's text rendered in a child headless chromium, or None.

    Returns None without ever launching when the browser is known missing or
    another render is already running — a queued second page would only hold
    the bot's reply hostage.
    """
    global _launch_broken
    if _launch_broken:
        return None
    if not _lock.acquire(blocking=False):
        log.info("a render is already running; %r is not retried in a browser", url)
        return None
    try:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "xiaozhi.render_page", url],
                capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            log.info("browser render timed out for %r", url)
            return None
        except OSError as e:
            log.info("browser render could not start: %s", e)
            return None
        if proc.returncode == 2:  # the child could not launch a browser at all
            _launch_broken = True
            log.info("headless chromium is unavailable; renders are off until restart")
            return None
        return proc.stdout.strip() or None
    finally:
        _lock.release()


def render(url: str, goto_seconds: float = 15.0) -> str | None:
    """Load `url` in a headless chromium and return "title\\ntext", or None.

    This is the browser step itself, in this process; the child runs it after
    its own address check. Any failure is None — a page that cannot render is
    a page the bot says it cannot open, never an exception in the bot.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        raise ImportError("playwright is not installed") from e
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_page()
                page.goto(url, timeout=goto_seconds * 1000, wait_until="domcontentloaded")
                page.wait_for_timeout(1500)  # let the page's own scripts speak
                title = page.title()
                body = page.inner_text("body")
            finally:
                browser.close()
    except Exception as e:
        if "playwright install" in str(e) or "Executable doesn't exist" in str(e):
            raise ImportError(str(e)) from e  # the browser is missing, not the page
        log.info("browser render failed for %r: %s", url, e)  # any other trouble
        return None                                              # is one unreadable page
    text = " ".join(body.split())
    if len(text) < MIN_CHARS:
        return None
    return ((title.strip() + "\n") if title.strip() else "") + text


def main() -> int:
    """The child: print the rendered text, exit 0 read / 1 not / 2 no browser."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    if len(sys.argv) != 2 or not sys.argv[1]:
        print("usage: python -m xiaozhi.render_page <url>", file=sys.stderr)
        return 1
    url = sys.argv[1]
    from xiaozhi import links
    if links.check(url) is None:  # the same gate every plain hop passes
        log.info("browser refused a private or unresolvable page: %r", url)
        return 1
    try:
        text = render(url)
    except ImportError:
        return 2
    if text is None:
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
