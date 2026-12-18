"""Live facts through a clean headless browser: a Bing search, rendered and
read (user directive 2026-12-14: the bot must actually look things up, not
invent them — and the lookup goes through an incognito browser against Bing,
not through any logged-in profile).

Same shape as render_page: the browser runs in a child process so a crash or
hang cannot take the bot down, one chromium at a time, and a browser that
cannot start switches the whole thing off until restart. Read-only: a results
page is fetched and read, nothing is clicked, no login is ever touched.
"""
from __future__ import annotations

import logging
import subprocess
import sys
import threading
import urllib.parse

from . import links  # noqa: F401  import side effect: PLAYWRIGHT_BROWSERS_PATH

log = logging.getLogger("websearch")

_lock = threading.Lock()  # one chromium at a time, shared job with render_page
_launch_broken = False    # set once the browser cannot start


def search(query: str, timeout: float = 30.0) -> str | None:
    """Bing results for `query` as text: up to six "title — snippet" lines,
    or None (busy, timed out, walled, browser missing). None is final for
    this query — the caller falls back, it never waits in line."""
    global _launch_broken
    if _launch_broken:
        return None
    if not _lock.acquire(blocking=False):
        log.info("a browser is already busy; search %r is skipped", query)
        return None
    try:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "xiaozhi.websearch", query],
                capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            log.info("browser search timed out for %r", query)
            return None
        except OSError as e:
            log.info("browser search could not start: %s", e)
            return None
        if proc.returncode == 2:
            _launch_broken = True
            log.info("headless chromium is unavailable; searches are off until restart")
            return None
        if proc.returncode != 0:
            # the child logs its own failures to stderr (captured, so normally
            # swallowed) — surface the tail so an empty result is explainable
            tail = (proc.stderr or "").strip().splitlines()[-1:] or ["(no detail)"]
            log.info("browser search for %r failed (exit %d): %s",
                     query, proc.returncode, tail[0][:160])
            return None
        return proc.stdout.strip() or None
    finally:
        _lock.release()


def render_results(query: str, goto_seconds: float = 12.0) -> str | None:
    """The browser step itself, in this process: Bing's organic results as
    "title — snippet" lines, then the first result's own page opened and its
    lead text appended (a weather snippet names a site, the page names the
    degrees). Bing's layout is read structurally (li.b_algo) so the nav and
    ad noise never reaches the model."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        raise ImportError("playwright is not installed") from e
    url = "https://www.bing.com/search?q=" + urllib.parse.quote_plus(query) + "&mkt=zh-CN"
    lines: list[str] = []
    first_href = ""
    # A vanilla Chrome UA: Bing sometimes serves headless-Chrome a stub with no
    # organic results at all (observed live 2026-12-14 — one run six results,
    # the next zero for the same query).
    ua = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                page = browser.new_context(user_agent=ua).new_page()
                page.goto(url, timeout=goto_seconds * 1000, wait_until="domcontentloaded")
                page.wait_for_timeout(1200)  # let the results settle
                for item in page.locator("li.b_algo").all()[:6]:
                    title = item.locator("h2").first.inner_text().strip()
                    snippet = " ".join(item.locator(".b_caption p").all()
                                       [0].inner_text().split()) if item.locator(
                                       ".b_caption p").count() else ""
                    if title:
                        lines.append(f"{title} — {snippet}".rstrip(" —"))
                    if not first_href:
                        link = item.locator("h2 a").first
                        if link.count():
                            first_href = link.get_attribute("href") or ""
                # Follow the first hit for the facts a snippet never carries.
                from xiaozhi import links
                if first_href and links.check(first_href) is not None:
                    page.goto(first_href, timeout=goto_seconds * 1000,
                              wait_until="domcontentloaded")
                    page.wait_for_timeout(1200)
                    body = " ".join(page.inner_text("body").split())
                    if len(body) > 200:
                        lines.append("【第一条结果的页面】" + body[:1500])
            finally:
                browser.close()
    except Exception as e:
        if "playwright install" in str(e) or "Executable doesn't exist" in str(e):
            raise ImportError(str(e)) from e
        log.info("browser search failed for %r: %s", query, e)
        return None
    if len("\n".join(lines)) <= 80:
        # why empty: zero organic results, or snippets too short to be worth
        # answering from — the child's stderr carries this to the parent log
        log.info("bing gave %d usable lines for %r", len(lines), query)
        return None
    return "\n".join(lines)


def main() -> int:
    """The child: print the results, exit 0 found / 1 not / 2 no browser."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    if len(sys.argv) != 2 or not sys.argv[1]:
        print("usage: python -m xiaozhi.websearch <query>", file=sys.stderr)
        return 1
    try:
        out = render_results(sys.argv[1])
    except ImportError:
        return 2
    if out is None:
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
