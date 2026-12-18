"""Read-only fetching of web pages shared in the chat.

The network connection is pinned to the address checked just before it, so a
host cannot pass the check with one address and then connect to another.

Cookies set along the way are kept for the rest of the hops: a shared doc
that lets guests read (feishu, live 2026-12-14) bounces between itself and
its login page until the guest cookie it hands out comes back with the next
ask, and without it the page read as "打不开" although its whole text sits
in the served HTML. Nothing is persisted and nothing is sent anywhere the
setting site did not name.
"""
from __future__ import annotations

import http.client
import ipaddress
import logging
import os
import re
import socket
import ssl
import time
import urllib.parse
from html.parser import HTMLParser
from pathlib import Path

log = logging.getLogger("links")

# The bot runs with HOME pointed at its bot-home (WeChat paths), which hides
# the user cache playwright installs its chromium into — every render/search
# child then reports 'chromium unavailable' until the bot restarts, forever
# (live 2026-12-17: a quoted page got 打不开 all morning on a healthy box).
# Importing this module points playwright back at the real cache; the env
# var flows to the render_page/websearch children through inheritance.
if not (Path.home() / ".cache" / "ms-playwright").exists():
    # running under an overridden HOME; if the real cache location is
    # known, point playwright (and every render/search child) at it
    _real = os.environ.get("XIAOZHI_PLAYWRIGHT_CACHE")
    if _real:
        os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", _real)

_DEFAULTS = {
    "timeout_seconds": 10.0,
    "max_bytes": 2_000_000,
    "max_chars": 6000,
    # A shared doc's guest flow is five hops deep (feishu, live 2026-12-14);
    # without its cookies the same chain is a loop, and the total-time
    # deadline below is what bounds that, not this count.
    "max_redirects": 8,
    "total_seconds": 20.0,  # every hop together; the bot's loop waits on this
    # The browser fallback for scripted shell pages: one child chromium at a
    # time, and only after the plain read came back with nothing.
    "render_fallback": True,
    "render_seconds": 25.0,
}
_CONFIG = dict(_DEFAULTS)

USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")
_PAGE_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
ACCEPT = "text/html, application/xhtml+xml, text/plain;q=0.9"  # what is read, and no more


def configure(section: dict | None) -> None:
    """Refresh the numeric limits from config; missing keys use the defaults."""
    _CONFIG.update(_DEFAULTS)
    for key in _DEFAULTS:
        if section and key in section:
            _CONFIG[key] = section[key]


_URL = re.compile(r"https?://[^\s<>\"'“”‘’，。；：！？、）】》」』］｝＞]+", re.IGNORECASE)
_TRAILING = ")]}>）】》」』］｝＞，。；：！？、"
_MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\(\s*(https?://[^\s)]+)\s*\)", re.IGNORECASE)
# A raw (un-percent-encoded) non-ASCII run glued straight after a URL is the
# sender's sentence, not the address (live case 2026-12-14 19:56:
# "看一下https://api-docs.deepseek.com/zh-cn/updates/我一会给你换新脑子" fetched a
# 404 because 我一会给你换新脑子 rode along in the path). Real shared links carry
# their unicode percent-encoded, so cutting at the first non-ASCII byte is safe.
_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def find_url(text: str) -> str:
    """The first http/https URL in `text`, without trailing punctuation or any
    non-ASCII text glued on without a space."""
    hit = _URL.search(text or "")
    if not hit:
        return ""
    url = _NON_ASCII.split(hit.group(0), 1)[0]
    return url.rstrip(_TRAILING)


def _host_addresses(host: str, port: int) -> list[str]:
    try:
        return [str(ipaddress.ip_address(host))]
    except ValueError:
        pass
    try:
        ascii_host = host.encode("idna").decode("ascii")
        infos = socket.getaddrinfo(ascii_host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return []
    out: list[str] = []
    for info in infos:
        address = str(info[4][0])
        if address not in out:
            out.append(address)
    return out


def check(url: str) -> tuple[str, str, int, str] | None:
    """Validate `url` and resolve it. Returns (host, IP, port, path+query).

    Every resolved address must be globally routable; one loopback, private,
    link-local, reserved or otherwise non-global address rejects the URL.
    """
    try:
        split = urllib.parse.urlsplit(url)
        scheme = split.scheme.lower()
        if scheme not in ("http", "https"):
            return None
        if split.username is not None or split.password is not None:
            return None
        host = split.hostname
        if not host:
            return None
        port = split.port if split.port is not None else (443 if scheme == "https" else 80)
    except (ValueError, UnicodeError):
        return None

    addresses = _host_addresses(host, port)
    if not addresses:
        return None
    try:
        ips = [ipaddress.ip_address(a) for a in addresses]
    except ValueError:
        return None
    if any(not ip.is_global for ip in ips):
        return None

    safe_path = urllib.parse.quote(split.path or "/", safe="/%:@!$&'()*+,;=-._~")
    safe_query = urllib.parse.quote(split.query, safe="/?%:@!$&'()*+,;=-._~")
    target = safe_path + (("?" + safe_query) if split.query else "")
    return host, addresses[0], port, target


class _FixedConnection(http.client.HTTPConnection):
    """HTTPConnection whose socket goes to a checked IP, not a fresh lookup."""

    def __init__(self, host: str, fixed_ip: str, port: int, timeout: float, use_tls: bool) -> None:
        header_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
        super().__init__(header_host, port=port, timeout=timeout)
        self.real_host = host
        self.fixed_ip = fixed_ip
        self.use_tls = use_tls

    def connect(self) -> None:
        self.sock = socket.create_connection((self.fixed_ip, self.port), self.timeout)
        if self.use_tls:
            context = ssl.create_default_context()
            self.sock = context.wrap_socket(self.sock, server_hostname=self.real_host)


def pull(host: str, ip: str, port: int, target: str, use_tls: bool, timeout: float,
         max_bytes: int, method: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    """The one network step, isolated so tests can replace it."""
    conn = _FixedConnection(host, ip, port, timeout, use_tls)
    try:
        conn.putrequest(method, target, skip_accept_encoding=True)
        for name, value in headers.items():
            conn.putheader(name, value)
        conn.endheaders()
        response = conn.getresponse()
        heads: dict[str, object] = {}
        for name, value in response.getheaders():
            key = name.lower()
            if key == "set-cookie":  # the one header allowed to repeat
                if key not in heads:
                    heads[key] = []
                heads[key].append(value)
            elif key not in heads:
                heads[key] = value
        return response.status, heads, response.read(max_bytes)
    finally:
        conn.close()


_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([a-zA-Z0-9_.:\-]+)""", re.IGNORECASE)


def _charset(content_type: str, body: bytes = b"") -> str:
    """What the page is written in: the response header first, then what the
    page says of itself (older Chinese sites name gbk only there), then utf-8."""
    hit = re.search(r"(?:^|;)\s*charset=([^;\s]+)", content_type, re.IGNORECASE)
    if hit:
        return hit.group(1).strip('"') or "utf-8"
    meta = _META_CHARSET.search(body[:2048])
    if meta:
        name = meta.group(1).decode("ascii")
        try:
            "".encode(name)
        except LookupError:
            log.info("unknown charset in the page: %s", name)
        else:
            # a page that says gb2312 usually holds a few GBK characters: read it with the wider set
            return {"gb2312": "gb18030", "gbk": "gb18030"}.get(name.lower(), name)
    return "utf-8"


def _keep_cookies(jar: dict[str, list[tuple[str, str]]], host: str,
                  values) -> None:
    """Hold the cookies one hop set, under the site that may have them: the
    setter itself, or the parent domain it named. A site cannot plant a
    cookie for anywhere else, and nothing outlives this one read."""
    for value in values[:20]:
        first, _, attrs = value.partition(";")
        name, _, val = first.strip().partition("=")
        if not name or len(name) + len(val) > 1000:
            continue
        domain = host
        for attr in attrs.split(";"):
            k, _, v = attr.strip().partition("=")
            if k.lower() == "domain" and v:
                d = v.strip().lstrip(".").lower()
                if host != d and not host.endswith("." + d):
                    domain = ""  # naming a site it is not: the cookie is ignored
                else:
                    domain = d
                break
        if not domain:
            continue
        bucket = jar.setdefault(domain, [])
        bucket[:] = [(n, w) for n, w in bucket if n != name]  # a new value replaces
        bucket.append((name, val))
        if len(bucket) > 30:
            del bucket[0]


def _cookie_header(jar: dict[str, list[tuple[str, str]]], host: str) -> str:
    """The cookies `host` may see: those it set and those its parent domain
    set for it. Cut at a size no server would call a request."""
    pairs = [(n, v) for domain, bucket in jar.items() for n, v in bucket
             if host == domain or host.endswith("." + domain)]
    return "; ".join(f"{n}={v}" for n, v in pairs)[:4000]


def read(url: str) -> str | None:
    """Fetch one web page read-only and return its extracted text, or None.

    A page whose words only exist after its scripts run comes back as a bare
    title or nothing at all; such a thin read is tried once more in a headless
    browser child (read-only, same address gate). A short page that is really
    all there — a two-line notice — keeps its short plain text when the
    browser adds nothing.
    """
    text = _read_plain(url)
    if text and len(text) >= _THIN_PAGE:
        return text
    rendered = _read_rendered(url)
    return rendered if rendered else text


# Below this a plain read smells like a script shell: a title and no words
# (live 2026-12-14: a scripted page's whole readable text was its title).
_THIN_PAGE = 120


def _read_rendered(url: str) -> str | None:
    """The browser fallback: off, gated, or one child chromium read.

    What the child prints is taken as it stands; whether a rendered answer
    beats the plain one is `read`'s call, not the child's."""
    if not _CONFIG["render_fallback"] or not url:
        return None
    if check(url) is None:  # the same gate every plain hop passes
        return None
    from xiaozhi import render_page
    rendered = render_page.read(url, float(_CONFIG["render_seconds"]))
    if not rendered:
        return None
    return rendered.strip()[:int(_CONFIG["max_chars"])]


def _read_plain(url: str) -> str | None:
    """The plain fetch: pins, hops, cookies, extraction — no browser."""
    timeout = float(_CONFIG["timeout_seconds"])
    max_bytes = int(_CONFIG["max_bytes"])
    max_redirects = int(_CONFIG["max_redirects"])
    deadline = time.monotonic() + float(_CONFIG["total_seconds"])
    current = url
    redirects = 0
    jar: dict[str, list[tuple[str, str]]] = {}
    while True:
        checked = check(current)
        if checked is None:
            return None
        host, ip, port, target = checked
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        headers = {"User-Agent": USER_AGENT, "Accept": ACCEPT}
        if cookie := _cookie_header(jar, host):
            headers["Cookie"] = cookie
        use_tls = urllib.parse.urlsplit(current).scheme.lower() == "https"
        try:
            status, response_headers, body = pull(
                host, ip, port, target, use_tls, min(timeout, left), max_bytes, "GET", headers)
        except Exception as e:
            log.info("page fetch failed for %s: %s", host, e)
            return None
        set_cookies = response_headers.get("set-cookie", [])
        if isinstance(set_cookies, list):
            _keep_cookies(jar, host, set_cookies)

        if status in (301, 302, 303, 307, 308):
            if redirects >= max_redirects:
                return None
            location = response_headers.get("location", "")
            if not location:
                return None
            redirects += 1
            current = urllib.parse.urljoin(current, location)
            continue
        if status != 200:
            return None

        content_type = response_headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type not in _PAGE_TYPES:
            return None
        try:
            text = body.decode(_charset(content_type, body), errors="replace")
        except LookupError:
            text = body.decode("utf-8", errors="replace")
        if media_type == "text/plain":
            return " ".join(text.split())[:int(_CONFIG["max_chars"])]
        return extract(text)


class _TextParser(HTMLParser):
    SKIP = {"script", "style", "noscript"}
    BREAK = {"address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt",
             "figcaption", "figure", "footer", "h1", "h2", "h3", "h4", "h5", "h6",
             "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section", "table", "tr", "ul"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.body_depth = 0
        self.article_depth = 0
        self.p_depth = 0
        self.in_title = False
        self.title_parts: list[str] = []
        self.article_parts: list[str] = []
        self.p_parts: list[str] = []
        self.body_parts: list[str] = []
        self.all_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self.SKIP:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "body":
            self.body_depth += 1
        elif tag == "title":
            self.in_title = True
        elif tag in ("article", "main"):
            self.article_depth += 1
        elif tag == "p":
            self.p_depth += 1
        if tag in self.BREAK:
            self._piece(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self.skip_depth:
            self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag in self.BREAK:
            self._piece(" ")
        if tag == "body" and self.body_depth:
            self.body_depth -= 1
        elif tag == "title":
            self.in_title = False
        elif tag in ("article", "main") and self.article_depth:
            self.article_depth -= 1
        elif tag == "p" and self.p_depth:
            self.p_depth -= 1

    def _piece(self, text: str) -> None:
        if self.in_title:
            self.title_parts.append(text)
            return
        self.all_parts.append(text)
        if self.body_depth:
            self.body_parts.append(text)
        if self.article_depth:
            self.article_parts.append(text)
        if self.p_depth:
            self.p_parts.append(text)

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        self._piece(data)


def _clean(parts: list[str] | str) -> str:
    text = parts if isinstance(parts, str) else "".join(parts)
    return " ".join(text.split())


def extract(html_text: str) -> str:
    """The page title plus its article/main text, paragraphs, or body text."""
    parser = _TextParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        pass  # HTMLParser is forgiving, but a page must never become a write or a crash
    title = _clean(parser.title_parts)
    article = _clean(parser.article_parts)
    paragraphs = _clean(parser.p_parts)
    body = _clean(parser.body_parts) or _clean(parser.all_parts)
    text = article or (paragraphs if len(paragraphs) >= 200 else body)
    out = ((title + "\n") if title else "") + text
    return out.strip()[:int(_CONFIG["max_chars"])]


def no_links(text: str) -> str:
    """Remove bare web URLs; keep the visible words of markdown links."""
    text = _MARKDOWN_LINK.sub(lambda m: m.group(1), text or "")
    text = _URL.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()
