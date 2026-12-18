"""Turn a screenshot of the chat history into structured messages.

Bubbles are found by colour (received / own), text by OCR, and the sender is the small
label directly above a received bubble. Mentions are matched fuzzily because OCR drops
emoji and confuses similar characters.
"""
from __future__ import annotations

import hashlib
import html
import re
from dataclasses import dataclass
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image

from .ocr import Line, norm, read, similarity
try:
    from .pictures import message_md5
except ImportError:  # private extra absent — a quoted image carries no md5
    def message_md5(_body: str) -> str:
        return ""

RECV = (238, 238, 240)
SELF = (157, 242, 159)

_CJK = re.compile(r"[　-鿿＀-￯]")


@dataclass(frozen=True)
class Message:
    kind: str  # "recv" | "self"
    sender: str
    text: str
    x0: int
    y0: int
    x1: int
    y1: int
    clipped: bool

    @property
    def key(self) -> str:
        raw = f"{self.kind}|{norm(self.sender)}|{norm(self.text)}"
        return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _boxes(arr: np.ndarray, color: tuple[int, int, int]) -> list[tuple[int, int, int, int]]:
    diff = np.abs(arr.astype(np.int16) - np.array(color, dtype=np.int16)).max(axis=2)
    mask = (diff <= 1).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w >= 24 and h >= 24:
            out.append((x, y, x + w, y + h))
    return out


def _reading_order(lines: list[Line]) -> list[Line]:
    """Sort by row first (centres within 8px share a row), then left to right."""
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda l: l.cy):
        if rows and abs(ln.cy - rows[-1][0].cy) <= 8:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return [ln for row in rows for ln in sorted(row, key=lambda l: l.x0)]


def _join(lines: list[Line]) -> str:
    parts: list[str] = []
    for ln in _reading_order(lines):
        if parts and not (_CJK.search(parts[-1][-1:]) or _CJK.search(ln.text[:1])):
            parts.append(" ")
        parts.append(ln.text)
    return "".join(parts)


def parse(region: Image.Image, lines: list[Line] | None = None) -> list[Message]:
    """`region` is the cropped chat-history area. Returns messages top to bottom."""
    arr = np.array(region.convert("RGB"))
    height = arr.shape[0]
    lines = read(region) if lines is None else lines

    bubbles: list[tuple[str, tuple[int, int, int, int]]] = []
    for kind, color in (("recv", RECV), ("self", SELF)):
        bubbles += [(kind, b) for b in _boxes(arr, color)]
    bubbles.sort(key=lambda kb: kb[1][1])

    def inside(ln: Line, b: tuple[int, int, int, int]) -> bool:
        return b[0] - 2 <= ln.cx <= b[2] + 2 and b[1] - 2 <= ln.cy <= b[3] + 2

    used: set[int] = set()
    messages: list[Message] = []
    for kind, b in bubbles:
        in_b = [(i, ln) for i, ln in enumerate(lines) if inside(ln, b)]
        used.update(i for i, _ in in_b)
        text = _join([ln for _, ln in in_b])
        messages.append(
            Message(kind, "", text, b[0], b[1], b[2], b[3], b[1] <= 1 or b[3] >= height - 1)
        )

    free = [ln for i, ln in enumerate(lines) if i not in used]
    resolved: list[Message] = []
    for m in messages:
        sender = "我" if m.kind == "self" else ""
        if m.kind == "recv":
            best, best_d = None, 1e9
            for ln in free:
                if m.y0 - 30 <= ln.cy <= m.y0 - 2 and m.x0 - 14 <= ln.x0 <= m.x0 + 32:
                    d = m.y0 - ln.cy
                    if d < best_d:
                        best, best_d = ln, d
            sender = best.text if best else ""
        resolved.append(Message(m.kind, sender, m.text, m.x0, m.y0, m.x1, m.y1, m.clipped))
    return resolved


# ---- mentions ------------------------------------------------------------
def find_mention(text: str, names: list[str], threshold: float = 0.7) -> tuple[int, int] | None:
    """Return (start, end) of an '@<one of names>' occurrence, fuzzy on the name part."""
    for at in (m.start() for m in re.finditer(r"[@＠]", text)):
        rest = text[at + 1 :]
        for name in names:
            n = len(name)
            best, best_end = 0.0, 0
            for ln in range(max(1, n - 2), n + 3):
                cand = rest[:ln]
                if not cand:
                    continue
                s = similarity(cand, name)
                if s > best or (s == best and ln > best_end and cand[-1:].isspace()):
                    # Extend a tie only over whitespace (the real-mention separator).
                    # norm() drops punctuation, so 'xiaozhi/' ties with 'xiaozhi' and
                    # used to swallow the '/' of a following /voice command.
                    best, best_end = s, ln
            if best >= threshold:
                return at, at + 1 + best_end
    return None


def addresses(text: str, names: list[str]) -> bool:
    """True when one of `names` is in `text`: the bot is talked to by name,
    without an @. Letters case-folded, punctuation-free, as norm() reads."""
    t = norm(text)
    return any(norm(n) and norm(n) in t for n in names)


# ---- replies that quote a message ------------------------------------------
# A reply to a message is not a text row (type 1): it is an app message (type
# 49) of kind 57 whose <title> holds what was said and whose <refermsg>
# holds the message replied to. Read with expressions, not a parser — one
# stray ampersand breaks a parser, as it does in a payment notice.
_APPMSG_KIND = re.compile(r"<appmsg\b.*?<type>\s*(\d+)\s*</type>", re.S)


class Quoted(NamedTuple):
    text: str  # what was said: the <title>
    kind: str = ""  # the quoted message's type: "1" a text, "3" a picture
    said: str = ""  # the quoted text, when it is one
    md5: str = ""  # the quoted picture, when it is one
    at: int = 0  # when the quoted message was sent
    by: str = ""  # who sent it (a wxid)
    url: str = ""  # the quoted link card's address, when it is one
    digest: str = ""  # a forwarded chat record's first lines, when it is one


def quoted(content: str) -> Quoted | None:
    """The reply in `content` when it quotes a message, else None. Only what
    the bot needs to answer is read out of it; the rest of the quoted
    message (its download keys above all) stays where it is."""
    content = content or ""
    kind = _APPMSG_KIND.search(content)
    if kind is None or kind.group(1) != "57":
        return None

    def field(name: str, whole: str = content) -> str:
        hit = re.search(rf"<{name}>(.*?)</{name}>", whole, re.S)
        if not hit:
            return ""
        return re.sub(r"^\s*<!\[CDATA\[(.*?)\]\]>\s*$", r"\1", hit.group(1), flags=re.S).strip()

    title = field("title")
    if not title:
        return None
    ref = re.search(r"<refermsg>(.*?)</refermsg>", content, re.S)
    ref = ref.group(1) if ref else ""
    body = html.unescape(field("content", ref))
    what = field("type", ref)
    url = ""
    digest = ""
    if what == "49":
        if (app := _APPMSG_KIND.search(body)) and app.group(1) == "19":
            # A forwarded chat record, even after WeChat gave its card an
            # mmsupport url of its own (live 2026-12-16 08:09: the same record
            # quoted with a url, read as a link, answered "没看到内容") — it is
            # still a record, so the digest is read, never the url. The des
            # text keeps a second escape layer (&#x20;, &#x0A;).
            digest = " ".join(html.unescape(field("des", body)).split())
        else:
            candidate = field("url", body)
            if candidate.lower().startswith(("http://", "https://")):
                url = candidate
    return Quoted(title, what, body if what == "1" else "", message_md5(body) if what == "3" else "",
                  int(field("createtime", ref) or 0), field("fromusr", ref), url, digest)


def link_card(content: str) -> tuple[str, str] | None:
    """The (title, url) a shared link card carries, else None. A card is an
    appmsg of kind 5 sent on its own: no refermsg, its <title> names the page
    and its <url> is the address. A reply that quotes a link is a reply —
    `quoted` reads it, with its own url field; this never touches those."""
    content = content or ""
    kind = _APPMSG_KIND.search(content)
    if kind is None or kind.group(1) != "5":
        return None
    if "<refermsg>" in content:
        return None

    def field(name: str) -> str:
        hit = re.search(rf"<{name}>(.*?)</{name}>", content, re.S)
        if not hit:
            return ""
        return re.sub(r"^\s*<!\[CDATA\[(.*?)\]\]>\s*$", r"\1", hit.group(1), flags=re.S).strip()

    url = field("url")
    if not url.lower().startswith(("http://", "https://")):
        return None
    return field("title"), url


# A forwarded chat record ("聊天记录") keeps every message it carries in its
# <recorditem> XML: texts in full, file and link names, bare markers for media
# whose bytes live on the CDN. The quote's refermsg only ever shows the record's
# first lines; the record's own db row has the rest (user, live 2026-12-15:
# "AI-RSI 中的引用，还是没有办法继续深入解析内容").
_RECORD_KINDS = {1: "文字", 2: "图片", 3: "视频", 4: "贴图", 5: "链接", 8: "文件",
                 17: "聊天记录", 19: "聊天记录"}


def _record_field(block: str, name: str) -> str:
    hit = re.search(rf"<{name}>(.*?)</{name}>", block, re.S)
    if not hit:
        return ""
    # the body was unescaped once to get here and that is all a record row
    # stores (verified live: texts carry real line breaks, no second layer —
    # unlike the des inside a refermsg, which keeps one)
    return hit.group(1).strip()


def _record_blocks(xml: str) -> list[str]:
    """Top-level <dataitem> blocks; a nested record's items stay inside the
    block of the item that forwarded it (a plain regex would cut them loose).
    """
    blocks, pos = [], 0
    while True:
        start = xml.find("<dataitem ", pos)
        if start < 0:
            return blocks
        depth, end = 0, -1
        for hit in re.finditer(r"<dataitem\b[^>]*>|</dataitem>", xml[start:]):
            depth += 1 if hit.group(0).startswith("<dataitem") else -1
            if depth == 0:
                end = start + hit.end()
                break
        if end < 0:  # malformed tail: keep what is there and stop
            return blocks + [xml[start:]]
        blocks.append(xml[start:end])
        pos = end


def _record_walk(xml: str):
    for block in _record_blocks(xml):
        dt = re.search(r"datatype=[\"'](\d+)[\"']", block)
        kind = _RECORD_KINDS.get(int(dt.group(1)) if dt else -1, "")
        if not kind:
            kind = f"类型{dt.group(1) if dt else '?'}"
        name, when = _record_field(block, "sourcename"), _record_field(block, "sourcetime")
        nested = re.search(r"<recordxml>(.*?)</recordxml>", block, re.S)
        if nested:
            # the forwarder's own name/time sit outside the nested record;
            # searching the whole block would hit the inner ones first
            shell = block[:nested.start()] + block[nested.end():]
            yield (_record_field(shell, "sourcename"), _record_field(shell, "sourcetime"),
                   "聊天记录", "")
            yield from _record_walk(nested.group(1))
        elif kind == "文字":
            yield (name, when, kind, _record_field(block, "datadesc"))
        elif kind in ("链接", "文件"):
            yield (name, when, kind, _record_field(block, "datatitle"))
        else:  # media: the record carries only its CDN reference
            yield (name, when, kind, "")


def record_items(content: str) -> list[tuple[str, str, str, str]]:
    """(name, when, kind, text) of every message a forwarded chat record
    carries, nested records flattened in order right after their forwarder."""
    hit = re.search(r"<recorditem>(.*?)</recorditem>", content or "", re.S)
    if not hit:
        return []
    return list(_record_walk(html.unescape(hit.group(1))))


def record_text(content: str, cap: int = 4000) -> str:
    """A chat record as one line per message for the model to read. Empty
    when the record carries nothing readable."""
    lines = [f"{name or '有人'}（{when}）："
             + (f"[{kind}] {text}" if kind in ("文件", "链接") and text else (text or f"[{kind}]"))
             for name, when, kind, text in record_items(content)]
    out = "\n".join(lines)
    if len(out) > cap:
        out = out[:cap] + "…（太长，后面截断了）"
    return out


def tip(content: str) -> tuple[str, str] | None:
    """A type-10000 system tip (a recall above all) as (actor, line), None
    when not one. A tip row carries no words of its own — the actor is
    quoted inside — so it becomes one history line, "actor: 撤回了一条消息",
    keeping the bot aware of recalls without answering them. Pats are NOT
    here: in 4.x a pat is a type-49 appmsg 62 row, see pat()."""
    content = (content or "").strip()
    hit = re.search(r"<content>(.*?)</content>", content, re.S)
    text = html.unescape(hit.group(1)).strip() if hit else content
    text = re.sub(r"^\s*<!\[CDATA\[(.*?)\]\]>\s*$", r"\1", text, flags=re.S)
    m = re.match(r'["“](.+?)["”]\s*(.*)', text, re.S)
    if not m:
        return None
    actor, rest = m.group(1).strip(), m.group(2).strip()
    return (actor, rest) if rest else None


CHIRP_QUOTES = '"“”'  # the quotes a pat line puts around a nick


def pat(content: str) -> tuple[str, str] | None:
    """A pat-a-pat row as (actor, line), None when not one. In 4.x a pat is
    a type-49 appmsg of kind 62 whose <title> is the whole display line —
    "A" 拍了拍 "B" when it is theirs; 我拍了拍 "me" when it is ours, "A" 拍了拍 "B" when it is theirs
    (live 2026-12-16 17:5x in '测试')."""
    got = _pat(content)
    if got is None:
        return None
    actor, target = got
    target = target.strip().strip(CHIRP_QUOTES)
    return (actor, f"拍了拍 {target}") if actor and target else None


def pat_on_us(content: str, names) -> str | None:
    """The actor of a pat row whose target is one of `names`; None when the
    row is no pat, ours, or pats someone else. The title names the target by
    what the group shows — the quoted nick — and may go on with the suffix
    the patted one set ("B" 说见一面吧在日落之前): the name ends at the
    closing quote. A name match is whole-word and case-blind, so a nick is
    never read as the bot by a partial hit. A db row and a line the screen
    eye read (no appmsg, just the words) are both accepted."""
    got = _pat(content)
    if got is None:
        got = None if "<appmsg" in (content or "") else pat_line(content)
    if got is None:
        return None
    actor, target = got
    if not actor or actor == "我" or not target:
        return None
    shown = {str(n).strip().casefold() for n in names if str(n).strip()}
    bare = target.strip().lstrip(CHIRP_QUOTES)
    candidates = [bare]
    if any(q in bare for q in CHIRP_QUOTES):  # a quoted nick: the name ends at its closing quote
        candidates.append(re.split(rf"[{CHIRP_QUOTES}]", bare, maxsplit=1)[0])
    elif " " in bare:  # an unquoted one: at the space before the suffix
        candidates.append(bare.split(None, 1)[0])
    for candidate in candidates:
        name = candidate.strip().casefold()
        if name in shown and (name == bare.strip().casefold() or " " not in name):
            return actor
    return None


def _pat(content: str) -> tuple[str, str] | None:
    """A pat-a-pat row as (actor, raw target), None when not one."""
    app = re.search(r"<appmsg.*?</appmsg>", content or "", re.S)
    if not app:
        return None
    whole = app.group(0)
    kind = re.search(r"<type>(\d+)</type>", whole)
    if not kind or kind.group(1) != "62":
        return None
    hit = re.search(r"<title>(.*?)</title>", whole, re.S)
    if not hit:
        return None
    return _pat_title(html.unescape(hit.group(1)).strip())


def _pat_title(text: str) -> tuple[str, str] | None:
    """One display line as (actor, raw target)."""
    m = re.match(r'(.+?)\s*拍了拍\s*(.+)', text, re.S)
    if not m:
        return None
    return (m.group(1).strip().strip(CHIRP_QUOTES), m.group(2).strip())


def pat_line(line: str) -> tuple[str, str] | None:
    """A pat-a-pat as the chat window shows it — the bare line, no appmsg
    around it — as (actor, raw target); None when it is not one. The screen
    eye's fallback for the db row channels/db.py reads."""
    if not line or "<" in line or ">" in line:
        return None  # markup is a row's business, not a displayed line's
    return _pat_title(" ".join(str(line).split()))


def strip_mention(text: str, names: list[str]) -> str:
    span = find_mention(text, names)
    if not span:
        return text.strip()
    return (text[: span[0]] + " " + text[span[1] :]).strip()


def other_mention(text: str) -> bool:
    """Whether an @-token to someone else survives in `text`: '@name' followed
    by WeChat's mention separator (U+2005) or a plain space."""
    return re.search(r"@\S+[\u2005 ]", text) is not None


def ask_text(text: str, names: list[str]) -> tuple[str, str]:
    """(kind, question) of a mention job. The self-@ and any slash command are
    stripped as ever — unless the message @'s someone else too: then the
    question is the raw text, because a stripped leading '@someone …' reads as
    addressed to that someone, and the model answers '你@的好像不是我' to a
    real @ (live 2026-12-16 10:08). The kind still comes from the stripped
    text, so slash commands survive either way."""
    from .core.job import parse_command

    stripped = strip_mention(text, names)
    kind, question = parse_command(stripped)
    if other_mention(stripped):
        question = text.strip()
        # a leading '@someone' hides the slash prefix from parse_command; look
        # past the other mentions for the kind, and keep 'text' when there is none
        bare = re.sub(r"^(?:@\S+[\u2005 ])+", "", stripped).strip()
        k2, _ = parse_command(bare)
        kind = k2 if k2 != "text" else kind
    return kind, question
