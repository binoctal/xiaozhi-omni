"""ScreenChannel: OCR perception from the rendered chat window (ADR 0002 S2).

The fallback eye, used when the db path is unavailable (keys rotated, shard
error). It owns the frame hash — "has the picture changed" — and the fuzzy
seen-set that keeps a rescrolled bubble from becoming two mentions. Wheel to
the bottom and re-read: no pill detection (its text format varies between
builds and messages themselves can sit in the pill band once scrolled), no
clicks (cannot open cards or menus).
"""
from __future__ import annotations

import hashlib
import logging
import time
from collections import deque

import numpy as np
from PIL import Image

from .. import chatparse, ocr
from ..chatparse import Message
from ..core.job import Job, parse_command

log = logging.getLogger(__name__)


def _frame_hash(img: Image.Image) -> str:
    small = img.convert("L").resize((96, 64))
    return hashlib.md5(np.asarray(small).tobytes()).hexdigest()


class SeenSet:
    """Fuzzy de-duplication: OCR may read the same bubble slightly differently as it scrolls.
    Entries expire after `ttl` seconds so an identical text sent again later is still a new
    message, not a duplicate of one that merely stayed on screen."""

    def __init__(self, cap: int = 400, ttl: float = 900.0) -> None:
        self.items: deque[tuple[str, str, float]] = deque(maxlen=cap)
        self.ttl = ttl

    def add(self, m: Message, now: float | None = None) -> None:
        self.items.append((ocr.norm(m.sender), ocr.norm(m.text), now if now is not None else time.time()))

    def has(self, m: Message, now: float | None = None) -> bool:
        t_now = now if now is not None else time.time()
        s, t = ocr.norm(m.sender), ocr.norm(m.text)
        for s2, t2, ts in self.items:
            if t_now - ts > self.ttl:
                continue  # stale entry, the text may legitimately appear again
            if t == t2 and (s == s2 or ocr.similarity(s, s2) >= 0.6):
                return True
            if len(t) >= 6 and ocr.similarity(t, t2) >= 0.88 and (not s or not s2 or ocr.similarity(s, s2) >= 0.6):
                return True
        return False


class ScreenChannel:
    """Layer-1 perception: what the chat window currently shows. The seen-set
    and history bookkeeping it borrows from the composition root; the hash
    watermark it owns."""

    def __init__(self, ctx) -> None:
        self.ctx = ctx  # the Bot: its actuator, seen-set, histories, names, bus
        self.last_hash = ""

    def snapshot(self) -> tuple[Image.Image, object]:
        """One look at the screen: (frame, layout)."""
        b = self.ctx
        return b.act.snap(), b.act.layout()

    def fresh(self, frame: Image.Image, lay, force: bool = False) -> bool:
        """True when the watched region changed since the last read (or force):
        there is something new to parse."""
        h = _frame_hash(frame.crop(lay.watch_region))
        if h == self.last_hash and not force:
            return False
        self.last_hash = h
        return True

    def collect(self) -> list[Job]:
        """Scroll to the bottom, re-read the message region, mint Jobs."""
        b = self.ctx
        b.act.scroll_to_bottom()
        time.sleep(0.8)
        region = b.act.snap().crop(b.act.layout().messages)
        return self.jobs_from(chatparse.parse(region))

    def _pat_line(self, b, text: str, hand: str, jobs: list[Job]) -> None:
        """One pat-a-pat line the screen showed: context, and a word back
        when it landed on the bot."""
        group = b.active_group
        got = chatparse.pat_line(text)
        if got:  # the same line the db eye keeps: (who, 拍了拍 whom)
            target = got[1].strip().strip(chatparse.CHIRP_QUOTES)
            b.histories[group].append((got[0], f"拍了拍 {target}"))
        talker = b.talkers.get(group, "")
        names = b.db_channel._pat_names(talker) if talker else list(b.names or [])
        if chatparse.pat_on_us(text, names):
            log.info("pat(ocr) on us from %r in %r", hand, group)
            b.db_channel._pat_job(b, group, talker, hand, hand, time.time(), None, jobs)

    def invalidate(self) -> None:
        """Our own send changed the screen; the next round must re-read."""
        self.last_hash = ""

    def jobs_from(self, msgs: list[Message]) -> list[Job]:
        b = self.ctx
        jobs: list[Job] = []
        for m in msgs:
            if m.kind != "recv" or not m.text:
                continue
            if b.seen.has(m):
                continue
            b.seen.add(m)
            if "拍了拍" in m.text and not m.sender:
                # a pat-a-pat line: nobody's bubble, the gray line in the
                # middle. The db eye reads it as an appmsg row; this is the
                # same reading for when the db is blind. Only a line with
                # no sender is one — a person quoting a pat in a message
                # of their own has a name on it, and is not a pat.
                got = chatparse.pat_line(m.text)
                if got:
                    self._pat_line(b, m.text, got[0], jobs)
                    continue
            if m.clipped or not m.sender or chatparse.find_mention(m.text, b.names) is None:
                # plain chatter: context under the chat on screen — no db
                # check per message, only a mention is worth one
                b.histories[b.active_group].append((m.sender, m.text))
                continue
            kind, question = chatparse.ask_text(m.text, b.names)
            group, guessed = _which_group(b, m.sender, question)
            # the mention's context follows its real group too: a wrong-group
            # history is a wrong context handed to the model
            b.histories.setdefault(group, deque(maxlen=50)).append((m.sender, m.text))
            log.info("mention(ocr) from %r in %r%s kind=%s text=%r", m.sender, group,
                     " (guess)" if guessed else "", kind, question)
            b.bus.publish("mention", group=group, asker=m.sender, cmd=kind,
                              ask=question[:80], fallback=guessed)
            # box by keyword: 'audio' sits at the same positional slot since the
            # cover queue landed, and the old positional call silently put the
            # bubble box there (OCR-path latent bug, pre-dating S2b — fixed here)
            jobs.append(Job(m.sender or "", kind, question,
                            box=(m.x0, m.y0, m.x1, m.y1), group=group))
        return jobs


def _which_group(b, sender: str, question: str) -> tuple[str, bool]:
    """The group a screen-read mention really belongs to: ask the db which
    watched group saw this ask in the last two minutes (sender name first,
    the text as a looser second pass). The db is the truth; the OCR channel
    is its fallback, not the other way round. When the db cannot say —
    channel down, or the row not landed yet — fall back to active_group
    (the bot's own last open_chat) and say so: a guess must read as one
    (live 2026-12-16 10:45: a scrolled-back screen was attributed to a
    stale group and the reply landed in the wrong chat)."""
    reader = getattr(b, "reader", None)
    if reader is None:
        return b.active_group, True
    deadline = time.time() - 120
    text_hit = None
    try:
        for name, talker in b.talkers.items():
            for m in reader.since(talker, int(deadline), limit=30):
                if m.type != 1:
                    continue
                shown = b._sender_name(m.sender_username) if m.sender_username else ""
                if sender and shown and (shown == sender or sender in shown or shown in sender):
                    return name, False
                if text_hit is None and question and question[:20] in (m.content or ""):
                    text_hit = name
    except Exception as e:  # the db being down must not take the OCR path down
        log.warning("ocr group check failed (%s); falling back to a guess", e)
        return b.active_group, True
    if text_hit is not None:
        return text_hit, False
    return b.active_group, True
