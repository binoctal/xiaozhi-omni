"""Main loop: watch the target group, answer @mentions through the guard."""
from __future__ import annotations

import datetime as dt
import json
import logging
import random
import re
import time
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

from . import chatparse, cover, errands, links, notes, notify, ocr, watch
from .actuator import Actuator, ActuatorError, OpenChatError
from .audio import Audio, AudioError
from .brain import Brain, BrainError, Decision, QuotaError
from .chatparse import Message
from .coverqueue import CoverQueue
from .config import BOT_HOME, CHIME_STATE, Settings
from .core.bus import EventBus
from .core.egress import Egress
from .core.ledger import TaskBoard
from .core.state import StateStore
from .core.supervisor import FAILED, Supervisor
from .guard import Guard
from .plugins import REGISTRY
from .plugins import errands as errands_plugin  # noqa: F401  (tests monkeypatch its websearch)
from .plugins import notes as notes_plugin
from .plugins import sing as singing
from .screen import main_window
from .voiceinput import VoiceInput, VoiceInputError

# Private perception extras — kept in a private fork, not distributed with
# this repo. When absent the bot runs screen-only: every optional piece has a
# None guard, and the screen channel is always available.
try:
    from .dbreader import ChatMessage, MessageReader, revoked_notice_text
except ImportError:  # screen-only build
    ChatMessage = MessageReader = revoked_notice_text = None
try:
    from . import voicemsg
except ImportError:
    voicemsg = None
try:
    from .pictures import Pictures, message_md5
except ImportError:
    Pictures = None
    message_md5 = None
try:
    from .plugins import pictures as pictures_plugin
except ImportError:
    pictures_plugin = None
try:
    from .plugins.payments import allowed as payments_allowed
except ImportError:
    def payments_allowed(*_args, **_kwargs):
        return False

log = logging.getLogger("bot")

HELP = ("@我就能聊；/语音 问题 → 语音回答；说 唱《歌名》或 来一首歌名 → 给你唱；"
        "/唱 主题 → 现编一小段")
STRONG_BREAKERS = (
    "安全验证", "账号存在风险", "账号存在安全风险", "异常登录", "暂时限制", "功能限制",
    "版本过低", "Scan to log in", "登录环境异常", "已被限制", "log out", "logging out",
)

# Send retry budget. An open_chat miss is probabilistic and cheap (no paste,
# no send), so it keeps three rounds. A failed paste or recording means the
# window is in a bad state: repeating the identical sequence proves nothing
# (live 2026-12-13 11:41: one mention went through 3 rounds x 3 pastes, every
# one failing the same way), so it stops after two, and sending then holds off
# so a backlog of mentions cannot queue up the same failures back to back.
# (Send-domain constants: owned by core/egress.py since S2, re-exported here
# for the callers and tests that still read them off bot.)
from .core.egress import OPEN_CHAT_TRIES, SEND_FAIL_COOLDOWN, SEND_TRIES  # noqa: E402,F401

# The Job currency (ADR 0002 S2): channels mint Jobs, the egress onion pays
# them out; bot.py re-exports so every existing caller keeps its import.
from .core.job import Job, parse_command, split_group_sender  # noqa: E402,F401

# Perception channels (ADR 0002 S2b): the db eye and the screen eye. bot.py
# keeps thin delegates for the tests and callers that still reach in.
try:  # the db eye is a private extra; this repo ships the screen eye only
    from .channels.db import DbChannel, NAMED_WITHIN, mention_of  # noqa: E402,F401
except ImportError:
    DbChannel = None
    NAMED_WITHIN = ()
    mention_of = None
from .channels.screen import ScreenChannel, SeenSet  # noqa: E402,F401


# The bot's own fixed lines about a song. What a person asks for is
# read by the model (Brain.decide), not by rules: every regex here was
# beaten by real asks on 2026-12-13 ("试一下唱 稻香" answered as chat).
# {song} is already written the way a person writes it (cover.shown):
# 艾辰的《错位时空》. The book-title marks go around the title alone, the
# singer stands outside them (2026-12-13: '《艾辰的错位时空》' was wrong).
# What the bot says of itself when asked who it is or what it can do. One
# fixed line, said by the platform (user call 2026-12-13: what people asked
# of another bot in the group was "who are you, what do you do"); the model
# only picks it, so nothing is made up and nothing backstage is named.
# `intro` in the config replaces it.
INTRO = "小智。会唱歌，想听哪首说歌名；能看图，发图问；平时也能聊；也能帮着查个资料、写段话。"
from .core.egress import SONG_AFTER_LINE  # noqa: E402,F401  # owned by the onion since S2
AUDIT_EVERY = 60.0    # the mention-audit sweep: one since() per group, cheap enough
AUDIT_WINDOW = 300.0  # how far back an unanswered @ can still be recovered (5 min:
                       # a late answer to banter reads as butting in, live 2026-12-14)
CHIME_TRY_EVERY = 30.0  # how often a chime candidate is looked for (the model call is rarer)
# Self-wake ladder for a failed generation: the fallback when a quota body
# names no reset moment (5/15/30 min). A 429 that does name one self-wakes
# straight to it (QuotaError.reset_at): live 2026-12-16 the window grew to
# 5h and the plain ladder burned all three tries inside it. The age cap
# below keeps a task-shaped @ (pat someone, look something up) waiting for
# even a long window, while banter-shaped asks are dropped by the model's
# own judgment, not by a timer.
GEN_RETRY_BACKOFF = (300.0, 900.0, 1800.0)
GEN_RETRY_MAX_AGE = 4 * 3600.0
# A pat's word back is worth retrying a failure for only while the pat is
# still fresh (channels/db.py PAT_ANSWER_WITHIN): hours later there is
# nothing left to answer.
PAT_RETRY_MAX_AGE = 600.0
# A reply that was committed to and cut short by a stop is answered again
# at the next start while the @ is still this fresh; past it the answer
# would be butting in, and the cut is written down as a lead instead.
CUT_REANSWER_WITHIN = 900.0
# How long after a commit one of OUR rows may land in the group and still
# be that reply: the mark is written right before the paste, and a text
# leaves within seconds. A row of ours inside this span means the line
# went out after all, and the cut is not one.
CUT_MINE_WITHIN = 120.0
# How long a stop may take: the reply being sent is finished first.
STOP_GRACE = 180.0


class Bot:
    # No payments list until one is configured (payments.allow): nobody is
    # then answered from the payment notices.
    pay_entries: list[str] = []
    pay_list: set[str] | None = None
    _pay_retry = 0.0

    def __init__(self, settings: Settings, live: bool = False) -> None:
        self.s = settings
        self.live = live
        self.rng = random.Random()
        self.act = Actuator(settings, self.rng)
        self.brain = Brain(settings)
        self.audio = Audio(settings)
        self.voice = VoiceInput(self.act, BOT_HOME / "tmp")
        self.guard = Guard(settings.section("limits"), settings.section("schedule"), settings.section("delay"), rng=self.rng)
        self.seen = SeenSet()  # OCR fuzzy de-dup; the screen channel reads it
        self.last_system_check = 0.0
        self.names = settings.self_names
        self._names_refreshed = 0.0  # last resolve of room display names into .names
        self._deep_speakers_cache: dict[str, tuple[float, frozenset[str]]] = {}
        self.intro = str(settings.raw.get("intro") or INTRO).strip() or INTRO
        links.configure(settings.section("links"))
        watch.configure(settings.section("watch"))
        # Talked to by name, not @-ed (user call 2026-12-13): a message with
        # one of these in it is read as maybe addressed to the bot. No names
        # configured = only an @ is answered, as before.
        named = settings.section("reply_when_named")
        self.named = ([str(n) for n in named.get("names", [])] if named.get("enabled", True) else [])
        # 2026-12-14 evening: name-only talk is NOT answered anymore — only a
        # real @ is. The flag (default off) keeps the old behavior reachable.
        self.answer_by_name = bool(named.get("answer", False))
        # ...and only while the words are fresh. Ten minutes (it was three):
        # a name-call the db eye missed for longer than that was never
        # answered by anything (live 2026-12-17 16:46: found 22 minutes
        # late, and could only be made up by hand).
        self.named_within = float(named.get("answer_within_seconds", NAMED_WITHIN))
        # Multi-group watching: every group gets its own talker, chat history
        # and seen-set, so contexts never bleed across groups and local_id
        # collisions between rooms stay distinct.
        self.groups: list[str] = settings.target_groups
        self.active_group: str = self.groups[0]  # chat currently on screen (OCR fallback)
        # Mentions skipped only by a TRANSIENT rate limit (min gap / cooldowns)
        # wait here and are retried every loop until they succeed or expire —
        # live incident 2026-12-12 20:17: an @ in 考拉的Ai树屋 hit 'min gap',
        # was marked seen and never answered, which reads as "the bot ignores
        # that group".
        # ADR 0002 S1: the cross-restart state — answered, the pending queue,
        # the audit trail, the heartbeat — is one StateStore now, not bot
        # attributes; the bus carries what happens to whoever listens (the
        # store's audit trail is the first subscriber).
        self.state = StateStore(BOT_HOME)
        self.board = TaskBoard(BOT_HOME)
        self._bus: EventBus | None = None
        # Covers made to order (a song the melody table does not have): queued
        # here, rendered by another process in the background, delivered when
        # the main loop has room. New songs wait for the operator's verdict
        # (covers.review_first) before any group hears them.
        cfg = settings.section("covers")
        self.covers_enabled = bool(cfg.get("enabled", True))
        root = Path(cover.TOOLCHAIN.work_root)
        self.covers = CoverQueue(
            root, review_first=bool(cfg.get("review_first", True)),
            max_pending=int(cfg.get("max_pending", 2)),
            ttl=float(cfg.get("deliver_within_seconds", 7200)))
        errand_cfg = settings.section("errands")
        self.errands = errands.Limiter(
            limit=int(errand_cfg.get("per_person", 2)),
            window=float(errand_cfg.get("window_seconds", 600)))
        if live:
            self.covers.start()
        # Who may hear what has come in on the 收款码 (user calls 2026-12-13:
        # only people on the list, and risk control above all — nothing is
        # clicked or screenshotted for this, it is read from the notices).
        # pay_list holds accounts, resolved from pay_entries once the contact
        # db is readable.
        pay = settings.section("payments")
        self.pay_entries = [str(x) for x in pay.get("allow", [])] if pay.get("enabled", False) else []
        self.talkers: dict[str, str] = {}  # group display name -> chatroom username
        notes_cfg = settings.section("notes")
        notes_dir = Path(str(notes_cfg.get("dir", "notes")))
        if not notes_dir.is_absolute():
            notes_dir = BOT_HOME / notes_dir
        self.notes = notes.Notes(
            notes_dir, [],
            per_person=int(notes_cfg.get("per_person", 5)),
            max_note_chars=int(notes_cfg.get("max_note_chars", 40)))
        self.notes_max_chars = int(notes_cfg.get("max_chars", 280))
        self.notes_transcript_messages = int(notes_cfg.get("transcript_messages", 300))
        self.histories: dict[str, deque[tuple[str, str]]] = {
            g: deque(maxlen=30) for g in self.groups
        }
        # Pictures sent lately, per group: (when, md5, sender username). Filled
        # by the db layer as picture messages arrive; what _look() picks from.
        self.pictures_seen: dict[str, deque[tuple[int, str, str]]] = {
            g: deque(maxlen=30) for g in self.groups
        }
        # The picture under discussion per (group, asker): (at, md5, sender,
        # when looked at). A bare follow-up "这个图片…" means this one for a
        # while, even past IMAGE_BEFORE (plugins/pictures look()).
        self.picture_threads: dict[tuple[str, str], tuple[float, str, str, float]] = {}
        self.pictures_store: Pictures | None = None
        # Layer-2 db perception (snapshot + decrypt); None until first use or
        # permanently None when keys are missing (OCR-only fallback mode).
        self.reader: MessageReader | None = None
        self.db_root: Path | None = None  # db_storage dir, set by _resolve_msg_files()
        self.db_seen: set[tuple[str, str, int]] = set()  # (talker, sender, local_id) handled
        self._name_cache: dict[str, str] = {}  # username -> remark/display name ('' if unknown)
        self._owner_cache: dict[str, str] = {}  # group -> owner display name ('' if unknown)
        self.db_seeded: set[str] = set()  # talkers whose pre-boot backlog is swallowed
        self._talker_retry = 0.0  # last attempt at re-resolving missing groups
        self._send_cool_until = 0.0  # sending holds off until then after repeated failures
        self._stop_requested = False  # SIGTERM/SIGINT: finish what is being sent, then exit
        self.voice_cache = None  # whisper's ear, kept across restarts (set in run())
        # @-mentions newer than this are answered, even across a restart: a
        # group bot that ignores a pending @ because it arrived before boot is
        # broken, not cautious (user call 2026-12-12: unanswered @s are a bug).
        # The flip side — a restart re-answering everything in the window —
        # is covered by self.answered: successfully-sent replies are logged
        # to disk and never repeated (live 2026-12-12: one 你是谁啊 got three
        # answers across three restarts).
        backlog = float(settings.raw.get("db_backlog_seconds", 0))
        self._db_started = time.time() - backlog
        self._last_db_warn = 0.0
        # Mention audit (the second net under the db layer): mentions already
        # recovered once are never recovered again (state.audited), whatever
        # happens to them afterwards — a retry loop re-fishing an expired job
        # out of pending would answer one @ twice.
        self._last_audit = 0.0
        # Unprompted chime-in (ADR 0004 Q5): one or two lines into a *very*
        # hot discussion, once or twice a week at most, no @. Paced globally
        # and per group; the pace lives on disk — every restart used to zero
        # it and a busy evening of restarts chimed far more than "once in a
        # while" (user call 2026-12-14 19:59: two lines in ten minutes after
        # two restarts, on the old minute-level pace since retired).
        self._chime_last, self._chime_group_last = self._load_chime()
        self._chime_try = 0.0
        # Post-send self-review (user directive 2026-12-14 evening): texts we
        # sent, waiting to be reflected on; an unfit one is recalled within a
        # minute of sending. Voice and file sends carry no text to match a
        # bubble to and are not tracked here.
        self._sent: deque[dict] = deque(maxlen=50)

    # -- the state seam (ADR 0002 S1) ---------------------------------------
    # answered / pending / audited live in the StateStore (created in
    # __init__); these keep the old attribute names alive while the
    # strangler migration moves the callers over. A bot built without
    # __init__ (tests) gets a memory-only store, so nothing real is ever
    # written by accident.
    @property
    def state(self) -> StateStore:
        st = getattr(self, "_state", None)
        if st is None:
            st = self._state = StateStore()
        return st

    @state.setter
    def state(self, store: StateStore) -> None:
        self._state = store

    @property
    def board(self) -> "TaskBoard":
        led = getattr(self, "_board", None)
        if led is None:
            led = self._board = TaskBoard()  # memory-only, same guard as state
        return led

    @board.setter
    def board(self, led: "TaskBoard") -> None:
        self._board = led

    @property
    def bus(self) -> EventBus:
        b = getattr(self, "_bus", None)
        if b is None:
            b = self._bus = EventBus()
            b.subscribe("", self.state.hear)  # what is published is audited
            b.subscribe("", self.board.hear)  # ...and lands on the task board
        return b

    @property
    def egress(self) -> Egress:
        # the one way out (ADR 0002 Q14): every send goes through the onion
        eg = getattr(self, "_egress", None)
        if eg is None:
            eg = self._egress = Egress(self)
        return eg

    @property
    def db_channel(self) -> DbChannel:
        # the db eye (ADR 0002 S2b): exact text from decrypted shards
        if DbChannel is None:
            return None
        ch = getattr(self, "_db_channel", None)
        if ch is None:
            ch = self._db_channel = DbChannel(self)
        return ch

    @property
    def screen_channel(self) -> ScreenChannel:
        # the screen eye (ADR 0002 S2b): OCR fallback when the db is blind
        ch = getattr(self, "_screen_channel", None)
        if ch is None:
            ch = self._screen_channel = ScreenChannel(self)
        return ch

    @property
    def supervisor(self) -> Supervisor:
        """The watcher (ADR 0002 S4/Q15): recurring steps run under it, so
        one crashing step logs and retries instead of killing the loop."""
        sup = getattr(self, "_supervisor", None)
        if sup is None:
            sup = self._supervisor = Supervisor(self._trip_step, self._alert)
        return sup

    def _trip_step(self, step: str, count: int) -> None:
        self.guard.trip(f"supervised step {step!r} failed {count} times in a row")

    @property
    def pending(self) -> deque:
        return self.state.pending

    @pending.setter
    def pending(self, q: deque) -> None:
        self.state.pending = q

    @property
    def answered(self) -> set:
        return self.state.answered

    @answered.setter
    def answered(self, keys: set) -> None:
        self.state.answered = keys

    @property
    def answered_path(self):
        return self.state.answered_path

    @answered_path.setter
    def answered_path(self, p) -> None:
        self.state.answered_path = p

    @property
    def audited(self) -> set:
        return self.state.audited

    @audited.setter
    def audited(self, keys: set) -> None:
        self.state.audited = keys

    @property
    def quieted(self) -> set:
        return self.state.quieted

    def _src_still_valid(self, src: tuple[str, str, int], at: int = 0) -> bool:
        """Re-check the mention before sending: a revoked (or deleted) message
        must not be answered. Revokes rewrite the row's type (or remove it),
        so 'still a message of its kind with content' is the validity test: a
        text, or an app message — a reply that quotes another message is one
        (type 49), and was dropped as revoked here on 2026-12-13 22:13, so
        even "the picture cannot be read" never reached the group. A db
        hiccup must not block the reply — errors count as valid.

        But the row's deletion is lazy: the revoked row can still look alive
        while a revokemsg notice — a new type-10000 row carrying a truncated
        preview of the revoked words — is already in (live 2026-12-15 15:58:
        a typo revoked 11s after sending was answered from its lingering
        row). So a passing row is checked against the notices too: a notice
        whose preview matches the row's words, at or after the row's time,
        means revoked.

        A mention that is no longer in the last 20 rows is NOT revoked just
        because of that: a backlog or audit replay answers an old @ by design,
        and a busy group scrolls it out of the tail in minutes (live case
        2026-12-14 18:57: an audit-recovered answer was dropped as 'revoked'
        eight minutes after the @). For an old src the row is looked up by
        its own timestamp instead; only 'new enough to still be in the tail,
        yet gone' means revoked."""
        talker, sender, local_id = src
        if self.reader is None:
            return True

        def _row_ok(m) -> bool:
            return bool(m.content) and (m.is_text or m.type == 49)

        def _revoked_notice_for(row, pool) -> bool:
            plain, _shown = split_group_sender(row.content)
            for m in pool:
                preview = revoked_notice_text(m)
                if preview is None or m.create_time < row.create_time - 2:
                    continue
                k = min(len(preview), 10)
                if preview[:k] in plain or plain[:k] in preview:
                    return True
            return False

        try:
            pool = list(self.reader.tail(talker, 20))
            row = next((m for m in pool
                        if m.sender_username == sender and m.local_id == local_id), None)
            if row is None and at and time.time() - at > 300:
                pool = pool + list(self.reader.since(talker, at - 60, 50))
                row = next((m for m in pool
                            if m.sender_username == sender and m.local_id == local_id), None)
            if row is None:
                return False
            return _row_ok(row) and not _revoked_notice_for(row, pool)
        except Exception:
            return True

    # ---- perception ------------------------------------------------------
    def _read(self, frame: Image.Image | None = None) -> list[Message]:
        frame = frame or self.act.snap()
        region = frame.crop(self.act.layout().messages)
        return chatparse.parse(region)

    # ---- layer-2: db perception (primary) ----------------------------------
    def _sender_name(self, username: str) -> str:
        """Best @-able name for a group member. WeChat's @-completion matches
        the name it DISPLAYS, and a remark (备注) overrides everything on
        screen — a member whose stored prefix equals the raw username may
        still carry a remark, so '@<username>' never highlighted while the
        screen bubble read the remark. Resolve via contact.db first; fall back to
        the message's stored prefix, then the raw username. Memoized: contact
        remarks change rarely and each miss costs a db snapshot."""
        if username not in self._name_cache:
            name = ""
            reader = self.reader or self._ensure_reader()
            if reader is not None:
                try:
                    name = reader.display_name(username)
                    if name == username:
                        name = ""  # nothing better than the raw id: let the stored prefix speak
                except Exception as e:  # stranger / shard error: prefix still works
                    log.debug("display_name(%r) failed: %s", username, e)
            self._name_cache[username] = name
        return self._name_cache[username]

    def _resolve_target(self, group: str, who: str) -> str | None:
        """Turn a call target into a name that can really be @-ed in `group`:
        a role said in words ('群主' is key information, not a person — user
        2026-12-15, after '@群主' went out as a fake ping to nobody) resolves
        through the chatroom owner; anything else must be a name the group
        has actually displayed (a recent speaker). None = no @: a made-up
        target is never typed as one."""
        if not who:
            return None
        wanted = who.strip()
        squeezed = wanted.replace(" ", "")
        # ourselves is not a call target: the bot's own room nick (小智姐姐…)
        # can surface as a "recent speaker" name, and @-ing it pings the bot
        # itself — the reply then echoes back as a fresh mention (live
        # 2026-12-16 18:31). Say the words, never type that @.
        mine = {n.replace(" ", "") for n in (getattr(self, "names", None) or [])}
        if squeezed in mine:
            log.info("call target %r is the bot itself; not @-ing ourselves", who)
            return None
        spoken = {s for s, _t in self.histories.get(group, []) if s}
        if any(squeezed == s.replace(" ", "") for s in spoken):
            return wanted
        # the in-memory window is short (backlog replays 2h, live keeps less);
        # a replayed '@… 拍一拍小美' can point at someone who spoke hours
        # before it. The db holds the same shown-names the screen displayed,
        # so one deeper look settles it before we call the target a stranger
        # (live 2026-12-16: 小美 spoke 18:36, the replayed @ landed 20:30 and
        # matched nobody). Cached per group; only misses ever pay the read.
        deep = self._deep_speakers(group)
        if any(squeezed == s.replace(" ", "") for s in deep):
            return wanted
        if "群主" in wanted:
            return self._group_owner(group) or None
        log.info("call target %r matches nobody who spoke in %r; not @-ing", who, group)
        return None

    def _deep_speakers(self, group: str) -> frozenset[str]:
        """Shown-names of the group's recent speakers, read from the message
        db (300 rows ≈ a day in an active room) — the wider view
        _resolve_target falls back to when the in-memory window is blind.
        ""-free, TTL 10min, empty on any db trouble (the miss stays honest)."""
        cached = getattr(self, "_deep_speakers_cache", {}).get(group)
        if cached and time.time() - cached[0] < 600:
            return cached[1]
        reader = self.reader
        talker = self.talkers.get(group) if getattr(self, "talkers", None) else None
        if reader is None or not talker:
            return frozenset()
        try:
            rows = reader.tail(talker, 300)
        except Exception as e:  # keys rotated / shard error: same as before the fix
            log.debug("deep speakers for %r unavailable (%s)", group, e)
            return frozenset()
        names = frozenset(filter(None, (split_group_sender(m.content)[1] for m in rows)))
        if not hasattr(self, "_deep_speakers_cache"):
            self._deep_speakers_cache = {}
        self._deep_speakers_cache[group] = (time.time(), names)
        return names

    def _ensure_reader(self) -> MessageReader | None:
        """Build the snapshot reader once and resolve every target group to its
        chatroom username. None means OCR-only mode this run; a reader built
        here can still fail per-round in _db_jobs (keys rotate on relogin) —
        that is when the per-round None fallback matters. Groups that fail to
        resolve (not yet in contact.db, renamed) are retried periodically."""
        if MessageReader is None:
            return None
        if self.reader is not None:
            if len(self.talkers) < len(self.groups) and time.time() - self._talker_retry > 60:
                self._resolve_talkers()
            if time.time() - getattr(self, "_names_refreshed", 0.0) > 600:
                self._refresh_self_names()
            return self.reader
        if self.db_root is None:
            return None
        try:
            self.reader = MessageReader(self.db_root)
            self._resolve_talkers()
            self._refresh_self_names()
        except Exception as e:
            self.reader = None
            self._db_warn("db perception unavailable (%s); OCR fallback only", e)
        return self.reader

    def _sync_notes(self) -> None:
        """Target-group talkers resolve only after contact.db can be read."""
        notes_plugin.sync(self)

    def _refresh_self_names(self) -> None:
        """Grow self.names with the 群昵称 the @ popup offers for us in every
        watched room (dbreader.room_display_name), keeping the configured
        self_names always in the set. A nick change must not go deaf between
        the change and the next config edit (seen live: right after a nick
        change, an @ by the new nick was silently unmatched — the same
        failure mode as an older incident). Old names in other people's
        cached contacts are NOT covered by this (the db only holds the current
        room name); those keep living in self_names by hand."""
        self._names_refreshed = time.time()
        reader = self.reader
        if reader is None:
            return
        base = list(self.names) if self.names else []
        grown = list(base)
        for group, talker in self.talkers.items():
            try:
                dn = reader.room_display_name(talker)
            except Exception:
                continue
            if dn and dn not in grown:
                grown.append(dn)
                log.info("self-names: room %r shows us as %r; now matched", group, dn)
        # only ever grows within a run; config names stay first (exact form wins)
        if len(grown) > len(base):
            self.names = grown

    def _resolve_talkers(self) -> None:
        assert self.reader is not None
        self._talker_retry = time.time()
        for group in self.groups:
            if group in self.talkers:
                continue
            try:
                self.talkers[group] = self.reader.find_talker(group)
                log.info("db perception ready: %r -> %s", group, self.talkers[group])
            except LookupError:
                log.warning("group %r not found in contact db; retrying", group)
        self._sync_notes()
        if not self.talkers:
            # Nothing resolvable: without a talker the db layer cannot read
            # anything, so behave exactly like a missing reader.
            self.reader = None

    def _db_warn(self, fmt: str, *args) -> None:
        if time.time() - self._last_db_warn > 60:
            self._last_db_warn = time.time()
            log.warning(fmt, *args)

    def _db_jobs(self) -> list[Job] | None:
        """Thin delegate: the db channel owns this perception since S2b."""
        if DbChannel is None:
            return None
        return self.db_channel.poll()

    def _mention_of(self, m) -> tuple[str, chatparse.Quoted | None, str]:
        """Thin delegate: one row's sayable text, shared with the audit sweep."""
        if mention_of is None:
            return "", None, ""
        return mention_of(m)

    def _audit_mentions(self) -> None:
        """Second net under the db layer: re-read the last AUDIT_WINDOW of
        every watched group and recover @-mentions that were seen but never
        answered. Whatever the leak — a nick missing from self_names that day
        (seen live: an @ aimed at a group member was swallowed silently, no
        log line at all), a fresh-round read that never ran — the audit trusts only
        what is provably unanswered: not in answered, not pending, not
        recovered once already."""
        now = time.time()
        if now - self._last_audit < AUDIT_EVERY:
            return
        self._last_audit = now
        reader = self._ensure_reader()
        if reader is None:
            return
        pending_srcs = {j.src for j in self.pending if j.src}
        for group, talker in sorted(self.talkers.items()):
            try:
                msgs = reader.since(talker, now - AUDIT_WINDOW, 200)
            except Exception as e:
                self._db_warn("audit tail failed (%s): %s", group, e)
                continue
            for m in reversed(msgs):  # oldest first, answers keep chat order
                if m.is_me or m.create_time <= self._db_started:
                    continue
                text, quote, shown = self._mention_of(m)
                if not text or (not m.at_me and chatparse.find_mention(text, self.names) is None):
                    continue  # at_me: the atuserlist named our wxid — identity
                    # over display name; see channels/db.py hear() for the twin
                key = (talker, m.sender_username, m.local_id)
                if key in self.answered or key in self.quieted \
                        or key in pending_srcs or key in self.audited:
                    continue
                self.audited.add(key)
                sender = self._sender_name(m.sender_username) or shown or m.sender_username
                log.info("audit: @ from %r in %r was never answered; recovering (age %.0fs)",
                         sender, group, now - m.create_time)
                kind, question = chatparse.ask_text(text, self.names)
                self.bus.publish("recovered", group=group, asker=sender, cmd=kind,
                                 src=list(key), age=round(now - m.create_time, 1),
                                 ask=question[:80])
                self.pending.append(Job(sender, kind, question, group=group, src=key,
                                        at=m.create_time, replayed=True,
                                        quoted=self._whats_quoted(quote) if quote else "",
                                        quoted_md5=quote.md5 if quote else "",
                                        quoted_at=float(quote.at) if quote else 0.0,
                                        quoted_url=quote.url if quote else "",
                                        quoted_digest=quote.digest if quote else ""))

    def _recover_cuts(self) -> list[Job]:
        """Startup reconcile of the write-ahead marks: a reply the last run
        committed to that never left is found here, and is either answered
        now or written down — never lost in silence again (live 2026-12-17
        17:04: a stop landed between the mark and the paste; the mark then
        kept every later replay off that @, and no log, board or audit line
        said a thing). It is answered again only when that is provably
        right: no line of ours landed between this mark and the room's next
        one, and the @ is still fresh. A line of ours that did land there
        means it went out after all (nothing owed, nothing lost). The rest
        stays marked and is published as a cut, which settles the mark as
        well — the next start does not ask twice. Losing one true @ still
        beats answering it twice (ADR 0002 Q13): where a line of ours came
        only after the next commit it is not answered again, only written
        down as unsure."""
        if self.reader is None:
            return []
        try:
            marks = self.state.unsent_marks()
        except Exception as e:  # a damaged file must not keep the bot from watching
            log.warning("unsent-answer check failed: %s", e)
            return []
        by_talker = {t: g for g, t in self.talkers.items()}
        jobs: list[Job] = []
        for mark in marks:
            talker, sender, local_id = mark["src"]
            key = (talker, sender, local_id)
            group, ts = by_talker.get(talker, ""), mark["ts"]
            if not group:
                continue  # a room no longer watched: not ours to answer
            until = float(mark.get("until", float("inf")))  # the room's next commit
            why, unsure = "", False
            row = None
            kind, question, asker = "text", "", self._sender_name(sender) or sender
            try:
                row = next((m for m in self.reader.since(talker, int(ts) - int(GEN_RETRY_MAX_AGE), 3000)
                            if m.local_id == local_id and m.sender_username == sender), None)
                ours = [m.create_time for m in self.reader.since(talker, int(ts) - 10, 200)
                        if m.is_me and ts - 5 <= m.create_time <= ts + CUT_MINE_WITHIN]
            except Exception as e:
                self._db_warn("unsent-answer check could not read (%s): %s", group, e)
                why = "could not check whether it left"
                ours = []
            if not why and any(t < until for t in ours):
                # Not cut: the answer left, and only its 'sent' line went
                # missing (live 2026-12-16 21:12). Nothing is owed — the
                # thread is done, the board stays clean.
                log.info("the reply to %r in %r went out after all: a line of ours landed "
                         "right after the commit (its 'sent' line never reached the audit)",
                         asker, group)
                self.bus.publish("cut", group=group, asker=asker, src=list(key), cmd="cut",
                                 left=True, age=round(time.time() - ts))
                continue
            if not why and ours:
                # Most likely never sent, not provably so (the line of ours
                # may be a slow answer of this very one): not answered again,
                # left on the board for a hand to judge.
                why = "the only line of ours after the commit came after the next one"
                unsure = True
            if not why and row is None:
                why = "its message is gone"
            elif not why and time.time() - row.create_time > CUT_REANSWER_WITHIN:
                why = f"too old to answer now ({time.time() - row.create_time:.0f}s)"
            if why:
                if unsure:
                    log.warning("a reply to %r in %r may not have been sent: %s "
                                "(not answered again; deploy/redo.sh answers it by hand)",
                                asker, group, why)
                else:
                    log.error("a reply to %r in %r was cut off before it was sent, and stays "
                              "unsent: %s (deploy/redo.sh answers it by hand)", asker, group, why)
                self.bus.publish("cut", group=group, asker=asker, src=list(key), cmd="cut",
                                 requeued=False, unsure=bool(unsure), why=why,
                                 age=round(time.time() - ts))
                continue
            # Ours to answer again: the mark is lifted in memory (the file is
            # append-only; the send writes a fresh one), and the backlog
            # replay and the audit leave it alone — this job is it.
            self.answered.discard(key)
            self.db_seen.add(key)
            self.audited.add(key)
            text, quote, shown = self._mention_of(row)
            kind, question = chatparse.ask_text(text, self.names)
            asker = self._sender_name(sender) or shown or sender
            log.warning("a reply to %r in %r was cut off before it was sent; answering it "
                        "now (age %.0fs)", asker, group, time.time() - row.create_time)
            self.bus.publish("cut", group=group, asker=asker, src=list(key), cmd=kind,
                             ask=question[:80], requeued=True, age=round(time.time() - ts))
            jobs.append(Job(asker, kind, question, group=group, src=key, at=row.create_time,
                            replayed=True,
                            quoted=self._whats_quoted(quote) if quote else "",
                            quoted_md5=quote.md5 if quote else "",
                            quoted_at=float(quote.at) if quote else 0.0,
                            quoted_url=quote.url if quote else "",
                            quoted_digest=quote.digest if quote else ""))
        return jobs

    def _load_chime(self) -> tuple[float, dict[str, float]]:
        """Chime cooldowns from disk, so a restart does not reset the pace.
        A missing or corrupt file simply starts a fresh pace (first boot)."""
        last = 0.0
        groups: dict[str, float] = {g: 0.0 for g in self.groups}
        try:
            d = json.loads(CHIME_STATE.read_text())
            last = max(0.0, float(d.get("last", 0.0)))
            for g, v in dict(d.get("groups", {})).items():
                if g in groups:
                    groups[g] = max(0.0, float(v))
        except (OSError, ValueError, TypeError):
            pass
        return last, groups

    def _save_chime(self) -> None:
        tmp = CHIME_STATE.with_name(CHIME_STATE.name + ".tmp")
        try:
            tmp.write_text(json.dumps(
                {"last": self._chime_last,
                 "groups": {g: self._chime_group_last.get(g, 0.0) for g in self.groups}}))
            tmp.replace(CHIME_STATE)
        except OSError as e:
            log.warning("chime state save failed: %s", e)

    def _maybe_chime(self) -> None:
        """The one unprompted exception (ADR 0004 Q5): a *very* hot discussion
        gets one or two lines, at most once or twice a week — days between
        tries, not the minutes the 2026-12-14 chime ran on before it was
        turned off for butting in far too often. Heat is measured, not felt:
        enough messages from enough people inside the window. No @, no
        question (the model may decline and stay quiet); quiet hours hold the
        whole loop, so they hold this too."""
        cfg = self.s.section("chime_in")
        if not cfg.get("enabled", False):
            return
        now = time.time()
        if now - self._chime_try < CHIME_TRY_EVERY:
            return
        self._chime_try = now
        if now - self._chime_last < float(cfg.get("days_between", 3.5)) * 86400:
            return
        reader = self._ensure_reader()
        if reader is None:
            return
        window = float(cfg.get("hot_window_minutes", 10)) * 60
        hot_n = int(cfg.get("hot_messages", 15))
        hot_speakers = int(cfg.get("hot_speakers", 3))
        look = int(cfg.get("lookback_messages", 12))
        for group, talker in sorted(self.talkers.items()):
            if now - self._chime_group_last[group] < float(cfg.get("per_group_days", 7)) * 86400:
                continue
            try:
                msgs = [m for m in reader.since(talker, now - window, 60) if not m.is_me]
            except Exception as e:
                self._db_warn("chime tail failed (%s): %s", group, e)
                continue
            if len(msgs) < hot_n:  # an alive group is not a hot one
                continue
            if len({m.sender_username for m in msgs}) < hot_speakers:
                continue  # one person flooding is not a discussion
            context: list[tuple[str, str]] = []
            for m in reversed(msgs[:look]):  # newest-first rows, oldest first for the model
                text, _quote, _shown = self._mention_of(m)
                if text:
                    context.append((self._sender_name(m.sender_username) or m.sender_username, text))
            if len(context) < 2:
                continue
            try:
                remark = self.brain.chime(context)
            except BrainError as e:
                log.warning("chime declined by error: %s", e)
                return  # the model is down; try again after the try-throttle
            self._chime_last = now
            self._chime_group_last[group] = now
            self._save_chime()  # the pace must survive a restart
            if not remark:
                log.info("chime: nothing worth saying in %r", group)
                return
            log.info("chime in %r: %r", group, remark[:60])
            # notice kind, empty asker: the line goes out without @-ing anyone
            self.pending.append(Job("", "notice", remark, group=group))
            return  # one remark per check is plenty

    REVIEW_AFTER = 25.0  # seconds after sending before the line is re-read

    # A thread the bot took part in stays open this long for the other side
    # to continue bare (no @ needed), and it may run this many bare messages
    # deep before the person has to @ again. Live 2026-12-15: the bot asked
    # "这句是歌名还是想让我唱哪句", the asker answered without an @, and the
    # only-a-real-@ rule let it drop — the bot opened the thread, so it owns
    # catching what continues it.
    FOLLOWUP_WINDOW = 600.0
    FOLLOWUP_HOPS = 2

    def _note_thread(self, group: str, asker: str, text: str, hops: int = 0) -> None:
        """A text the bot just sent to `group` was said TO `asker`: open the
        thread so their bare follow-up (no @) within the window is caught by
        the db perception and handed to the model to judge. In-memory on
        purpose: a restart forgets the open thread, and ten minutes later it
        is stale anyway."""
        if not asker or hops >= self.FOLLOWUP_HOPS or not text:
            return
        aw = getattr(self, "awaiting", None)
        if aw is None:  # test bots skip __init__
            aw = self.awaiting = {}
        aw[group] = {"asker": asker, "asked_at": time.time(),
                     "until": time.time() + self.FOLLOWUP_WINDOW,
                     "asked": text[:200], "hops": hops}
        log.info("thread open in %r with %r; bare continuation caught for %ds",
                 group, asker, int(self.FOLLOWUP_WINDOW))

    def _followup_owed(self, group: str, sender: str, at: float) -> dict | None:
        """The open thread in `group`, when `sender` is the one it is with and
        `at` falls inside its window; None otherwise. Does not consume — the
        caller pops when it mints the catch."""
        a = getattr(self, "awaiting", {}).get(group)
        # the 2s slack on the lower bound: WeChat timestamps are whole seconds
        # and the db write lags the send — an answer stamped a hair before the
        # reply left is still an answer
        if not a or a["asker"] != sender or not (a.get("asked_at", 0) - 2 <= at <= a["until"]):
            return None
        return a

    def _note_sent(self, group: str, text: str, asker: str = "", ask: str = "",
                   no_fix: bool = False) -> None:
        if not text:
            return
        sent = getattr(self, "_sent", None)  # test bots skip __init__
        if sent is None:
            sent = self._sent = deque(maxlen=50)
        # asker/ask ride along so a recall can re-answer instead of leaving
        # the person hanging; no_fix marks a re-answer of its own (no loop)
        sent.append({"group": group, "text": text, "at": time.time(),
                     "asker": asker, "ask": ask, "no_fix": no_fix})

    def _review_sent(self) -> None:
        """Reflect on what was just said (user directive 2026-12-14 evening).
        A strict judge re-reads each line a little after it goes out; an unfit
        one is recalled while WeChat still allows it. A judge that cannot run
        (model down) leaves the line alone — never recall blind. A successful
        recall re-answers the ask once (live 2026-12-15 18:39: a promo-image
        description was judged 推销, recalled, and the @ was never answered)."""
        if not getattr(self, "_sent", None):
            return
        now = time.time()
        while self._sent and now - self._sent[0]["at"] > 300:
            self._sent.popleft()  # far outside the recall window; forget it
        for e in list(self._sent):
            if now - e["at"] < self.REVIEW_AFTER:
                break  # append-ordered: the rest are younger still
            self._sent.remove(e)
            try:
                why = self.brain.review_sent(e["text"])
            except BrainError as exc:
                log.warning("review of %r failed (%s); leaving it", e["text"][:40], exc)
                continue
            if not why:
                log.info("review ok: %r", e["text"][:40])
                continue
            log.warning("review: %r judged unfit (%s) — recalling from %r",
                        e["text"][:40], why, e["group"])
            if not self._recall_message(e["group"], e["text"]):
                continue  # the line still stands; a re-answer on top would double it
            if e.get("asker") and not e.get("no_fix"):
                self.pending.append(Job(e["asker"], "text", e.get("ask") or "（那条没说好，重新说一遍）",
                                        group=e["group"], recalled=e["text"], recall_why=why))
                log.info("queued a recall fix for %r in %r", e["asker"], e["group"])

    def _recall_message(self, group: str, text: str) -> bool:
        """Recall our own message in `group`; True when it was taken back.
        Only a bubble whose OCR text matches what we sent is ever
        right-clicked — an unattributable bubble is left standing and the
        miss is logged, not guessed at."""
        try:
            self.act.open_chat(group)
        except (ActuatorError, OpenChatError) as e:
            log.warning("recall: could not open %r: %s", group, e)
            return False
        try:
            reg = self.act.layout().messages
            want, frame = ocr.norm(text), self.act.snap().crop(reg)
            hits = [m for m in chatparse.parse(frame)
                    if m.kind == "self" and not m.clipped
                    and (want in ocr.norm(m.text) or ocr.similarity(ocr.norm(m.text), want) >= 0.55)]
            if not hits:
                log.warning("recall: no visible bubble matching %r in %r; leaving it",
                            text[:40], group)
                return False
            m = hits[-1]  # newest match: ours was the last thing said
            if self.act.revoke_bubble((m.x0, m.y0, m.x1, m.y1)):
                log.info("recalled %r from %r", text[:40], group)
                return True
            log.warning("recall of %r in %r did not confirm", text[:40], group)
            return False
        except ActuatorError as e:
            log.warning("recall in %r failed: %s", group, e)
            return False

    def _whats_quoted(self, quote: chatparse.Quoted) -> str:
        """A quote as the model would be told of it."""
        who = self._sender_name(quote.by) or quote.by or "有人"
        if quote.md5:
            return f"{who}发的一张图片"
        if quote.digest:
            full = self._record_full_text(quote)
            if full:
                return full
            # the record's own row was not at hand; its <des> first lines are
            # all the quote itself carries
            return f"{who}转发的一段聊天记录，开头是：「{quote.digest[:2000]}」"
        if quote.said:
            said = " ".join(quote.said.split())
            # the whole of it: an answer about a quoted document cannot be
            # built from its first 120 characters (user, live 2026-12-15:
            # "引用是很多的信息和md，必须有能力查看引用的全部内容")
            return f"{who}说的话：「{said[:2000]}」"
        return f"{who}发的一条消息"

    def _record_full_text(self, quote: chatparse.Quoted) -> str:
        """A quoted chat record's every message, out of the record's own db
        row (its refermsg digest is only the first lines). Empty when the row
        cannot be found: the digest fallback then applies (user, live
        2026-12-15: "AI-RSI 中的引用，还是没有办法继续深入解析内容")."""
        if not quote.digest or not quote.at or not quote.by:
            return ""
        reader = self.reader or self._ensure_reader()
        if reader is None:
            return ""
        try:
            rows = reader.since(quote.by, quote.at - 60, 500)
            rows = [m for m in rows
                    if m.type == 49 and m.sub_type == 19 and abs(m.create_time - quote.at) <= 5]
            if not rows:
                return ""
            row = min(rows, key=lambda m: abs(m.create_time - quote.at))
            text = chatparse.record_text(row.content)
            if not text:
                return ""
            who = self._sender_name(row.sender_username) or row.sender_username or "有人"
            return f"{who}在群里转发的聊天记录，全文：\n{text}"
        except Exception as e:  # a record lookup must never break the reply
            log.warning("record full-text lookup failed in %r: %s", quote.by, e)
            return ""

    @property
    def file_root(self) -> Path | None:
        """Chat files WeChat landed on disk (msg/file/<month>/) — only files
        somebody opened, which is what read_quoted_files can ever read."""
        try:
            return self.db_root.parent / "msg" / "file" if self.db_root else None
        except AttributeError:  # Bot.__new__ test wiring without __init__
            return None

    def _quote_hint(self, job: Job) -> str:
        if job.record_read:
            return ("【提醒】你要评的文件正文读回来了（读不到的也标明了），照下面这些真材实料综合回答；"
                    "没有正文的文件别装读过：\n" + job.record_read)
        if not job.quoted:
            return ""
        if job.quoted_md5:
            return (f"【提醒】他这条是引用回复，引用的是{job.quoted}（聊天记录里写作［图片］），"
                    "你看不到图片的内容。他问这张图，就用 look_at_image；不要猜图里有什么。")
        if job.quoted_digest:
            return ("【提醒】他这条是引用回复，引用的是一段聊天记录，内容是：\n"
                    f"{job.quoted}\n"
                    "（拿到的是全文就照全文答，只有开头摘要就照摘要答）不要选 read_link。"
                    "记录里文件多、他问内容或价值时，先挑两三个关键的选 read_quoted_files 读正文再答。")
        if job.quoted_url:
            # a plain link card (a quoted chat record with a url still takes
            # the digest branch above — its url is mmsupport, not content)
            if watch.find_bili(job.quoted_url):
                # a bilibili card is a thing to watch, not an article to open:
                # read_link on a video page lifts only its shell (live
                # 2026-12-17: a quoted card got '这个网页我打不开')
                return (f"【提醒】他这条是引用回复，引用的是一个B站视频卡片：{job.quoted}\n"
                        f"视频地址是 {job.quoted_url}。他问这个视频的内容，"
                        "就选 watch 去看这个视频再答，不要选 read_link——视频页读出来只有壳。")
            return (f"【提醒】他这条是引用回复，引用的是一个链接卡片：{job.quoted}\n"
                    f"链接地址是 {job.quoted_url}。他问这篇文章/页面的内容，"
                    "就选 read_link 打开这个地址读了再答，不要凭标题猜。")
        return f"【提醒】他这条是引用回复，引用的是{job.quoted}。"

    def _note_picture(self, group: str, m: ChatMessage) -> None:
        if message_md5 is None:
            return
        md5 = message_md5(m.content)
        if md5:
            self.pictures_seen[group].append((m.create_time, md5, m.sender_username))

    def seed(self) -> None:
        for m in self._read():
            if m.kind == "recv" and m.text:
                self.seen.add(m)
                self.histories[self.active_group].append((m.sender, m.text))
        log.info("seeded %d visible messages as already seen", len(self.seen.items))

    def system_check(self, frame: Image.Image) -> None:
        """Trip the breaker on system dialogs (risk warnings, logout), ignoring chat bubbles."""
        found = main_window(self.s.display)
        if not found or found[1].w < 600:
            self.guard.trip("main window missing or logged out")
            return
        lay = self.act.layout()
        whole = frame.crop(lay.whole)
        mx0, my0, mx1, my1 = lay.messages
        bubble_boxes = []
        region = frame.crop(lay.messages)
        for color in (chatparse.RECV, chatparse.SELF):
            bubble_boxes += chatparse._boxes(np.array(region), color)
        for ln in ocr.read(whole):
            ax, ay = ln.cx + lay.win.x - mx0, ln.cy + lay.win.y - my0
            if any(b[0] <= ax <= b[2] and b[1] <= ay <= b[3] for b in bubble_boxes):
                continue
            if any(k.lower() in ln.text.lower() for k in STRONG_BREAKERS):
                self.guard.trip(f"risk/system text on screen: {ln.text!r}")
                return

    # ---- decisions ---------------------------------------------------------
    def jobs_from(self, msgs: list[Message]) -> list[Job]:
        """Thin delegate: the screen channel owns OCR perception since S2b."""
        return self.screen_channel.jobs_from(msgs)

    def refine_with_copy(self, job: Job) -> None:
        """Replace the OCR'd question with the exact text from the bubble's Copy action.
        Falls back silently to OCR text if the copy fails or disagrees with what OCR saw."""
        if not job.box:
            return
        try:
            exact = self.act.copy_bubble(job.box)
        except Exception as e:  # never let a refinement break the reply path
            log.warning("copy refinement failed: %s", e)
            return
        if not exact:
            return
        kind, question = chatparse.ask_text(exact, self.names)
        if ocr.similarity(question, job.question) < 0.5 and job.question:
            log.warning("copied text disagrees with OCR; keeping OCR (%r vs %r)", question, job.question)
            return
        log.info("exact text via copy: %r", question)
        job.kind, job.question = kind, question

    def context_for(self, job: Job) -> list[tuple[str, str]]:
        history = self.histories.get(job.group) if job.group else None
        if history is None:  # legacy callers without a group: any context is best effort
            history = next(iter(self.histories.values()))
        return [(s, t) for s, t in list(history)[:-1]]

    # ---- acting --------------------------------------------------------------
    # Guard denials worth retrying once their window passes ("cooldown"
    # covers the user and per-kind variants). Anything else — per-day cap,
    # breaker — drops the job for good.
    RETRYABLE_DENIALS = ("min gap", "per-minute cap", "per-hour cap", "cooldown", "quiet hours")

    def _denied_forever(self, why: str) -> bool:
        return not any(r in why for r in self.RETRYABLE_DENIALS)

    @property
    def plugins(self):
        """The registry handle() dispatches through (ADR 0002 S3). Every
        capability meets the bot only through this seam — the tests and any
        future assembly swap it in one place."""
        return REGISTRY

    def handle(self, job: Job, with_delay: bool = True) -> bool:
        """True = job is finished (sent, dropped or failed); False = it should
        go back to self.pending — either a transient rate-limit denial or a
        send attempt that failed for environmental reasons (open_chat could
        not find/open the group: OCR is probabilistic and the window state
        changes between rounds, so the next round gets another chance)."""
        user = ocr.norm(job.asker) or "anon"
        kind = job.kind if job.kind in ("voice", "song") else "text"
        if job.by_name and kind == "text":
            kind = "named"  # nobody asked: such replies are paced on their own
        ok, why = self.guard.allow(user, kind)
        if not ok:
            if job.by_name:  # an unasked-for reply has its moment; missed, it is dropped
                log.info("skip reply to %r: %s (not @-ed)", job.asker, why)
                return True
            log.info("%s %s: %s", "skip" if self._denied_forever(why) else "defer", job.asker, why)
            return self._denied_forever(why)
        if time.time() < self._send_cool_until:
            log.warning("skip reply to %r in %r: sending is cooling down after repeated failures",
                        job.asker, job.group)
            return True

        ordered = False  # a song was accepted: it uses up the song cooldown
        to = None  # call: the member to @ instead of the asker
        try:
            if job.audio:  # a finished cover, handed over by singing.settle()
                audio_path, text = job.audio, job.question  # its line, then the song
            elif job.kind == "notice":  # the bot's own fixed line about a song
                audio_path, text = None, job.question
            elif job.kind == "watch":  # back from pending: what was said about a watched video
                audio_path, text = None, job.question
            elif job.kind == "help":
                text, audio_path = HELP, None
            elif job.kind == "pat":  # a pat-a-pat on the bot: a word back, that is all
                # No tools are on offer here on purpose (user call 2026-12-17:
                # being patted is answered by talking — never by patting back,
                # and the model may not sit this one out).
                clean_ok, text = Guard.clean(self.brain.pat_reply(job.asker, self.context_for(job)),
                                             self.s.section("reply").get("hard_chars", 120))
                if not text:
                    raise BrainError("the pat reply came back empty")
                if not clean_ok:
                    log.warning("pat reply blocked by content filter")
                    return True
                audio_path = None
                log.info("reply(pat) to %s: %s", job.asker, text[:80])
            elif job.kind == "song":
                lyrics = self.brain.lyrics(job.question or "随便来一首")
                if (safe := Guard.redact(lyrics)) is not None:
                    log.warning("lyrics redacted (leak firewall): %r", lyrics)
                    lyrics = safe
                audio_path = str(self.audio.song(lyrics))
                text = None
            elif job.kind == "voice":
                answer, _ = self.brain.reply(job.asker, job.question or "随便说句话",
                                             self.context_for(job), style="voice")
                clean_ok, answer = Guard.clean(answer, self.s.section("reply").get("hard_chars", 120))
                if not clean_ok:
                    return True
                if (safe := Guard.redact(answer)) is not None:
                    log.warning("voice reply redacted (leak firewall): %r", answer)
                    answer = safe
                log.info("reply(voice) to %s: %s", job.asker, answer[:80])
                audio_path = str(self.audio.speech(answer))
                text = None
            else:
                # Voice strictly on request (user rule 2026-12-12: reply by
                # voice ONLY when THIS person asked for voice; everything else
                # is text). Deterministic keyword check — the model's own
                # auto-judgment proved too eager (most replies went voice).
                q = (job.question or "").strip()
                hard_chars = self.s.section("reply").get("hard_chars", 120)
                if any(k in q.lower() for k in ("语音", "voice")):
                    answer, _ = self.brain.reply(job.asker, q or "随便说句话",
                                                 self.context_for(job), style="voice")
                    clean_ok, answer = Guard.clean(answer, hard_chars)
                    if not clean_ok:
                        return True
                    if (safe := Guard.redact(answer)) is not None:
                        log.warning("voice reply redacted (leak firewall): %r", answer)
                        answer = safe
                    log.info("reply(voice) to %s: %s", job.asker, answer[:80])
                    audio_path = str(self.audio.speech(answer))
                    text = None
                else:
                    # The model reads the ask and picks the tool; what is done
                    # with the pick stays here. Whether the voice is used was
                    # decided just above.
                    q = q or "（只@了你）"
                    if job.kind == "look":  # back from pending: the picture was still on its way
                        decision = Decision("look")
                    else:
                        ask = {"indirect": True} if job.by_name else {}
                        if payments_allowed(self, job):
                            ask["payments_ok"] = True
                        decision = self.brain.decide(job.asker, q, self.context_for(job),
                                                     hint=self._hints(job), **ask)
                    if decision.tool == "quiet":
                        log.info("staying quiet: %r was not really talking to the bot "
                                 "(mentioned only, or a wave-off)", job.asker)
                        if job.src and self.live:
                            # ...and it stays quiet on it: a replay must not ask
                            # again (a dry run decides nothing: nothing is kept)
                            self.state.mark_quieted(job.src)
                        self.bus.publish("quiet", group=job.group or "", asker=job.asker,
                                         src=list(job.src) if job.src else [],
                                         by_name=bool(job.by_name))
                        return True
                    # The choice names a plugin; what the choice DOES is that
                    # plugin's (ADR 0002 S3). One lookup replaces the elif
                    # ladder: judgment picked the tool above, the handler is
                    # deterministic platform work, and the onion below still
                    # bounds whatever it produces.
                    plugin = self.plugins.get(decision.tool)
                    if plugin is None:  # the model named a tool never offered
                        log.warning("unknown tool %r from the model; treated as say", decision.tool)
                        plugin = self.plugins.get("say")
                    out = plugin.handler(self, decision, job)
                    if out.retry:
                        return False  # the picture may still land: asked again next round
                    if out.quiet:
                        # A quiet whose act was itself the answer (the pat
                        # patted) settles the @ here: answered is otherwise
                        # written only at send time, so the audit net re-ran
                        # such @s and the bot patted the same person twice
                        # (live 2026-12-16 20:53/20:55: two @s, four pats).
                        # A plain quiet (say's payments interception) stays
                        # open — nothing was answered, the audit may re-run it.
                        if out.settled and job.src:
                            self.state.mark_answered(job.src)
                        return True
                    to = out.to
                    if out.raw is not None:
                        clean_ok, text = Guard.clean(out.raw, out.hard_chars or hard_chars)
                        audio_path = None
                        if not clean_ok:
                            log.warning("reply blocked by content filter")
                            return True
                        if (safe := Guard.redact(text)) is not None:
                            log.warning("text reply redacted (leak firewall): %r", text)
                            text = safe
                        if out.label == "call":
                            log.info("reply(call) %s: %s",
                                     f"@{to}" if to else "(no @: target unresolved)", text[:80])
                        elif out.label != "look":
                            log.info("reply(text) to %s: %s", job.asker, text[:80])
                    else:
                        text, audio_path, ordered = out.text, out.audio, out.ordered
        except (BrainError, AudioError) as e:
            # A failed generation must not kill the @ that asked for it (live
            # 2026-12-16 17:08: an LLM quota 429 dropped a real @; the audit
            # net re-ran it once inside its 5 minutes, then both gave up).
            # Self-wake: back off and return to pending, until the tries or
            # the @'s age say an answer would arrive too late to be one.
            # A quota 429 that names its reset moment self-wakes straight to
            # it (a 5h window made the fixed ladder pointless, live
            # 2026-12-16 19:29); giving up is published, never silent — the
            # board keeps the thread as a dropped lead for the day.
            job.gen_failures += 1
            age = time.time() - (job.at or job.seen_at)
            max_age = PAT_RETRY_MAX_AGE if job.kind == "pat" else GEN_RETRY_MAX_AGE
            if job.gen_failures > len(GEN_RETRY_BACKOFF) or age > max_age:
                log.error("generation failed (%s); giving up on %r's @ after %d tries "
                          "(age %.0fs)", e, job.asker, job.gen_failures - 1, age)
                self.bus.publish("dropped", group=job.group or "", asker=job.asker,
                                 src=list(job.src) if job.src else [],
                                 error=str(e)[:120], age=round(age, 1))
                return True
            reset = e.reset_at if isinstance(e, QuotaError) else 0.0
            if reset and reset > time.time():
                job.gen_retry_at = reset + 60.0
                log.error("generation quota-hit: self-wake at the rate window's "
                          "reset for %r (age %.0fs, try %d)", job.asker, age,
                          job.gen_failures)
            else:
                job.gen_retry_at = time.time() + GEN_RETRY_BACKOFF[job.gen_failures - 1]
                log.error("generation failed: %s; self-wake in %.0f min for %r "
                          "(try %d/%d)", e,
                          GEN_RETRY_BACKOFF[job.gen_failures - 1] / 60, job.asker,
                          job.gen_failures, len(GEN_RETRY_BACKOFF))
            return False

        # The five-layer door (ADR 0002 Q14): scrub -> pace -> assert ->
        # send -> audit. Everything above built the answer; everything below
        # this line is how any answer leaves, whoever wrote it.
        sent = self.egress.commit(job, text=text, audio=audio_path, to=to, user=user,
                                  kind=kind, ordered=ordered, with_delay=with_delay,
                                  image=job.image or None)
        if sent and job.audio:  # a cover really went out: the queue may close its request
            covers = getattr(self, "covers", None)
            if covers is not None:
                covers.delivered(job.group or "", job.asker)
        return sent

    def _group_owner(self, group: str) -> str:
        """The group owner's display name, cached per group — a contact.db
        snapshot per decide call would be wasteful, and owners rarely
        change. '' when unknown (no roster beats a crash on partial bots)."""
        try:
            if group in self._owner_cache:
                return self._owner_cache[group]
            name = ""
            talker = self.talkers.get(group)
            reader = self.reader or self._ensure_reader()
            if talker and reader is not None:
                try:
                    name = reader.display_name(reader.chatroom_owner(talker)) or ""
                except Exception as e:
                    log.debug("chatroom_owner(%r) failed: %s", group, e)
            self._owner_cache[group] = name
            return name
        except AttributeError:
            return ""

    def _people_hint(self, job: Job) -> str:
        """The people facts the model needs to think a reference through: a
        role said in words ('@群主') is not a person until it is resolved to
        one, and a member to be @ed has to be written exactly as the group
        shows them. The model decides with these facts; the send side still
        gates what it produces."""
        history = getattr(self, "histories", {}).get(job.group) if job.group else None
        if history is None:
            return ""
        parts = []
        owner = self._group_owner(job.group)
        if owner:
            parts.append(f"群主是{owner}（说@群主就是@他）")
        people = list(dict.fromkeys(s for s, _t in history if s))[-8:]
        if people:
            parts.append("最近说话的人，昵称原样：" + "、".join(people))
        if not parts:
            return ""
        return "【这个群的人】" + "；".join(parts)

    def _followup_hint(self, job: Job) -> str:
        """The thread context for a caught bare message: the model must know it
        may be a continuation of the exchange, not a fresh address — and that
        staying quiet is the right call when it is not one."""
        if not job.followup:
            return ""
        return ("【前情】你在这个线程上一句对他说的是：「" + job.followup[:120] + "」；他这条没@你。"
                "如果是在接着你们刚才的话说（回答你、追问、回应），就自然地接下去，不用@他，"
                "也别重新打招呼；如果跟刚才的话无关，就保持安静。")

    def _recall_hint(self, job: Job) -> str:
        """Context for a re-answer after a recall: the model must know its
        last try was withdrawn and why, or it will say the same thing again."""
        if not job.recalled:
            return ""
        return ("【重答】你刚才回答过一次：「" + job.recalled[:100] + "」，发出后被自审撤回了（"
                + (job.recall_why or "不合适") + "）。他还在等答案：换种说法重新回答，别踩同一条线。")

    def _late_hint(self, job: Job) -> str:
        """A reply minutes late needs no apology; one hours late does (user
        call 2026-12-16: a restarted bot answering a 40-minute-old @ bare
        reads as eerie). The fact is told, the wording is the model's — a
        short delay stays unmarked."""
        if not job.at:
            return ""
        late = (time.time() - job.at) / 60.0
        if late <= 30.0:
            return ""
        return (f"【迟到】这条@是{late:.0f}分钟前发的，你因为重启或故障刚刚才看到。"
                "回答前自然地认一下来晚了（一句话就够），别装作刚发生。")

    def _hints(self, job: Job) -> str:
        picture_hint = pictures_plugin.hint(self, job) if pictures_plugin else ""
        return "\n".join(h for h in (self._quote_hint(job), picture_hint,
                                      singing.hint(self, job), self._people_hint(job),
                                      self._late_hint(job),
                                      self._followup_hint(job), self._recall_hint(job),
                                      notes_plugin.hint(self, job)) if h)

    def _dismiss_or_trip(self) -> None:
        """Dismiss stray popups, but never touch a logout/system dialog —
        if risk text is on screen, trip the breaker and do nothing else."""
        try:
            self.system_check(self.act.snap())
            if self.guard.tripped:
                return
        except Exception as e:  # check failure must not block the dismiss fallback
            log.warning("post-failure system check failed: %s", e)
        self.act.dismiss()

    def _alert(self, title: str, body: str) -> None:
        """Tell the operator on their own desktop. The bot's display is
        headless: until 2026-12-13 a tripped breaker only wrote one log line,
        and the logged-out session sat unnoticed for as long as nobody read
        the log. No `notify` section in the config = log only."""
        cfg = self.s.section("notify")
        try:
            notify.desktop(title, body, cfg.get("display"), cfg.get("bus"))
        except Exception as e:  # an alert channel must never break the bot
            log.warning("alert failed: %s", e)

    def _stop_on_breaker(self) -> int:
        reason = self.guard.breaker_reason()
        log.error("circuit breaker tripped: %s — stopping", reason)
        self._alert("微信 bot 已停止", f"断路器触发：{reason}")
        return 3

    # ---- loop -------------------------------------------------------------
    def run_once(self, force: bool = False) -> None:
        # Perception lives in the screen channel since S2b; this loop only
        # decides what to do with what it saw.
        sup = self.supervisor
        frame, _lay = self.screen_channel.snapshot()
        now = time.time()
        if now - self.last_system_check > self.rng.uniform(50, 80):
            self.last_system_check = now
            sup.watch("system", self.system_check, frame)
            if self.guard.tripped:
                return
        if not self.screen_channel.fresh(frame, _lay, force):
            return
        for job in self.screen_channel.collect():
            if self.guard.tripped:
                return
            self.refine_with_copy(job)
            ok = sup.watch("handle", self.handle, job)
            if ok is FAILED:
                log.error("screen job for %r dropped: handle crashed (traceback above)",
                          job.asker)
            elif not ok:
                self.pending.append(job)
            self.screen_channel.invalidate()  # our own send changed the screen

    # ---- message-database trigger ------------------------------------------------
    def _resolve_msg_files(self) -> list[Path]:
        """Locate the current account's message db files under the isolated WeChat home.
        The active account directory is the most recently touched wxid_*; resolved once
        at startup (accounts do not switch mid-run). All data shards (not just
        message_0) join the trigger, so a talker landing in another shard still wakes
        the loop; db_root is kept for the layer-2 reader."""
        root = Path(self.s.raw.get("wechat_home", str(BOT_HOME / "xwechat_files")))
        users = [p for p in root.glob("wxid_*") if (p / "db_storage" / "message").is_dir()]
        if not users:
            log.warning("no wxid_* message dir under %s; falling back to screen polling", root)
            self.db_root = None
            return []
        db_root = max(users, key=lambda p: p.stat().st_mtime) / "db_storage"
        self.db_root = db_root
        msg = db_root / "message"
        shards = [
            f for f in sorted(msg.glob("message_*.db"))
            if "fts" not in f.name and "resource" not in f.name
        ]
        files = shards + [Path(str(f) + "-wal") for f in shards]
        log.info("message db trigger: %d shards under %s", len(shards), msg)
        return [f for f in files if f.exists()] or []

    def _msg_stamp(self) -> tuple:
        out = []
        for f in self.msg_files:
            try:
                st = f.stat()
                out.append((st.st_mtime_ns, st.st_size))
            except OSError:
                out.append(None)
        return tuple(out)

    def _paused(self) -> bool:
        """A manual-drive session holds the UI: PAUSE contains a unix expiry
        (auto-invalidates, nothing to clean up). Born from a live collision
        2026-12-12 21:28 — a direct-drive send stole input focus mid-reply
        and the bot's paste landed nowhere three times."""
        try:
            until = float((BOT_HOME / "PAUSE").read_text().strip())
        except (OSError, ValueError):
            return False
        return time.time() < until

    def request_stop(self, signum=None, _frame=None) -> None:
        """SIGTERM/SIGINT: finish the reply being sent, then exit. A kill
        landing between the write-ahead mark and the paste lost that @ for
        good (live 2026-12-17 17:04, and again to the restart after it) —
        the default handler died on the spot, wherever the send was."""
        if not self._stop_requested:
            log.info("stop requested: the reply being sent is finished first")
        self._stop_requested = True

    def _install_stop_handlers(self) -> None:
        try:
            import signal

            for sig in ("SIGTERM", "SIGINT"):
                if hasattr(signal, sig):
                    signal.signal(getattr(signal, sig), self.request_stop)
        except (ValueError, OSError, RuntimeError) as e:  # not the main thread: no handlers
            log.debug("stop handlers not installed: %s", e)

    def _nap(self, seconds: float) -> None:
        """Sleep in short pieces so a stop is noticed inside a second."""
        end = time.time() + seconds
        while not self._stop_requested and time.time() < end:
            time.sleep(min(1.0, max(0.0, end - time.time())))

    def run(self) -> int:
        self._install_stop_handlers()
        # What whisper heard is kept by voice message across restarts: every
        # start used to hear the whole backlog window again (live 2026-12-17:
        # five voices, fifty seconds before "watching").
        self.voice_cache = (voicemsg.TranscriptCache(BOT_HOME / "logs" / "voice-transcripts.jsonl")
                            if voicemsg is not None else None)
        # Startup must never kill the process silently (2026-12-12 13:38 incident:
        # ActuatorError from open_chat escaped run(), stderr was redirected to
        # /dev/null, and the bot vanished with no log line at all).
        for attempt in range(3):
            try:
                self.act.layout()
                self.act.open_chat(self.groups[0])
                break
            except Exception:
                log.exception("startup attempt %d/3 failed", attempt + 1)
                time.sleep(5)
        else:
            log.error("giving up: chat %r not reachable", self.groups[0])
            self._alert("微信 bot 没能启动", f"打不开群「{self.groups[0]}」，查看日志")
            return 2
        self.seed()
        poll = self.s.raw.get("poll_seconds", [2.5, 5.0])
        self.msg_files = self._resolve_msg_files()
        last_msg = self._msg_stamp()
        self._ensure_reader()  # log db-vs-OCR mode right at startup
        # Seed the db watermark NOW, not on the first fresh message: the first
        # WAL write after startup is usually a real new message (observed live
        # 15:42: the test message itself triggered the seed and was swallowed
        # as "pre-existing"). With db_backlog_seconds > 0 this also returns the
        # pending @-mentions to answer after a restart — they must be handled,
        # not just logged.
        # First the marks the last run left behind unsent (before the backlog
        # replay: a reply found here is taken off that replay's path), then
        # the replay itself.
        cut_jobs = self._recover_cuts()
        backlog_jobs = self._db_jobs()
        pending_reads = 0  # OCR-fallback retries left after a db write
        # Said here, once, before the first voice reply is dropped at the horn
        # (2026-12-13 16:12: a WeChat started without PULSE_SOURCE cost one
        # finished cover; the log only showed it after two failed sends).
        try:
            why = self.voice.launch_problem()
        except Exception as e:  # a check must never keep the bot from watching
            log.warning("voice launch check failed: %s", e)
            why = None
        if why:
            (log.error if self.live else log.warning)("voice: %s", why)
            if self.live:
                self._alert("微信 bot 发不了语音", why)
        log.info("watching %s (live=%s)", self.groups, self.live)
        off: tuple[str, dt.datetime] | None = None  # why the bot is off duty, and until when
        for job in cut_jobs + (backlog_jobs or []):
            if self.guard.tripped:
                break
            if self._stop_requested:
                self.pending.append(job)  # not started: the audit and the mark nets still hold it
                continue
            ok = self.supervisor.watch("handle", self.handle, job)
            if ok is FAILED:
                log.error("backlog job for %r dropped: handle crashed (traceback above)",
                          job.asker)
            elif not ok:
                self.pending.append(job)
        while True:
            if self._stop_requested:
                log.info("stopped on request (nothing is being sent)")
                return 0
            if self._paused():
                self._nap(2.0)
                continue
            if self.guard.tripped:
                return self._stop_on_breaker()
            # Off duty — the quiet hours, or asleep from a random bedtime each
            # night (2026-12-13): nothing is read from the screen or the db and
            # nothing is sent until it is over.
            off_now = self.guard.off_until()
            if off_now:
                if off_now != off:
                    off = off_now
                    log.info("off duty (%s) until %s", off[0], off[1].strftime("%H:%M"))
                self._nap(60)
                continue
            if off is not None:
                off = None
                log.info("back on duty")
            # Deferred mentions first: once their rate window passes they are
            # answered here, in arrival order. Expired ones are dropped with
            # a log line so silence is never mysterious.
            sup = self.supervisor
            for job, age in self.state.drop_expired():
                self.bus.publish("expired", group=job.group or "", asker=job.asker,
                                 src=list(job.src) if job.src else [], age=age)
            while self.pending:
                if self._stop_requested:
                    break
                job = self.pending[0]
                # a self-waking job sleeps off its generation-failure backoff;
                # sink it to the tail so it never blocks the @'s behind it
                if getattr(job, "gen_retry_at", 0.0) and time.time() < job.gen_retry_at:
                    self.pending.rotate(-1)
                    if all(getattr(j, "gen_retry_at", 0.0) > time.time() for j in self.pending):
                        break  # everyone is asleep; next round re-checks
                    continue
                user = ocr.norm(job.asker) or "anon"
                ok, _why = self.guard.allow(user, job.kind if job.kind in ("voice", "song") else "text")
                if not ok:
                    break  # still cooling down; retry next round
                self.pending.popleft()
                ok = sup.watch("handle", self.handle, job, with_delay=False)
                if ok is FAILED:
                    log.error("pending job for %r dropped: handle crashed (traceback above)",
                              job.asker)
                elif not ok:
                    self.pending.append(job)
                    break
            # Every recurring step runs watched (S4/Q15): one crashing step
            # logs and retries next round instead of killing the loop, and a
            # step that keeps crashing trips the breaker.
            sup.watch("covers", lambda: singing.settle(self))
            sup.watch("audit", self._audit_mentions)
            sup.watch("chime", self._maybe_chime)
            sup.watch("review", self._review_sent)
            sup.watch("heartbeat", self.state.beat)
            # Wake on message-db writes (any chat) or the periodic system check.
            stamp = self._msg_stamp()
            fresh = bool(self.msg_files) and stamp != last_msg
            system_due = time.time() - self.last_system_check > self.rng.uniform(50, 80)
            last_msg = stamp
            if not fresh and not pending_reads and not system_due:
                self._nap(1.0)
                continue
            if fresh:
                # The WAL lands before the GUI paints the bubble (observed live:
                # 13:32 message sat on screen unparsed forever; again 15:29 after
                # a relogin, when the chat view needed a scroll to even load it).
                # The db path reads the WAL directly, so no screen wait — just a
                # settle beat for the writer's commit.
                time.sleep(0.4)
            if system_due:
                self.last_system_check = time.time()
                sup.watch("system", self.system_check, self.act.snap())
                if self.guard.tripped:
                    continue
            if not fresh and not pending_reads:
                continue  # woken only by the system check
            # Layer 2 first: exact text from the db, no rendering involved.
            jobs = sup.watch("db", self._db_jobs)
            if jobs is FAILED:
                jobs = None  # a crashed poll reads as unavailable: OCR is the fallback
            if jobs is None:
                # db unavailable this round (keys rotated, shard error) — the
                # OCR path is the fallback and keeps retrying while it lasts.
                if fresh:
                    pending_reads = 5
                pending_reads = max(0, pending_reads - 1)
                sup.watch("screen", self.run_once, force=True)
            else:
                pending_reads = 0
                for job in jobs:
                    if self.guard.tripped:
                        return self._stop_on_breaker()
                    if self._stop_requested:
                        self.pending.append(job)
                        break  # the loop top says it and exits
                    # db text is exact: no refine_with_copy, no bubble box needed
                    ok = sup.watch("handle", self.handle, job)
                    if ok is FAILED:
                        log.error("db job for %r dropped: handle crashed (traceback above)",
                                  job.asker)
                    elif not ok:
                        self.pending.append(job)
            self._nap(self.guard.poll_interval(poll) if not self.msg_files else 1.0)
