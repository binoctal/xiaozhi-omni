"""The state store (ADR 0002 S1): everything that must survive a restart,
in one place, with one audit trail.

What lived scattered across bot.py attributes now lives here —
- answered: (talker, sender, local_id) of every @ that got a committed
  answer, write-ahead to answered.jsonl (one answer per @, ever)
- pending: deferred jobs waiting out a rate limit, dropped once older
  than the TTL counted from when the @ was sent (job.at)
- audited: mentions the audit sweep recovered once (never twice)
- quieted: the @'s the model chose to stay quiet on. Written to
  quieted.jsonl so a restart's backlog replay does not ask the model
  again (live 2026-12-17: one @ was replayed on three restarts, was
  twice read as not for the bot, and answered on the third)

(The chime pace is disk-persisted in bot.py already and the feature is
off; it moves here with the plugin registry in S3.)

Q13, the reconcile discipline: the db is the source of truth and this
store is a cache. A restart never "restores" the cache — pending starts
empty, and the audit sweep re-derives what is provably unanswered from
the db within its window. Losing one true @ beats answering it twice.

Q8/Q16: every state change worth explaining lands in logs/audit.jsonl as
one append-only line — every line the bot says has a causal chain (which
mention, which decision, which outcome) one command away (`summarize`).

The pending deque is duck-typed on purpose (Job stays in bot.py for now):
items need .at, .seen_at, .asker, .group, .src. S3 moves Job in here with
the plugin registry.
"""
from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# A deferred @ is worth answering for five minutes, no longer (user calls
# 2026-12-14 evening: a restart replayed 12-minute-old banter @s).
PENDING_TTL = 300.0

# How far back the startup reconcile (unsent_marks) looks for an answer
# that was committed to and never left: a day, as long as the task board
# keeps a lead. Nothing past the backlog window is ever ANSWERED again
# (Bot._recover_cuts says why instead) — but a cut reply is still written
# down when a start comes late: on the live home two of 2026-12-16 21:12
# had no line anywhere and would have stayed that way.
CUT_LOOKBACK = 24 * 3600.0
# The events that say what became of a committed answer. A mark with none
# of these after it belongs to a send that was cut short (quiet: the model
# read the @ again at a start and chose silence — an answer too). A cut
# that was answered again does NOT settle it: only that answer's own sent
# / send_failed / quiet does — a stop before it went out finds the mark
# still open.
SETTLED_BY = ("sent", "send_failed", "cut", "quiet")


class StateStore:
    def __init__(self, home: Path | str | None = None, *,
                 pending_ttl: float = PENDING_TTL) -> None:
        # home=None is the in-memory store: nothing is read or written. The
        # live bot always passes BOT_HOME; a bare Bot built by tests (or any
        # path that never wired a home) gets state that cannot touch real
        # files — the wrong-directory write is the bug this prevents.
        self.home = Path(home) if home is not None else None
        self.answered_path = self.home / "answered.jsonl" if self.home else None
        self.audit_path = self.home / "logs" / "audit.jsonl" if self.home else None
        self.heartbeat_path = self.home / "logs" / "heartbeat" if self.home else None
        self.quieted_path = self.home / "quieted.jsonl" if self.home else None
        self.pending_ttl = pending_ttl
        self.answered: set[tuple[str, str, int]] = set()
        self.quieted: set[tuple[str, str, int]] = set()
        self.audited: set[tuple[str, str, int]] = set()
        self.pending: deque = deque()
        self._last_beat = 0.0
        self._load_answered()
        self._load_keys(self.quieted_path, self.quieted)

    # ---- answered: one @, one committed answer, ever --------------------
    @staticmethod
    def _lines(path, tail: int = 1000) -> list[dict]:
        """The parsed lines at the end of one of our jsonl files; [] when the
        file is not there yet or cannot be read."""
        if path is None:
            return []
        try:
            lines = path.read_text().splitlines()[-tail:]
        except OSError:
            return []  # first boot: nothing written yet
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
        return out

    def _load_answered(self) -> None:
        for d in self._lines(self.answered_path):
            try:
                self.answered.add((d["t"], d["s"], int(d["i"])))
            except (TypeError, KeyError):
                continue

    def _load_keys(self, path, into: set) -> None:
        for d in self._lines(path):
            try:
                into.add((d["t"], d["s"], int(d["i"])))
            except (TypeError, KeyError, ValueError):
                continue

    @staticmethod
    def _append(path, record: dict) -> None:
        if path is None:
            return
        try:
            with path.open("a") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as e:
            log.warning("%s append failed: %s", path.name, e)

    def mark_answered(self, src: tuple[str, str, int]) -> None:
        """Write-ahead: the answer counts the moment we commit to sending it.
        Marking only after the send left a restart a window to answer the
        same @ twice (live twice on 2026-12-14). A send that then fails is a
        lost answer, never a doubled one."""
        self.answered.add(src)
        self._append(self.answered_path, {"t": src[0], "s": src[1], "i": src[2],
                                          "ts": time.time()})

    # ---- quieted: the model's silence is an answer too ---------------------
    def mark_quieted(self, src: tuple[str, str, int]) -> None:
        """The model read this @ and chose to stay quiet. Kept across
        restarts: a backlog replay hands it to the model again otherwise,
        and a second reading of a stale @ is a coin flip (live 2026-12-17
        17:16: quieted twice, then answered 26 minutes after it was sent)."""
        self.quieted.add(src)
        self._append(self.quieted_path, {"t": src[0], "s": src[1], "i": src[2],
                                         "ts": time.time()})

    def unsent_marks(self, lookback: float = CUT_LOOKBACK, now: float | None = None,
                     audit_tail: int = 6000) -> list[dict]:
        """Answers that were committed to inside the window and never left:
        each is {src, ts, until}, oldest first. A mark is settled by a sent /
        send_failed / cut event at or after it; one with none belongs to a
        send that was cut short — the bot was stopped between the mark and
        the paste (live 2026-12-17 17:04). The write-ahead mark kept it from
        ever being answered again, and nothing anywhere said so.
        `until` is when the room's next reply was committed to (inf when
        none was): a line of ours is this answer's only if it landed before
        that (live 2026-12-16 21:12: two @'s committed 14s apart, the second
        cut off; the answer to a third @ two lines later was read as the
        second one's)."""
        now = time.time() if now is None else now
        marks: dict[tuple[str, str, int], float] = {}
        for d in self._lines(self.answered_path, tail=4000):
            try:
                ts = float(d["ts"])
            except (TypeError, KeyError, ValueError):
                continue
            if now - ts > lookback:
                continue
            key = (d["t"], d["s"], int(d["i"]))
            marks[key] = max(ts, marks.get(key, 0.0))
        if not marks:
            return []
        settled: dict[tuple[str, str, int], float] = {}
        for d in self._lines(self.audit_path, tail=audit_tail):
            if d.get("kind") not in SETTLED_BY or not d.get("src"):
                continue
            if d["kind"] == "cut" and d.get("requeued"):
                continue
            try:
                key = (d["src"][0], d["src"][1], int(d["src"][2]))
                ts = float(d["ts"])
            except (TypeError, KeyError, ValueError, IndexError):
                continue
            settled[key] = max(ts, settled.get(key, 0.0))
        order = sorted(marks.items(), key=lambda kv: kv[1])
        next_in: dict[str, float] = {}
        until: dict[tuple[str, str, int], float] = {}
        for key, ts in reversed(order):
            until[key] = next_in.get(key[0], float("inf"))
            next_in[key[0]] = ts
        out = []
        for key, ts in order:
            if settled.get(key, 0.0) + 1.0 < ts:
                out.append({"src": key, "ts": ts, "until": until[key]})
        return out

    # ---- pending: deferred mentions age out from when the @ was sent -----
    def drop_expired(self, now: float | None = None) -> list:
        """Deferred mentions past the TTL drop off the queue, counted from
        when the @ was sent (job.at), not when we queued it (job.seen_at) —
        except a replayed one (backlog/audit recovery), which is old by
        design and waits out its pacing from the queue instead (live
        2026-12-16 20:47: the replayed 19:29 @ died to this TTL one minute
        after the restart that finally fished it out).
        Silence with a reason in the audit, never a mystery: the dropped
        (job, age) pairs come back to the caller, which publishes "expired"
        on the bus — the audit bridge and the task ledger both hear it."""
        now = time.time() if now is None else now
        dropped = []
        total = len(self.pending)
        checked = 0
        while self.pending and checked < total:
            checked += 1
            job = self.pending[0]
            if getattr(job, "gen_retry_at", 0.0) > 0.0:
                # a self-waking job sleeps off its generation-failure backoff;
                # the pace TTL does not apply to it — its own ladder
                # (GEN_RETRY_MAX_AGE, in bot.py) decides when it is too late.
                # Sunk to the tail so it never hides an expiring job either.
                self.pending.rotate(-1)
                continue
            age = now - (job.seen_at if getattr(job, "replayed", False)
                         else (job.at or job.seen_at))
            if age <= self.pending_ttl:
                break
            self.pending.popleft()
            log.warning("deferred reply to %r in %r expired unanswered (age %.0fs)",
                        job.asker, job.group, age)
            dropped.append((job, round(age)))
        return dropped

    # ---- the audit trail --------------------------------------------------
    def note(self, kind: str, **fields: Any) -> None:
        """One append-only line in logs/audit.jsonl. Never raises: the audit
        trail must not take the reply path down with it."""
        if self.audit_path is None:
            return
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with self.audit_path.open("a") as f:
                f.write(json.dumps({"ts": round(time.time(), 3), "kind": kind, **fields},
                                   ensure_ascii=False) + "\n")
        except OSError as e:
            log.warning("audit append failed: %s", e)

    def hear(self, event: dict) -> None:
        """Bus subscriber: whatever was published lands in the audit."""
        d = dict(event)
        self.note(d.pop("kind", "?"), **d)

    # ---- heartbeat (Q16) ----------------------------------------------------
    def beat(self, pid: int | None = None, *, min_interval: float = 30.0) -> None:
        """Touch logs/heartbeat so 'is it alive and looking' is one stat away.
        Throttled: the main loop calls it every round."""
        if self.heartbeat_path is None:
            return
        now = time.time()
        if now - self._last_beat < min_interval and self._last_beat:
            return
        self._last_beat = now
        tmp = self.heartbeat_path.with_name(self.heartbeat_path.name + ".tmp")
        try:
            self.heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps({"ts": round(now, 3),
                                       "pid": pid if pid is not None else os.getpid()}))
            tmp.replace(self.heartbeat_path)
        except OSError as e:
            log.warning("heartbeat write failed: %s", e)


def summarize(home: Path | str, *, since_seconds: float = 86400.0) -> str:
    """The one-command health report (Q16): what the bot has been doing,
    straight from the audit trail. Counts by kind over the window, the age
    of the last heartbeat, and the last few events for context."""
    home = Path(home)
    counts: dict[str, int] = {}
    rows: list[dict] = []
    now = time.time()
    try:
        lines = (home / "logs" / "audit.jsonl").read_text().splitlines()
    except OSError:
        lines = []
    for ln in lines:
        try:
            d = json.loads(ln)
        except ValueError:
            continue
        if now - float(d.get("ts", 0)) <= since_seconds:
            counts[d.get("kind", "?")] = counts.get(d.get("kind", "?"), 0) + 1
        rows.append(d)
    out = [f"audit events in the last {since_seconds / 3600:.0f}h: "
           + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "none")]
    try:
        hb = json.loads((home / "logs" / "heartbeat").read_text())
        age = max(0.0, now - float(hb.get("ts", 0)))
        out.append(f"heartbeat: pid {hb.get('pid')}, last beat {age:.0f}s ago "
                   + ("(alive)" if age < 120 else "(STALE — is the bot running?)"))
    except (OSError, ValueError):
        out.append("heartbeat: none yet")
    for d in rows[-8:]:
        when = time.strftime("%H:%M:%S", time.localtime(float(d.get("ts", 0))))
        rest = {k: v for k, v in d.items() if k not in ("ts", "kind")}
        out.append(f"  {when} {d.get('kind', '?')} {rest}")
    return "\n".join(out)
