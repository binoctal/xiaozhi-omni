"""The task board: what the bot owes right now, one line per thread.

tasks.json in BOT_HOME, rewritten whole on every change (atomic tmp+
replace, like the heartbeat): only live threads are ever on disk —
done is removed (the flat history stays in logs/audit.jsonl; the board
is the present, not the archive).

A thread is keyed (group, asker) — the decisions of 2026-12-16:
- only what concerns us is boarded (a real @, a follow-up, a song
  order; a name-only mention publishes "named", the board ignores it)
- a new ask while one is owed refreshes the same thread (latest ask,
  latest time); the board shows the LATEST, not a queue of history
- one reply settles the whole thread — quiet and expiry settle it too;
  only a send failure keeps it on the board, marked failed
- anything unmanaged for a day is swept off (backlog older than 24h is
  not managed, just gone from view — disk artifacts untouched)

A record, not an executor: answered.jsonl stays the anti-double-answer
truth, the audit sweep stays the recovery truth (ADR 0002 Q13).
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

# unmanaged for a day: swept off the board (user 2026-12-16)
SWEEP_AFTER = 86400.0

_STAGES = {"queued": "queued", "running": "rendering", "ready": "made",
           "holding": "等耳朵终审", "sending": "sending"}


def _thread_id(event: dict) -> tuple[str, str]:
    return (event.get("group", ""), event.get("asker", ""))


class TaskBoard:
    """Bus subscriber: the board of threads the bot still owes an answer."""

    def __init__(self, home: Path | str | None = None):
        # home=None: in-memory board, nothing read or written (tests, or a
        # bot built without a home — same discipline as StateStore)
        self.home = Path(home) if home is not None else None
        self.path = self.home / "tasks.json" if self.home else None
        self.threads: dict[tuple[str, str], dict[str, Any]] = {}
        self._load()
        self._sweep()

    # ---- boot --------------------------------------------------------------
    def _load(self) -> None:
        if self.path is None:
            return
        try:
            d = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return  # first boot: nothing owed yet
        for t in d.get("threads", []):
            self.threads[(t.get("group", ""), t.get("asker", ""))] = t

    def _save(self) -> None:
        if self.path is None:
            return
        d = {"threads": sorted(self.threads.values(),
                               key=lambda t: t.get("since", 0))}
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1))
            tmp.replace(self.path)
        except OSError as e:
            log.warning("task board write failed: %s", e)

    # ---- the state machine ---------------------------------------------------
    def _refresh(self, event: dict, now: float, *, recovered: bool = False) -> None:
        key = _thread_id(event)
        t = self.threads.get(key, {"group": key[0], "asker": key[1], "since": now})
        t.update(cmd=event.get("cmd", "followup"), ask=event.get("ask", ""),
                 last=now, src=list(event["src"]) if event.get("src") else [],
                 fallback=bool(event.get("fallback")), state="owed")
        if recovered:
            t["recovered"] = True
        else:
            t.pop("recovered", None)
        self.threads[key] = t

    def _settle(self, event: dict, state: str) -> None:
        key = _thread_id(event)
        t = self.threads.get(key)
        if t is None:
            return
        if state == "send_failed":
            t["state"], t["error"] = "failed", event.get("error", "")
            t["tries"] = event.get("tries", 0)
            return
        if state == "dropped":
            t["state"], t["error"] = "dropped", event.get("error", "")
            t["age"] = event.get("age", 0)
            return
        # sent/quiet/expired: the whole thread settles on one reply — the
        # history holds every question, the one answer covers them
        self.threads.pop(key, None)

    def _sweep(self, now: float | None = None) -> None:
        """Unmanaged for a day: off the board. Disk artifacts are untouched;
        a log line says what left, silence is never a mystery."""
        now = time.time() if now is None else now
        for key in [k for k, t in self.threads.items()
                    if now - t.get("last", 0) > SWEEP_AFTER]:
            t = self.threads.pop(key)
            log.warning("task board swept (unmanaged %.0fh): %r in %r 问「%s」",
                        (now - t.get("last", 0)) / 3600, key[1], key[0],
                        (t.get("ask") or "")[:40])

    # ---- bus -----------------------------------------------------------------
    def hear(self, event: dict) -> None:
        """One published event, one board move. Never raises."""
        ev = event.get("kind", "?")
        now = time.time()
        if ev in ("mention", "followup", "recovered"):
            self._refresh(event, now, recovered=(ev == "recovered"))
        elif ev == "sent":
            self._settle(event, "sent")
        elif ev == "quiet":
            # a name-only mention is never boarded; its quiet must not
            # settle someone else's owed thread of the same (group, asker)
            if not event.get("by_name"):
                self._settle(event, "quiet")
        elif ev == "expired":
            self._settle(event, "expired")
        elif ev == "send_failed":
            self._settle(event, "send_failed")
        elif ev == "dropped":
            # the ask was given up on (generation tries/age spent): the
            # thread stays on the board as a visible lead, not an owed one
            self._settle(event, "dropped")
        elif ev == "cut":
            # a reply committed to by the last run and cut off before it left
            # (a stop between the mark and the paste). Answered again now: the
            # thread is owed and worked. Not: it was reading as owed with
            # nobody on it — it stays as a lead instead (live 2026-12-17).
            # left: the reconcile found it did go out after all — done, and
            # off the board like any answered thread.
            if event.get("left"):
                self._refresh(event, now)
                self._settle(event, "sent")
            elif event.get("requeued"):
                self._refresh(event, now, recovered=True)
            else:
                self._refresh(event, now)
                label = "not sure it was sent: " if event.get("unsure") \
                    else "cut off before it was sent: "
                self._settle({**event, "error": label + str(event.get("why", ""))}, "dropped")
        else:
            return
        self._sweep(now)
        self._save()

    # ---- views ------------------------------------------------------------------
    def owed(self) -> list[dict]:
        """Live threads, oldest first. Songs in the making are in here too
        (cmd=song) — the per-song progress lives with the cover queue."""
        return sorted(self.threads.values(), key=lambda t: t.get("since", 0))


def _songs_section() -> str:
    """Covers in the making, straight from the cover queue's own state —
    the board never copies it (two truths drift). Holding (deep-turn-down)
    songs older than a day are not shown: unmanaged backlog."""
    from .. import cover
    root = getattr(getattr(cover, "TOOLCHAIN", None), "work_root", None)
    if not root:
        return ""
    try:
        rows = json.loads((Path(root) / "requests.json").read_text())
    except (OSError, ValueError):
        return ""
    now = time.time()
    lines = []
    for r in rows:  # a flat list: live and ended, told apart by status
        stage = _STAGES.get(r.get("status", ""), "")
        if not stage:
            continue  # sent | failed | expired: not in the making anymore
        waiters = ", ".join(f"{w.get('asker', '?')}@{w.get('group', '?')}"
                            for w in r.get("waiters", [])) or "no waiter"
        age_h = (now - r.get("seen_at", now)) / 3600
        if r.get("status") == "holding" and age_h > 24:
            continue  # not managed, not shown
        lines.append(f"  {r.get('title') or r.get('query', '?')} · {stage} · {waiters}")
    return ("\nsongs (%d):\n" % len(lines) + "\n".join(lines)) if lines else ""


def report(home: Path | str) -> str:
    """The `tasks` subcommand: what is owed, what is in the making."""
    board = TaskBoard(home)
    now = time.time()
    lines = []
    live = board.owed()
    lines.append(f"owed ({len(live)}):" if live else "owed: none")
    for t in live:
        last_m = int((now - t.get("last", 0)) / 60)
        bits = [time.strftime("%m-%d %H:%M", time.localtime(t.get("last", 0))),
                t.get("group", "?"), t.get("asker", "?"), t.get("cmd", "?")]
        if t.get("ask"):
            bits.append(f"问「{t['ask'][:40]}」")
        bits.append(f"last {last_m}m ago")
        if t.get("state") == "failed":
            bits.append(f"[send failed ×{t.get('tries', 0)}]")
        if t.get("state") == "dropped":
            bits.append(f"[dropped {int(t.get('age', 0) / 60)}m after the @: "
                        f"{str(t.get('error', ''))[:60]}]")
        if t.get("fallback"):
            bits.append("(ocr fallback)")
        if t.get("recovered"):
            bits.append("(audit-recovered)")
        lines.append("  " + " ".join(bits))
    out = "\n".join(lines)
    try:
        out += _songs_section()
    except Exception as e:  # the board must never die on a side view
        log.warning("songs section failed: %s", e)
    return out
