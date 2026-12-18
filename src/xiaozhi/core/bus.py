"""The event bus (ADR 0002): a synchronous, single-threaded, in-order
dispatcher. Channels publish what happened; whoever cares subscribes.

Deliberately dumb. No threads, no queues, no async — the whole bot runs on
one loop and the bus must never reorder or drop behind a worker (risk
control over throughput). A subscriber that raises is logged and skipped,
never allowed to break the publisher's turn: perception and replies must
not die because an audit write hiccuped.
"""
from __future__ import annotations

import logging
from typing import Any, Callable

log = logging.getLogger(__name__)

Handler = Callable[[dict], None]


class EventBus:
    def __init__(self) -> None:
        self._subs: dict[str, list[Handler]] = {}
        self._catch_all: list[Handler] = []

    def subscribe(self, kind: str, fn: Handler) -> None:
        """Listen to one event kind ('' listens to everything)."""
        if kind == "":
            self._catch_all.append(fn)
        else:
            self._subs.setdefault(kind, []).append(fn)

    def publish(self, kind: str, **fields: Any) -> dict:
        """Deliver one event, in subscription order, on the caller's thread.
        Returns the event as published (the same dict subscribers saw)."""
        event = {"kind": kind, **fields}
        for fn in [self._catch_all, self._subs.get(kind, [])]:
            for handler in fn:
                try:
                    handler(event)
                except Exception:  # noqa: BLE001 - one bad listener, not the bus
                    log.exception("bus subscriber %r failed on %r", handler, kind)
        return event
