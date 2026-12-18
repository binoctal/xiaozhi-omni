"""The supervisor (ADR 0002 S4/Q15): crash isolation by watching, not owning.

Every recurring step of the main loop runs watched. A step that raises is
logged and counted, never fatal on its own: the next round simply tries it
again (a step's durable state — pending jobs, cooldowns, answered keys —
lives on the StateStore, so "restarting" a step is just another attempt).
LIMIT consecutive failures of the same step trip the breaker and alert the
operator: better stopped and loud than looping dead.

No threads: the supervisor does not own execution, it only wraps it — the
Erlang supervision idea reduced to what a single-loop process honestly can.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

FAILED = object()  # what a crashed step yields; distinct from any real None


class Supervisor:
    LIMIT = 3  # consecutive failures before the breaker trips (Q15)

    def __init__(self, trip, alert=None):
        """`trip(step, count)` trips the breaker; `alert(title, body)` is the
        operator's desktop notification, optional."""
        self._trip = trip
        self._alert = alert
        self._fails: dict[str, int] = {}

    def watch(self, name: str, fn, *args, **kwargs):
        """Run one step. Its return value on success; FAILED on a crash (the
        caller decides what that means — the db poll reads as "unavailable",
        a dropped job reads as "dropped"). A success clears the count."""
        try:
            out = fn(*args, **kwargs)
        except Exception:
            n = self._fails.get(name, 0) + 1
            self._fails[name] = n
            log.exception("step %r failed (%d in a row)", name, n)
            if n >= self.LIMIT:
                if self._alert is not None:
                    self._alert("微信 bot 子系统连续失败",
                                f"「{name}」连续 {n} 次出错，断路器跳闸停机")
                self._trip(name, n)
            return FAILED
        self._fails.pop(name, None)
        return out

    @property
    def failing(self) -> dict[str, int]:
        """Steps currently failing (consecutive counts) — for summarize."""
        return dict(self._fails)
