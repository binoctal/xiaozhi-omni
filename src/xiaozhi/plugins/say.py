"""Say: plain chat, the default tool (ADR 0002 S3)."""
from __future__ import annotations

import logging

try:
    from .. import payments
except ImportError:  # private extra absent — no payments interception
    class _NoPayments:
        @staticmethod
        def guessed(*_a, **_k):
            return False
    payments = _NoPayments()
from ..core.plugin import Outcome, Plugin

log = logging.getLogger(__name__)

TOOL = {
    "name": "say",
    "description": "普通聊天。text 就是要发到群里的那句话。",
    "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
}
RULE = "话里说的是别人的事，三个都不选，选 say 并说明让他自己来；"


def _run(bot, decision, job):
    raw = decision.text
    ask = (job.question or "").strip() or "（只@了你）"
    if payments.guessed(ask, raw):
        # Asked about money come in, answered with a figure from nowhere:
        # the asker is not on the list, or the notices could not be read.
        # A number said from memory is worse than no reply.
        log.warning("reply to %r dropped: a payments question answered "
                    "with a figure that is not from the notices: %r", job.asker, raw[:80])
        return Outcome(quiet=True)
    return Outcome(raw=raw)


PLUGIN = Plugin(name="say", tool=TOOL, rule=RULE, handler=_run)
