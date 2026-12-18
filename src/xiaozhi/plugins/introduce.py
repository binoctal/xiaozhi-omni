"""Introduce: who the bot is, in its one fixed line (ADR 0002 S3). The line
is the platform's to keep — the model only picks the tool, never the words."""
from __future__ import annotations

from ..core.plugin import Outcome, Plugin

TOOL = {
    "name": "introduce",
    "description": "对方问你是谁、叫什么名字、能做什么、会什么、有什么功能，或让你介绍一下自己时用。"
                   "这个由你固定的那句话来答，不要自己编会什么、不会什么。",
    "input_schema": {"type": "object", "properties": {}},
}
RULE = "问你是谁、能做什么、让你介绍自己，选 introduce；"


def _run(bot, decision, job):
    return Outcome(raw=bot.intro)


PLUGIN = Plugin(name="introduce", tool=TOOL, rule=RULE, handler=_run)
