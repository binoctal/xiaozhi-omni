"""Status: how the work stands (ADR 0002 S3). What is being made is the
queue's to know — the model only routes the question here."""
from __future__ import annotations

from ..core.plugin import Outcome, Plugin
from . import sing as singing

TOOL = {
    "name": "task_status",
    "description": "对方问你在忙什么、正在做什么、手上的事怎么样了、还要多久、好了没时用："
                   "进度、状态、练得怎么样了。你正在做的事只有它知道，不要凭印象答。",
    "input_schema": {
        "type": "object",
        "properties": {
            "song": {"type": "string",
                     "description": "对方问的是某一首歌时（某首歌怎么样了、练好没、点了怎么还没唱），"
                                    "填那首歌的歌名，原样照抄，不带书名号。没点名哪首歌就不填。"},
        },
    },
}
RULE = "问你正在忙什么、某件事的进度，选 task_status，问的是某首歌就把歌名填进 song；"


def _run(bot, decision, job):
    raw, audio, ordered = singing.status(bot, decision, job)
    if audio is not None:  # a made song goes out with its line, unfiltered
        return Outcome(text=raw, audio=audio, ordered=ordered)
    return Outcome(raw=raw, ordered=ordered)  # an accepted order still uses the cooldown


PLUGIN = Plugin(name="status", tool=TOOL, rule=RULE, handler=_run)
