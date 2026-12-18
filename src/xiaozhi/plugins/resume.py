"""Resume: pick up what did not get done (ADR 0002 S3)."""
from __future__ import annotations

from ..core.plugin import Outcome, Plugin
from . import sing as singing

TOOL = {
    "name": "task_resume",
    "description": "对方让你继续、接着来、再来一次、重试时用：说的是你手上没做成的事，比如某首歌没唱成、卡住了。"
                   "刚唱完一首对方说再唱一遍，那是点歌，选 sing。",
    "input_schema": {"type": "object", "properties": {}},
}
RULE = "让你接着做没做成的事、再来一次，选 task_resume；"


def _run(bot, decision, job):
    return Outcome(raw=singing.resume(bot, job))


PLUGIN = Plugin(name="resume", tool=TOOL, rule=RULE, handler=_run)
