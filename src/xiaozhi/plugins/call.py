"""Call: relay a message to another member with a real @ (ADR 0002 S3)."""
from __future__ import annotations

import logging

from ..core.plugin import Outcome, Plugin

log = logging.getLogger(__name__)

TOOL = {
    "name": "call",
    "description": "要在群里@另一个人时用：点名让他接话或应战、叫他过来、替他带句话、让他看看什么。"
                   "想让某个具体的人看到你的话，就真@他——只在文字里写他的名字，他收不到提醒。"
                   "拍一拍/拍一下谁不归这个管——那是微信的拍一拍动作（pat），不是点名。"
                   "没有要点名的具体的人，不用这个。",
    "input_schema": {
        "type": "object",
        "properties": {
            "who": {"type": "string", "description": "要@的那个人。能从上下文对上具体是谁就填那个人的群昵称；"
                                                    "只是称呼或身份（如“群主”）就对不上具体的人，照原话填，"
                                                    "系统会去群里找具体是谁，找不到就不@，只把话说了。"},
            "text": {"type": "string", "description": "@他之后你说的话，一两句，把要点带到。"
                                                      "原话难听就说平和些，不添油加醋，不替人数落人。"},
        },
        "required": ["who", "text"],
    },
}
RULE = "要点名某个具体的人——让他接话、应战、看某样东西、带话或转问，选 call；"


def _run(bot, decision, job):
    # '群主' is key information, not a person: the platform resolves the
    # reference (owner lookup / recent speakers) and never types a fake @
    # for a name that matches nobody (user 2026-12-15).
    who = bot._resolve_target(job.group, decision.who)
    if who is None:
        log.info("call to %r resolved to nobody in %r; saying it without an @",
                 decision.who, job.group)
    return Outcome(raw=decision.text, to=who, label="call")


PLUGIN = Plugin(name="call", tool=TOOL, rule=RULE, handler=_run)
