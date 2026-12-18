"""Pat: the WeChat pat-a-pat, done for real (live ask 2026-12-16 17:49).

Someone says 拍一下老王 and the bot used to have no such limb — the model
stretched call(点名) around it and narrated instead of patting (the first
draft was even recalled as 阴阳). This tool is that limb: right-click the
member's newest avatar, click the menu's Tickle. A pat carries no words of
its own; `say` adds the words the pat cannot (user idea 2026-12-17): sent
only after the pat landed, so a miss never speaks for a pat that didn't
happen. On a miss the bot says so plainly instead of pretending it patted."""
from __future__ import annotations

import logging

from ..actuator import ActuatorError, OpenChatError
from ..core.plugin import Outcome, Plugin

log = logging.getLogger(__name__)

TOOL = {
    "name": "pat",
    "description": "拍一拍群里的某个人：有人让你「拍一下/拍一拍」谁，或者明确要你去拍谁，用这个。"
                   "拍一拍是微信的那个拍一拍动作，不是点名也不是传话——点名叫人用 call，别用这个。",
    "input_schema": {
        "type": "object",
        "properties": {
            "who": {"type": "string", "description": "要拍的那个人。能从上下文对上具体是谁就填那个人的群昵称；"
                                                    "对不上就照原话填，系统去群里找这个人。"},
            "say": {"type": "string", "description": "拍完想跟的那句话（可选）。拍一拍本身不带字，要捎话就填这里，"
                                                    "比如拍人来开会时喊一声；不填就是安静地拍一下。"},
        },
        "required": ["who"],
    },
}
RULE = "要拍一拍谁（拍一下、拍一拍某人——微信的拍一拍动作），选 pat，不是点名；要捎句话就填 say，"


def _run(bot, decision, job):
    # '群主' style references resolve the same way call does: platform-side,
    # and a name that matches nobody is reported, never faked.
    who = bot._resolve_target(job.group, decision.who) or decision.who
    try:
        bot.act.open_chat(job.group)
        bot.active_group = job.group  # the OCR fallback reads this chat next
        ok = bot.act.pat_member(who)
    except (ActuatorError, OpenChatError) as e:
        log.warning("pat of %r in %r failed: %s", who, job.group, e)
        ok = False
    say = (getattr(decision, "say", "") or "").strip()
    if ok:
        log.info("pat: patted %r in %r", who, job.group)
        # quiet only when nothing follows: the pat itself answers the @, and
        # a following word rides on that same settlement, not a new reply
        if say:
            return Outcome(raw=say, settled=True, label="pat")
        return Outcome(quiet=True, settled=True, label="pat")
    log.info("pat of %r in %r missed", who, job.group)
    return Outcome(raw=f"想拍{decision.who}，没拍成——往上翻了翻也没见TA说话，我找不着人。",
                   label="pat-miss")


PLUGIN = Plugin(name="pat", tool=TOOL, rule=RULE, handler=_run)
