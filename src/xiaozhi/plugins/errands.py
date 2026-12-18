"""Errands: look things up, write things down (ADR 0002 S3 — the web search
and the draft both route through here)."""
from __future__ import annotations

import logging
import time

from .. import websearch
from ..core.plugin import Outcome, Plugin

log = logging.getLogger(__name__)

ERRAND_AGAIN = ("歇会儿再问", "等会儿再问我吧")

TOOL = {
    "name": "errand",
    "description": "对方让你查一件你不知道或近期才有的事（查资料、搜一下、最新的消息是多少），"
                   "或让你写一段东西、想一段话时用。天气、新闻、比分、股价、今天几号这类实时问题"
                   "也一律用这个且 search 填 true：你拿不到当下数据，只能查。"
                   "只是闲聊、问你自己会什么，不用这个。",
    "input_schema": {
        "type": "object",
        "properties": {
            "search": {"type": "boolean", "description": "要上网查最新的消息、实时数据填 true；只是让你写一段、想一段话填 false"},
            "text": {"type": "string", "description": "要查或要写的事，照对方的意思写清楚一句话"},
        },
        "required": ["search", "text"],
    },
}
RULE = "让你查资料、搜最新的消息，或写一段东西、想一段话，选 errand；"


def _run(bot, decision, job):
    hard = bot.s.section("errands").get("max_chars", 300)
    return Outcome(raw=answer(bot, decision, job), hard_chars=hard)


def answer(bot, decision, job) -> str:
    if job.errand_answer:
        # a send that failed put this job back in line: the pace was paid
        # and the answer made — the same ask is not looked up twice
        return job.errand_answer
    if not bot.errands.allow(job.asker, time.time()):
        log.info("errand for %r denied: over the per-person pace", job.asker)
        return bot.rng.choice(ERRAND_AGAIN)
    findings = ""
    if decision.search:
        # Live facts are looked up, never invented (user directive
        # 2026-12-14): an incognito-browser Bing search runs first; when
        # it comes back empty the model falls back to its server-side
        # search, and only a double miss is answered with 没查到.
        try:
            findings = websearch.search(decision.text) or ""
        except Exception as e:  # a lookup must never kill the reply
            log.warning("bing search failed: %s", e)
        # both outcomes are logged: an empty one is indistinguishable from
        # a broken lookup otherwise (live case 2026-12-14 18:57: the bot
        # said "搜索那边给挡住了" and nothing in the log said why)
        log.info("bing: %d chars for %r", len(findings), decision.text[:40])
    job.errand_answer = bot.brain.errand(job.asker, decision.text, decision.search,
                                         bot.context_for(job), findings=findings)
    return job.errand_answer


PLUGIN = Plugin(name="errand", tool=TOOL, rule=RULE, handler=_run)
