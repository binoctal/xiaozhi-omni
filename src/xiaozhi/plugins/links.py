"""Links: read a web page the asker pointed at (ADR 0002 S3 — the first
feature the ADR ordered into plugins)."""
from __future__ import annotations

from .. import links
from ..core.plugin import Outcome, Plugin

NO_LINK = ("没看到链接，把网址发我", "链接呢，发一下网址")
LINK_UNREADABLE = ("这个打不开", "这个网页我打不开")

TOOL = {
    "name": "read_link",
    "description": "对方发了一个网页链接让你看、让你看看这个网址、讲讲这个网页，或引用一条链接消息问这是什么时用。"
                   "你自己打不开网页，只有这个能让你读到。对方只是发了链接、没让你看，不用这个。",
    "input_schema": {"type": "object", "properties": {}},
}
RULE = "在说一个网页链接、让你看看这个网址，选 read_link；"


def _run(bot, decision, job):
    return Outcome(raw=answer(bot, job))


def answer(bot, job) -> str:
    """Read the page asked about, or say plainly that it cannot be opened."""
    url = links.find_url(job.question) or job.quoted_url
    if not url:
        return bot.rng.choice(NO_LINK)
    page = links.read(url)
    if page is None:
        return bot.rng.choice(LINK_UNREADABLE)
    return bot.brain.read_link(job.asker, job.question, url, page, bot.context_for(job))


PLUGIN = Plugin(name="link", tool=TOOL, rule=RULE, handler=_run)
