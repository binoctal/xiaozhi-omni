"""Watch: the video plugin (ADR 0003 stage 1 — watch a video the group
pointed at and talk about it there; no site visit, no login, nothing posted)."""
from __future__ import annotations

import logging
import threading

from .. import cover, links, watch
from ..core.job import Job
from ..core.plugin import Outcome, Plugin

log = logging.getLogger(__name__)

ACKS = ("在看，稍等", "我看一下，等我说", "收到，去看看")
NO_LINK = ("链接呢，发一下视频网址", "没看到视频链接，发我一下")
NOT_A_VIDEO = ("这个不是B站视频，我看不了", "只看得懂B站的视频链接")
FAILED = "这个视频没看成，链接再发一次试试"
TOO_LONG = "这个太长了，先不看了"

# One watch at a time, and never two over the same download: the errand is
# sized to stay in the background (ADR 0003's crawl).
_lock = threading.Lock()


def _run(bot, decision, job):
    return Outcome(raw=answer(bot, job))


def answer(bot, job) -> str:
    """Take the video the asker pointed at, or say plainly that there is
    nothing here to watch. The talk itself lands when the watch is done."""
    if not watch._CONFIG["enabled"]:
        return bot.rng.choice(NOT_A_VIDEO)
    url = watch.find_bili(job.question) or (
        watch.find_bili(job.quoted_url) if job.quoted_url else None)
    if url:
        threading.Thread(target=_watch_and_say, args=(bot, url, job),
                         daemon=True, name="watch").start()
        return bot.rng.choice(ACKS)
    # some other page was pointed at: that is a link the plugin cannot open,
    # not a missing link
    if links.find_url(job.question) or job.quoted_url:
        return bot.rng.choice(NOT_A_VIDEO)
    return bot.rng.choice(NO_LINK)


def _watch_and_say(bot, url: str, job: Job) -> None:
    """Watch in the background, then say what it saw — to the group that
    asked. A failure is said too: the asker was told to wait."""
    with _lock:
        try:
            seen = watch.watch(url, bot.covers.root, cover.TOOLCHAIN.whisper)
        except watch.WatchError as e:
            log.info("watch failed for %r in %r: %s", url, job.group, e)
            line = TOO_LONG if "over the" in str(e) else FAILED
            bot.pending.append(Job(job.asker, "notice", line, group=job.group))
            return
    try:
        said, still = bot.brain.comment_on_video(
            job.asker, job.question, bot.context_for(job), seen)
    except Exception:
        log.exception("watched %r but could not talk about it", url)
        bot.pending.append(Job(job.asker, "notice", FAILED, group=job.group))
        return
    bot.pending.append(Job(job.asker, "watch", said, group=job.group, image=still))


TOOL = {
    "name": "watch",
    "description": "对方发了一个B站视频链接让你看看、讲讲这个视频、问你视频里说了什么时用。"
                   "你自己打不开视频，只有这个能让你看到。对方只是发了链接、没让你看，不用这个。",
    "input_schema": {"type": "object", "properties": {}},
}
RULE = "发来视频链接、让你看看这个视频，选 watch；"

PLUGIN = Plugin(name="watch", tool=TOOL, rule=RULE, handler=_run)
