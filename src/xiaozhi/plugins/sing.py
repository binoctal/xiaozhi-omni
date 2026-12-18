"""Sing: the song plugin (ADR 0002 S3 — migrated last of all features,
as the ADR ordered; the domain moved off the bot in S4b). The melody
table, the cover queue and every fixed line about a song live here."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from .. import cover
from ..core.job import Job
from ..core.plugin import Outcome, Plugin

log = logging.getLogger(__name__)

IDLE_LINES = ("现在手里没活儿，闲着呢", "这会儿没在忙什么")
STATUS_LINE = "在练{songs}"  # {songs}: one 《歌》（谁点的，怎么样） per song
# Asked how one song stands (the song named in the question). The wait said
# is the shape being made: an excerpt is quick, a whole song takes a while.
STATUS_MAKING = "{song}还在练，一般一两分钟"
STATUS_MAKING_WHOLE = "{song}还在练，整首要练十来分钟"
STATUS_TO_SING = "{song}练好了，马上就唱"
STATUS_SUNG = "{song}刚才唱过了呀"
STATUS_READY = "{song}练好了，这就唱"  # made and never sung here: sung with the line
STATUS_FAILED = ("{song}没练成，想听就说再来一次", "{song}试了两回都没成，先不唱这首了")
STATUS_TURNED_DOWN = "{song}没唱好，先不唱这首了"
STATUS_UNKNOWN = "{song}这首没在练，想听就点"
RESUME_AGAIN_OWN = "好，{song}再练一遍，练好就唱"
RESUME_AGAIN_OTHER = "好，{song}是{asker}点的，我再练一遍，练好就唱"
RESUME_GOING = "{song}还在练着，练好就唱"
RESUME_GIVEN_UP = "{song}试了两回都没练成，先不唱这首了"
RESUME_NONE = ("现在没有能接着来的，想听哪首直接点", "手上没有卡着的活儿")

SONG_ACKS = (
    "收到，{song}，稍等",
    "{song}，等着",
    "好，{song}，这就去练",
)
SONG_ACKS_UNNAMED = ("收到，稍等", "好，这就去练")  # QQ did not say the song's name in time
ADAPT_ACKS = ("收到，改编{song}，这就去练", "{song}的改编版，等着，一般一两分钟")
SONG_NO_SONG = "这首不会唱"
SONG_FULL = "前面还有歌没唱完，等会儿再点"
SONG_READY = "{song}，唱好了"
SONG_FAILED = "{song}没唱成，{why}"
SONG_UNNAMED_ASK = ("想听哪首，说个歌名吧", "点个歌名呗")  # asked to sing, no song named, nothing rehearsed


def cover_failure(reason: str) -> str:
    """Why a cover could not be made, in words for the group. The real reason
    stays in the log and the operator's alert."""
    for mark, words in (
            ("turned down on review", "这回没唱好"),
            ("content screen", "群里不好唱"),
            ("no such song", "这首不会唱"),
            ("no suitable bilibili source", "没找到合适的版本"),
            ("no singing", "没找到带歌声的版本"),
            ("in sync", "这遍没唱准"),
            ("chorus", "没找到好唱的一段"),
            ("did not finish", "超时没做完")):
        if mark in reason:
            return words
    return "出了点问题"


TOOL = {
    "name": "sing",
    "description": "对方想听你唱歌时用：点歌、来一首、唱一个、翻唱、报一个歌名让你唱、问你敢不敢唱某首、"
                   "让你改编歌词重唱（换年份、换主题、现编词）。"
                   "只唱真实存在、有原唱的歌。改编时 title 必须填那首真实存在的原歌名，"
                   "别把改编后的名字当歌名（live 2026-12-15 16:17：“改编唱成2026年的第一场雪”被当成了"
                   "点一首叫《2026年的第一场雪》的歌）；改编只唱一段，whole 不用管。",
    "input_schema": {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "歌名，可带歌手，如“稻香”“周杰伦的稻香”。只写歌名和歌手，"
                                                        "不带“来一首”“吧”这类话。对方没说歌名、只让你随便唱时留空。"
                                                        "改编时这里填原歌名，改编要求写在 adapt。"},
            "whole": {"type": "boolean", "description": "只有对方明确要完整版才 true：说“整首”“完整的”“从头唱到尾”"
                                                         "“不要只唱一段”这类。普通点歌留 false，只唱一段副歌。"
                                                         "改编版只有一段，恒 false。"},
            "adapt": {"type": "string", "description": "对方要你改编歌词再唱时填：一句话说清改什么、改完大概唱什么，"
                                                        "如“年份改成2026”“改成感谢群主们的词”。"
                                                        "普通点歌、翻唱原曲时必须留空。"},
        },
    },
}
RULE = "想听你唱歌就选 sing；"


def _run(bot, decision, job):
    text, audio, ordered = sing(bot, decision.title, job, decision.whole,
                                decision.brief)
    return Outcome(text=text, audio=audio, ordered=ordered)


def sing(bot, title: str, job: Job, whole: bool = False,
         brief: str = "") -> tuple[str | None, str | None, bool]:
    """Sing what was asked — the verse excerpt unless the whole song was
    asked for in so many words. An adaptation ask (brief) goes straight to
    the cover queue as its own request: the words are rewritten on the same
    melody and sung as a verse excerpt. The melody table first (rehearsed,
    cheap); a song it does not have gets a cover made to order; no song
    named, a rehearsed one is picked — or the asker is asked to name one.
    The third value says a cover was taken (it uses the song cooldown)."""
    from ..melody import SONGS, find_song

    if brief:
        if not title:
            return bot.rng.choice(SONG_UNNAMED_ASK), None, False
        if not bot.covers_enabled:
            return SONG_NO_SONG, None, False
        text, audio_path = order_cover(bot, title, "", job, brief=brief)
        return text, audio_path, True
    if not title:
        rehearsed = [s.name for s in SONGS.values() if s is not None]
        if not rehearsed:
            return bot.rng.choice(SONG_UNNAMED_ASK), None, False
        title = bot.rng.choice(rehearsed)
    # A melody-table track is the toy rendition. It never stands in when a
    # real cover exists, and a whole-song ask can never be one (live
    # 2026-12-14 20:40: "完整七里香歌曲" hit a 27-note table entry dropped in
    # by hand and the group got 15s of noise instead of the made cover).
    made = (cover.cached(title, "", bot.covers.root, whole)
            or cover.cached(title, "", bot.covers.root, not whole)) \
        if getattr(bot, "covers_enabled", False) else None
    track = None if (whole or made is not None) else find_song(title)
    if track is not None:
        return None, str(bot.audio.sing_song(track.name)), False
    if not bot.covers_enabled:
        return SONG_NO_SONG, None, False
    text, audio_path = order_cover(bot, title, "", job, whole)
    return text, audio_path, True


def resume(bot, job: Job) -> str:
    """Resume the failed or expired cover this group is asking about."""
    outcome, song, alt, asker = bot.covers.resume(job.group or bot.groups[0],
                                                  job.asker, act=bot.live)
    if outcome == "full":
        return SONG_FULL
    named = ""
    if song:
        try:
            named = cover.named_now(song, alt)  # both readings, as render asked
        except cover.CoverError:
            pass
    shown = cover.shown(named) if named else song
    if outcome == "again":
        if not asker or asker == job.asker:
            return RESUME_AGAIN_OWN.format(song=shown)
        return RESUME_AGAIN_OTHER.format(song=shown, asker=asker)
    if outcome == "going":
        return RESUME_GOING.format(song=shown)
    if outcome == "given up":
        return RESUME_GIVEN_UP.format(song=shown)
    return bot.rng.choice(RESUME_NONE)


def titled(bot, title: str) -> str:
    """A queue's title said by the book rules. The model reads titles as
    it hears them ('稻香 周杰伦'); only the name goes inside the brackets
    and the singer stands outside them."""
    return cover.shown(title) if len(title.split()) >= 2 else f"《{title}》"


def status(bot, decision, job: Job) -> tuple[str | None, str | None, bool]:
    """How its work stands, read from the queue and said as it is. The
    model used to be told this in a hint and to put it in its own words;
    a song already made was then still said to be practising (live
    2026-12-13 19:27). What it is doing is the platform's to know.

    A song named in the question is answered for that song, and one made
    but never sung here is sung with the answer (live 2026-12-14 10:43:
    "我之前点的歌曲神话怎么样了" got "这会儿没在忙什么" — the song had
    failed the night before, been made after a fix and left in the
    library). Returns (line, cover to sing now, a cover was taken)."""
    group = job.group or bot.groups[0]
    if decision.title.strip():
        return song_status(bot, decision.title.strip(), group)
    mine = bot.covers.in_the_making(group)
    line = (STATUS_LINE.format(songs="、".join(
        f"{titled(bot, title)}（{asker}点的，{'练好了，马上就唱' if made else
         '还在练，整首要练十来分钟' if whole else '还在练，一般一两分钟'}）"
        for title, asker, made, whole in mine)) if mine else bot.rng.choice(IDLE_LINES))
    lately = bot.covers.lately(group)
    hard_chars = bot.s.section("reply").get("hard_chars", 120)
    said = []
    for title, asker, tries in lately:
        part = f"{titled(bot, title)}（{asker}点的，{'试了两回没成' if tries >= 2 else '刚才没练成，想听就说再来一次'}）"
        if len(line + "；" + "、".join(said + [part])) > hard_chars:
            break
        said.append(part)
    if said:
        line += "；" + "、".join(said)
    return line, None, False


def song_status(bot, title: str, group: str) -> tuple[str | None, str | None, bool]:
    """How one song stands for this group. Being made or sung here
    lately, the queue's word is final. Otherwise a cover that is made and
    may be sung is sung: whoever asks how it stands has not heard it.
    Asking is not ordering — nothing is lined up here."""
    song = titled(bot, title)
    state = bot.covers.whereabouts(title, group)
    if state is not None:
        if state[0] == "making":
            line = (STATUS_TO_SING if state[2]
                    else STATUS_MAKING_WHOLE if state[3] else STATUS_MAKING)
            return line.format(song=song), None, False
        if state[0] == "sent":
            return STATUS_SUNG.format(song=song), None, False
    made = bot.covers.ready_song(title) if bot.covers_enabled else None
    if made is not None:
        return STATUS_READY.format(song=cover_name(bot, made) or song), str(made), True
    if state is not None:
        if state[0] == "turned down":
            return STATUS_TURNED_DOWN.format(song=song), None, False
        return STATUS_FAILED[1 if state[2] >= 2 else 0].format(song=song), None, False
    before = (cover.known_failure(title, "", bot.covers.root, time.time())
              if bot.covers_enabled else "")
    if before:
        return SONG_FAILED.format(song=song, why=cover_failure(before)), None, False
    return STATUS_UNKNOWN.format(song=song), None, False


def cover_name(bot, song: Path) -> str:
    """'韩红的《神话》' as the render wrote the song down; "" when it
    left nothing to read."""
    try:
        named = json.loads((song.parent / "report.json").read_text()).get("song", "")
    except (OSError, ValueError, AttributeError):
        return ""
    return cover.shown(named) if named else ""


def hint(bot, job: Job) -> str:
    """What the model cannot know: a song of its own is being made for
    this group, or made and about to be sung. Asked how it goes, it
    answers from this instead of inventing (live 2026-12-13 19:27: a
    finished cover was said to be still being practised)."""
    mine = bot.covers.in_the_making(job.group)
    lately = bot.covers.lately(job.group)
    if not mine and not lately:
        return ""
    hint = "【提醒】"
    if mine:
        hint += ("你自己正有为这个群练的歌："
                 + "；".join(f"《{title}》（{asker}点的，{'练好了，马上就唱' if made else
                             '还在练，整首要练十来分钟' if whole else '还在练，一般一两分钟'}）"
                             for title, asker, made, whole in mine)
                 + "。他问到这首歌的进度，就照这个说一两句；不说具体还差几分钟，不要再点一遍歌。")
    if lately:
        hint += ("最近没练成的歌："
                 + "；".join(f"《{title}》（{asker}点的，{'试了两回没成' if tries >= 2 else '刚才没练成'}）"
                             for title, asker, tries in lately)
                 + "。")
    return hint + "他让继续、再来一次，就选 task_resume。"


def order_cover(bot, title: str, alt: str, job: Job,
                whole: bool = False, brief: str = "") -> tuple[str | None, str | None]:
    """Take a song request — the excerpt unless the whole song is asked
    for, or an adaptation when `brief` says what the new words should be
    (always the verse excerpt). Returns the text to answer with, or the
    finished cover to send now. The catalog is asked for the song's name
    first, so it is said right (艾辰的《错位时空》), and a song it does not
    have is declined on the spot instead of promised and then failed."""
    try:
        named = cover.named_now(title, alt)  # "" when QQ does not answer in time
    except cover.CoverError as e:
        log.info("cover: no song for %r from %r in %r: %s", title, job.asker, job.group, e)
        return SONG_NO_SONG, None
    # A dry run must not start a render it would never deliver.
    outcome = (("queued", "") if not bot.live else
               bot.covers.submit(title, alt, job.group or bot.groups[0], job.asker,
                                 whole, brief, named=named))
    log.info("cover %s: %r for %r in %r (%s)", outcome[0], title,
             job.asker, job.group, outcome[1])
    if outcome[0] == "cached":
        return None, outcome[1]
    if outcome[0] in ("queued", "joined", "holding"):
        # what was typed is not said back: its marks could fall in the wrong place
        acks = ADAPT_ACKS if brief else SONG_ACKS
        return (bot.rng.choice(acks).format(song=cover.shown(named)) if named
                else bot.rng.choice(SONG_ACKS_UNNAMED)), None  # named when it lands
    if outcome[0] == "full":
        return SONG_FULL, None
    if outcome[0] != "failed before":
        log.warning("cover: unknown outcome %r for %r", outcome, title)
    return SONG_FAILED.format(song=cover.shown(named) if named else title,
                              why=cover_failure(outcome[1])), None


def settle(bot) -> None:
    """Act on what the cover queue has finished: deliver it, explain why
    there is nothing to deliver, or ask the operator to listen first."""
    for req, verdict in bot.covers.settle():
        song = cover.cached(req.query, req.alt, bot.covers.root, req.whole)
        named = cover_name(bot, song) if song is not None else ""
        if not named and song is None:  # failed before a report: QQ still knows the name
            said = cover.named_now(req.query, req.alt)
            named = cover.shown(said) if said else ""
        title = named or req.query
        # One delivery per group, to whoever asked there first: the same
        # cover would otherwise play twice over in one chat.
        first: dict[str, str] = {}
        for w in req.waiters:
            if w["asker"]:
                first.setdefault(w["group"], w["asker"])
        waited = list(first.items())
        if verdict == "review":
            bot._alert("翻唱待审", f"{title}做好了，先听一听：{song}。点头后自动发到点歌的群："
                       f"python -m xiaozhi.cover approve {song.parent.parent.name}")
        elif verdict == "ready" and song is not None:
            log.info("cover ready for %r: %s", waited, song)
            for group, asker in waited:
                bot.pending.append(Job(asker, "cover", SONG_READY.format(song=title),
                                        group=group, audio=str(song)))
        elif verdict == "failed":
            log.error("cover failed for %r: %r: %s", waited, req.query, req.reason)
            for group, asker in waited:
                bot.pending.append(Job(
                    asker, "notice", SONG_FAILED.format(song=title, why=cover_failure(req.reason)),
                    group=group))
            bot._alert("翻唱失败", f"{title}：{req.reason or '没有返回原因'}")
        else:
            log.error("cover %s for %r: %r (%s)", verdict, waited, req.query, song)
            bot._alert("点歌没发出去" if verdict == "expired" else "翻唱异常",
                       f"{title}{verdict}，点歌的群没收到：{song}")


PLUGIN = Plugin(name="sing", tool=TOOL, rule=RULE, handler=_run)
