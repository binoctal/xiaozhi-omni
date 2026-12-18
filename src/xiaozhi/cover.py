"""AI cover pipeline: what makes a cover acceptable, enforced in code.

A cover is ONE lead vocal in the bot's own voice over the original backing.
Two shapes: the opening verse by default, the whole song when asked for in
so many words (user calls: 2026-12-14 一律唱整首 for the asker who says so;
2026-12-15 不唱副歌，唱主歌 — the verse is the excerpt). Four rules, and
each one is measured on the rendered file so a regression fails the render
instead of reaching a group:

1. Lead only. Backing harmonies are stripped before the voice conversion;
   otherwise every harmony layer comes out in the bot's voice and the lead
   sounds doubled.
2. In sync. Vocal and backing are cut at the same instant, and the lag between
   them is measured in the mix and must stay under MAX_SYNC_ERROR.
3. Whole song. First line to the last, a little context before the first.
4. Clearly sung. The converted vocal is transcribed next to the original
   lead; the conversion's take is a lottery, and a garbled one (神话, live
   2026-12-14: 错字率 0.43 against 0.13 for a good take) is made again.
5. The machine's "clearly sung" is whisper hearing every word; the operator's
   is "does it glide, does it sound like her". Where they part ways even past
   the give-up line, the take is finished and left in pending for the ear —
   the render still fails, so it is never sung unheard (七里香, 2026-12-15:
   CER 0.90 refused, the operator passed it).

Only a mix that passes every check is named ``cover.wav`` / ``full.wav``; a
mix the machine cannot clear is finished anyway and waits for the operator.
"""
from __future__ import annotations

import http.cookiejar
import json
import logging
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("cover")

VOICE = "zh-CN-XiaoxiaoNeural"
# How much room the first sung line gets before it; the conversion renders
# the very head of its input worse, and this head falls on the intro music.
HEADROOM = 0.3
# An excerpt opens on its entry line's breath: the mix starts rolling just
# before the first word, never on it. HEADROOM == PREROLL keeps the opening
# at the head of the cut.
PREROLL = 0.3
# How much of the opening verse an excerpt sings before the chorus would
# climb out of the timbre's plain range (user call 2026-12-15: 不唱副歌，
# 唱主歌 — the chorus's top notes were where the conversion faltered).
VERSE_SECONDS = 42.0
# Seed-VC over one long pass drifts: past ~80s the timbre slides into breathy
# falsetto (live 2026-12-15, 七里香: the first 80s fine, nothing singable
# after). A fresh anchor every stretch of this length holds it.
SEGMENT_SECONDS = 30.0
FADE = 1.0
# Largest vocal/backing lag a mix may carry (seconds).
MAX_SYNC_ERROR = 0.04
# The voice conversion may sit a little before or after the original singer:
# three renders on 2026-12-13 read 20-70 ms. This is the most it may.
MAX_CONVERSION_DRIFT = 0.12
# A window's correlation peak counts only when it is this high and this far
# above its runner-up; 3 s windows every 1.5 s.
MIN_PEAK = 0.6
MIN_MARGIN = 0.3
MIN_SYNC_WINDOWS = 2
WINDOW_SECONDS = 3.0
HOP_SECONDS = 1.5
# The mix's limiter delays everything by its look-ahead; at most this much is
# looked for when the backing is subtracted from the mix.
MAX_LATENCY = 0.012
# On the loudness scale an onset is read on, nothing quieter than this share
# of the signal's loudest frame exists. Between the lines of a ballad the
# stems are silent, and there the step out of digital silence into a trace of
# noise is the largest onset in the whole signal: on 神话 (live 2026-12-13
# 20:11) it decided every window that spanned the end of a pause, and in
# place singing read 0.4 s late. The loudest frame, not a percentile: in a
# sparse signal a percentile is silence itself.
NOISE_FLOOR = 3e-4
# The lead stem must still be most of the vocal stem; anything weaker means
# the separator handed back the harmony layer as "lead".
MIN_LEAD_CORRELATION = 0.5
MIN_LEAD_GAIN_DB = -6.0
# A source between these lengths is a whole song, not a clip or a medley.
SOURCE_SECONDS = (150, 420)

from .config import BOT_HOME, ROOT as _REPO_ROOT

_BOT_HOME = str(BOT_HOME)
_REPO = str(_REPO_ROOT)
_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")


class CoverError(RuntimeError):
    """A rule was broken, or the pipeline could not run."""


@dataclass(frozen=True)
class Toolchain:
    demucs: str = f"{_BOT_HOME}/diffsinger/demucs-venv/bin/demucs"
    seedvc_python: str = f"{_BOT_HOME}/diffsinger/demucs-venv/bin/python"
    seedvc_dir: str = f"{_BOT_HOME}/seed-vc"
    # Bot's own TTS voice at three pitches, covering the whole vocal range.
    reference: str = f"{_BOT_HOME}/tmp/qilixiang/ref-xiaoxiao-full.wav"
    tts_python: str = f"{_REPO}/.venv/bin/python"
    separator: str = f"{_BOT_HOME}/diffsinger/sep-venv/bin/audio-separator"
    separator_models: str = f"{_BOT_HOME}/models/sep"
    lead_model: str = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
    torch_home: str = f"{_BOT_HOME}/.torch"
    work_root: str = f"{_BOT_HOME}/tmp/covers"
    # whisper-small, judge of Rule 4; absent, the rule is skipped with a log
    whisper: str = os.environ.get(
        "XIAOZHI_WHISPER",
        str(Path.home() / ".cache/huggingface/hub/models--Systran--"
        "faster-whisper-small/snapshots/"
        "536b0662742c02347bc0e980a01041f333bce120"))


TOOLCHAIN = Toolchain()
_STEM_ENV = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
# Every model is already on disk. A render must never wait on a model hub:
# 2026-12-13 huggingface.co resolved to a bogus address and the separation
# stage sat in a connection attempt for minutes with the GPU idle.
_HUB_ENV = {**_STEM_ENV, "HF_HUB_OFFLINE": "1",
            "HF_ENDPOINT": "https://hf-mirror.com", "CUDA_VISIBLE_DEVICES": "0"}
# A stage that overruns its deadline is a failure, never a hang: the bot's
# answer to a song request waits on this. Whole songs, not verse excerpts
# (measured 2026-12-14 on a 4:37 source: separate 33s, lead split 158s, so
# both of those and the conversion, which runs ~1.7s per second of song,
# get room that scales with the job).
DEADLINE = {"download": 900.0, "demucs": 600.0, "lead": 600.0, "convert": 1200.0,
            "mix": 300.0, "tts": 120.0, "stitch": 120.0}


def _run(argv: list[str], env: dict[str, str], stage: str,
         cwd: str | None = None) -> None:
    try:
        subprocess.run(argv, check=True, capture_output=True, env=env,
                       timeout=DEADLINE[stage], cwd=cwd)
    except subprocess.TimeoutExpired:
        raise CoverError(
            f"stage {stage!r} did not finish within {DEADLINE[stage]:.0f}s") from None
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or b"")[-300:].decode("utf8", "replace").strip()
        if len(tail) < 40:  # 'ERROR:' with nothing after it (yt-dlp, live 2026-12-13)
            tail += " " + (e.stdout or b"")[-300:].decode("utf8", "replace").strip()
        raise CoverError(f"stage {stage!r} failed ({e.returncode}): {tail}") from None


# ---------- lyrics and plan ----------

def norm_line(text: str) -> str:
    return re.sub(r"[\s，。？！,.?!]", "", text)


def parse_lrc(lrc: str) -> list[tuple[float, str]]:
    """Timed lyric lines: (seconds, text), without metadata and interjections."""
    out = []
    for line in lrc.split("\n"):
        m = re.match(r"\[(\d+):(\d+(?:\.\d+)?)\](.*)", line.strip())
        if m:
            t = int(m.group(1)) * 60 + float(m.group(2))
            text = m.group(3).strip()
            if not text or len(norm_line(text)) < 4:
                continue
            # QQ opens its LRC with credit lines, not sung ones —
            # '[00:00.00]七里香 - 周杰伦 (Jay Chou)' and '[00:06.93]词：方文山'
            # read as the first lyrics dragged the excerpt's opening 18s of
            # intro music into the verse and put the mix's start before the cut
            # (live 2026-12-15). A "name - name" or "词：name" credit at the
            # head is never sung.
            if t < 30.0 and (re.search(r"\s-\s", text)
                             or re.match(r"^[一-鿿]{1,4}[：:]\s*\S", text)):
                continue
            out.append((t, text))
    if len(out) < 10:
        raise CoverError("LRC too sparse")
    return out


def find_chorus(lines: list[tuple[float, str]]) -> tuple[int, int]:
    """Return (warmup_idx, chorus_idx). The chorus is the first group of lines
    whose text repeats later in the song; the line before it is the warmup."""
    seen: dict[str, int] = {}
    repeated: set[int] = set()
    for i, (_t, text) in enumerate(lines):
        key = norm_line(text)
        if key in seen:
            repeated.add(seen[key])
            repeated.add(i)
        else:
            seen[key] = i
    idxs = sorted(repeated)
    for start in idxs:
        if len([j for j in idxs if start <= j <= start + 6]) >= 3:
            return max(0, start - 1), start
    raise CoverError("no repeated lines — cannot locate a chorus")


@dataclass(frozen=True)
class Cut:
    """What to take out of the source, in source seconds."""
    start: float        # the first kept line begins here, less a little context
    end: float          # the last kept line, plus room for its tail
    entry: float | None = None  # an excerpt only: where its opening line sits

    @property
    def mix_start(self) -> float:
        """Where the cover begins on the cut's own timeline: the whole cut for
        the whole song, PREROLL before the entry line for an excerpt. Clamped
        at 0: an entry line at the very head of the cut has no room to preroll
        in, and a float tail (-1e-16) must not read as starting before it."""
        if self.entry is None:
            return 0.0
        return max(0.0, self.entry - self.start - PREROLL)


def _chorus_cut(lines: list[tuple[float, str]]) -> Cut:
    """The chorus and the warmup line before it — the take with the hook in
    it, the shape a group asking for a song wants to hear. Raises when no
    chorus can be located: the verse is the only take then."""
    warm_i, chorus_i = find_chorus(lines)
    chorus_t = lines[chorus_i][0]
    end_t = min(chorus_t + 35, lines[-1][0])
    for t, _ in lines[chorus_i + 1:]:
        if t - chorus_t > 20:
            end_t = t
            break
    cut = Cut(max(0.0, lines[warm_i][0] - HEADROOM), end_t + 0.5, chorus_t)
    log.info("warmup %r @ %.1fs, chorus %r @ %.1fs .. %.1fs",
             lines[warm_i][1], cut.start, lines[chorus_i][1], chorus_t, cut.end)
    return cut


def plan_cut(lines: list[tuple[float, str]], whole: bool = False,
             prefer: str = "") -> Cut:
    """What to sing. The whole song (whole=True): from the first sung line
    (less HEADROOM, so the conversion's rough head falls on intro music, not
    on a word) to the last line's tail; a lyric file whose times do not span
    a song is refused — its cut would be a fragment wearing a whole song's
    name. An excerpt (the default) is judged by what the throat can do
    (user call 2026-12-16, softening 2026-12-15's blanket verse-only rule):
    prefer="chorus" asks for the chorus-and-warmup take — the one the render
    tries first and drops only when its take comes out provably weak; the
    plain call is the opening verse, which keeps to one plain range the
    timbre holds. The verse runs to the chorus's edge or VERSE_SECONDS,
    whichever comes first."""
    if not whole:
        if prefer == "chorus":
            try:
                return _chorus_cut(lines)
            except CoverError:
                pass  # no chorus locatable: the verse is the only take
        entry_t = lines[0][0]
        end_t = entry_t + VERSE_SECONDS
        try:  # the verse stops before the chorus climbs, when there is one
            _w, chorus_i = find_chorus(lines)
            end_t = min(end_t, lines[chorus_i][0] - 2.0)
        except CoverError:
            pass  # no chorus to measure against: the verse runs its length
        cut = Cut(max(0.0, entry_t - HEADROOM),
                  max(end_t, entry_t + 8.0) + 0.5, entry_t)
        log.info("verse excerpt: %r @ %.1fs .. %.1fs",
                 lines[0][1], cut.start, cut.end)
        return cut
    cut = Cut(max(0.0, lines[0][0] - HEADROOM), lines[-1][0] + 12.0)
    if cut.end - cut.start < 60.0:
        raise CoverError("LRC does not span the song")
    log.info("whole song: %r @ %.1fs .. last line %.1fs (+tail)",
             lines[0][1], cut.start, lines[-1][0])
    return cut


# ---------- source lookup ----------

def http_json(url: str, referer: str = "", timeout: float = 30) -> dict:
    req = urllib.request.Request(url, headers={
        "User-Agent": _UA, **({"Referer": referer} if referer else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf8"))


def _title(songname: str) -> str:
    """A hit's title without its '(Live)' / '(Demo)' style suffix."""
    return norm_line(re.split(r"[(（]", songname)[0])


# What may stand around a song's name in the way somebody asks for it:
# '青花瓷吧', '来一首青花瓷', '周杰伦的 青花瓷', '青花瓷 那首歌'. Measured 2026-12-13:
# of twenty-one such phrasings of two songs, a word-for-word match answered
# "no such song" to thirteen.
_WORDS = (
    "那首歌", "这首歌", "那一首", "这一首", "那个", "这个",
    "来一首", "来一个", "来个", "放一首", "放一个", "放个", "点一首", "点一个", "点个",
    "唱一首", "唱一个", "唱个", "唱一下", "唱一次", "唱一遍", "听一下", "听一次", "听一遍",
    "想听", "想看", "一首", "一下", "一次", "一遍", "那首", "这首", "个", "首",
)
_PARTICLES = ("的", "吧", "呢", "啊", "呀", "啦", "嘛", "呗", "哦", "喽", "哈")


def _words_run(words) -> re.Pattern:
    """Zero or more of `words` in a row; longest first, so '来一首' is not
    read as '来' + '一首'."""
    return re.compile("(?:" + "|".join(sorted(words, key=len, reverse=True)) + ")*")


# '来一首青花瓷' is the song as asked, but asked that way QQ put a podcast
# named 青花瓷 above 周杰伦's. So the song is taken from QQ's first answer only
# bare; asked again by the name alone, any of these words may be left over.

_NOTHING = _words_run(())
_TAKEN_AS_ASKED = _words_run(_PARTICLES)
_AROUND = _words_run(_WORDS + _PARTICLES)


def _bare(text: str) -> str:
    """`text` without spaces or punctuation: 'Hey Jude' and 'heyjude' are one name."""
    return re.sub(r"[\W_]+", "", text)


def _hit_title(songname: str) -> str:
    """A hit's title for comparison: spaces out, everything else kept. QQ's
    '艾辰《错位时空》' is somebody's version of its own, not the song."""
    return re.sub(r"\s+", "", _title(songname))


def _without(q: str, parts: list[str]) -> str | None:
    """`q` minus the first appearance of each of `parts`, in turn; None when
    one of them is not in `q` at all."""
    for p in parts:
        i = q.find(p)
        if i < 0:
            return None
        q = q[:i] + q[i + len(p):]
    return q


def _is_the_song(query: str, hit: dict, asked_alone: bool = False) -> bool:
    """Whether a QQ hit is the song `query` names. QQ answers ANY query with
    its ten nearest songs, so an unrelated hit must not pass for a match — the
    cover would be a different song than the one asked for. The hit's title
    must be in the query whole, every singer the query names must be one of
    the hit's singers, and nothing may be left but the words people put
    around a name. `asked_alone`: QQ was asked by the name without the words
    around it, and any of them may be left; asked as typed, the hit must be
    the request bare (a particle at most when a singer is named), for a
    podcast or a cover may outrank the song asked that way."""
    q = _bare(query)
    if not q:
        return False
    title = _hit_title(hit["songname"])
    names = [n for n in (_bare(s.get("name", "")) for s in hit.get("singer") or []) if n]
    if any(q == n for n in names):
        return True  # a singer alone: their first clean song
    if not title or title not in q:
        return False
    # The hit's singers the query names are taken out too, before or after the
    # title — a title may hold its singer's name ('周杰伦的床边故事'). A singer
    # named in the query who is not the hit's stays behind and fails the read,
    # unless only the title was asked for ('稻香', whoever QQ lists first).
    named = [n for n in names if n in q]
    for parts in ([title], [*named, title], [title, *named]):
        rest = _without(q, parts)
        # A bare name may carry nothing as typed — '青花瓷吧' asked that way
        # is the podcast's as much as the song's; with a singer named, a
        # particle or two may follow ('周杰伦的稻香').
        allow = _AROUND if asked_alone else (_TAKEN_AS_ASKED if named else _NOTHING)
        if rest is not None and allow.fullmatch(rest):
            return True
    return False


def _core(query: str) -> str:
    """`query` without the words around the name at its two ends, as far as
    anything is left: '来一首青花瓷吧' reads as '青花瓷'. QQ is asked this
    only after the request as typed found nothing, so that a title beginning
    with one of those words ('一次就好') is still found by its own name."""
    words = _AROUND.pattern[3:-3]
    edge = re.compile(f"^(?:{words})+|(?:{words})+$")
    q = query.strip()
    while True:
        stripped = edge.sub("", q).strip()
        if not stripped or stripped == q:
            return stripped or query
        q = stripped


def qq_lookup(query: str, timeout: float = 30) -> tuple[str, str]:
    """The first clean studio recording of `query` on QQ: its songmid and
    its name as QQ has it, 'title singer' — the one name every phrasing of
    a request for this song shares ('稻香', '周杰伦的稻香'). Asked as typed
    first; when nothing in QQ's ten nearest is the song, asked again by the
    name without the words around it ('来一首青花瓷' drew only podcasts)."""
    bad = ("Live", "Remix", "伴奏", "铃声", "DJ", "快版", "慢版", "Demo")
    for asked in dict.fromkeys((query, _core(query))):
        d = http_json(
            f"https://c.y.qq.com/soso/fcgi-bin/client_search_cp?w={urllib.parse.quote(asked)}"
            f"&format=json&p=1&n=10", referer="https://y.qq.com/", timeout=timeout)
        for s in d["data"]["song"]["list"]:
            if not any(b.lower() in s["songname"].lower() for b in bad) and _is_the_song(
                    query, s, asked_alone=asked != query):
                return s["songmid"], " ".join(filter(None, [
                    _title(s["songname"]),
                    norm_line("".join(x.get("name", "") for x in s.get("singer") or []))]))
    raise CoverError("no such song on QQ (nothing clean and studio-recorded "
                     "matches the name)")


NETEASE = "https://music.163.com/api"
NETEASE_ID = "ne:"  # a songmid NetEase named: its id behind this


def netease_lookup(query: str, timeout: float = 10) -> tuple[str, str]:
    """The same song NetEase has: NetEase's id as the songmid and its name
    'title singer'. Asked only when QQ has no such song. NetEase ranks covers
    above the song asked for, so only a hit named exactly the title passes —
    nothing in brackets, nothing after it — and it must be the song `query`
    names, singer included."""
    d = http_json(f"{NETEASE}/search/get/web?s={urllib.parse.quote(_core(query))}&type=1&limit=20",
                  referer="https://music.163.com/", timeout=timeout)
    for s in d.get("result", {}).get("songs", []):
        if _title(s["name"]) != norm_line(s["name"]):
            continue  # '告白气球（Cover 周杰伦）', '青花瓷 (原唱…)'
        if _is_the_song(query, {"songname": s["name"], "singer": s.get("artists") or []}, asked_alone=True):
            return NETEASE_ID + str(s["id"]), " ".join(filter(None, [
                _title(s["name"]),
                norm_line("".join(x.get("name", "") for x in s.get("artists") or []))]))
    raise CoverError("no such song on QQ or NetEase (nothing clean and studio-recorded "
                     "matches the name)")


def lookup(query: str, timeout: float = 15) -> tuple[str, str]:
    """The song `query` names: on QQ first, and on NetEase when QQ has none.
    What QQ has that is not this song is not asked of NetEase — only 'no such
    song' is."""
    try:
        return qq_lookup(query, timeout)
    except CoverError as e:
        if not str(e).startswith("no such song"):
            raise
    return netease_lookup(query, timeout)


def qq_find_song(query: str) -> str:
    return qq_lookup(query)[0]


def shown(named: str) -> str:
    """QQ's 'title singer' as a person writes it: 艾辰的《错位时空》. The
    brackets go around the title only; the singer is named outside them."""
    *title, singer = named.split()
    return f"{singer}的《{' '.join(title)}》" if title else f"《{singer}》"


def named_now(query: str, alt: str = "", seconds: float = 5.0) -> str:
    """The song's name as the catalog has it, to say it right as it is asked
    for (QQ, else NetEase). Raises when neither has the song (the same reading
    of the request as render's); "" when neither answers in time — the render
    asks again."""
    readings = (query, alt) if alt else (query,)
    for i, q in enumerate(readings):
        try:
            return lookup(q, timeout=seconds)[1]
        except CoverError:  # only the first reading may miss, as in render
            if i == len(readings) - 1:
                raise
        except Exception:  # QQ unreachable, slow, or answering something else
            return ""
    return ""


def fetch_lrc(songmid: str) -> list[tuple[float, str]]:
    """Timed lyrics, from where the song was found (QQ, or NetEase by id)."""
    if songmid.startswith(NETEASE_ID):
        d = http_json(f"{NETEASE}/song/lyric?id={songmid[len(NETEASE_ID):]}&lv=1",
                      referer="https://music.163.com/")
        return parse_lrc((d.get("lrc") or {}).get("lyric", ""))
    d = http_json(
        "https://c.y.qq.com/lyric/fcgi-bin/fcg_query_lyric_new.fcg"
        f"?songmid={songmid}&format=json&nobase64=1",
        referer="https://y.qq.com/")
    return parse_lrc(d.get("lyric", ""))


def parse_duration(raw) -> int:
    """A bilibili duration: "m:ss" text or a number of seconds."""
    if isinstance(raw, str) and ":" in raw:
        parts = [int(p) for p in raw.split(":")]
        seconds = 0
        for p in parts:
            seconds = seconds * 60 + p
        return seconds
    try:
        return int(raw or 0)
    except (TypeError, ValueError):
        return 0


# A hit's title that carries one of these says nobody sings on it, or that
# it is not the recording QQ timed the lyrics on. The first whole-length hit
# for 错位时空 on 2026-12-13 was a game's sheet-music video, and its silent
# vocal stem cost a render before the sync check caught it.
NOT_SUNG = ("琴谱", "谱", "指弹", "伴奏", "纯音乐", "八音盒", "无人声", "教学", "教程",
            "instrumental", "karaoke")
NOT_STUDIO = ("翻唱", "女版", "男版", "粤语版", "英文版", "日语版", "韩语版", "双语版", "现场",
              "live", "演唱会", "remix", "dj", "改编", "清唱", "弹唱", "戏腔", "钢琴", "吉他",
              "尤克里里", "midi", "片段")
# Sources tried per song: a title is only a hint, each one is measured.
MAX_SOURCES = 3
# How loud the vocal stem of a sung source is next to its backing, at least.
# Measured 2026-12-13 on the cuts: +2.6 dB for the studio recording of
# 错位时空, -64 dB for the sheet-music video.
MIN_VOCAL_DB = -20.0
# And at most. A source whose vocal stem towers over its backing is a cappella
# or a separation that collapsed into one stem — either way the mix would sing
# over near-silence (2026-12-16 豆浆油条 postmortem: a thin cover is a source
# problem before it is a mix one). Good sources measured -2.6..+2.6 dB; 8 dB
# over the backing is no accompaniment to sing against.
MAX_VOCAL_DB = 8.0


def _plain_title(hit: dict) -> str:
    return norm_line(re.sub(r"<[^>]+>", "", hit.get("title", "")).lower())


def pick_source(results: list[dict], title: str = "") -> list[str]:
    """Whole songs among the hits, best first: a title that names `title`
    (QQ's) and says neither that nobody sings nor that this is another
    rendition; then the other clean ones; then the rest — what a title says
    is a hint, the render measures whether the source sings."""
    lo, hi = SOURCE_SECONDS
    want = norm_line(title).lower()

    def rank(v: dict) -> tuple[int, int, int]:
        t = _plain_title(v)
        whole = lo <= parse_duration(v.get("duration")) <= hi
        clean = not any(w in t for w in NOT_SUNG + NOT_STUDIO)
        return (not whole, not clean, not (want and want in t))

    ordered = []
    for v in sorted(results, key=rank):
        if rank(v)[0]:  # not a whole song: every one after it is not either
            break
        if v["bvid"] not in ordered:
            ordered.append(v["bvid"])
    if not ordered:
        raise CoverError("no suitable bilibili source (a whole song, "
                         f"{lo // 60}:{lo % 60:02d}-{hi // 60}:{hi % 60:02d})")
    return ordered


def browser() -> urllib.request.OpenerDirector:
    """An opener holding the cookies bilibili hands a first-time visitor."""
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    opener.addheaders = [("User-Agent", _UA)]
    with opener.open("https://www.bilibili.com/", timeout=30) as r:
        r.read()
    return opener


def bili_search(query: str, opener: urllib.request.OpenerDirector,
                title: str = "") -> list[str]:
    """Whole songs among the hits for `query`, best first (pick_source)."""
    q = urllib.parse.quote(query)
    results = []
    # The wbi endpoint answers an empty list to unsigned clients; the plain
    # one still works, so try it first.
    for path in ("search/type", "wbi/search/type"):
        url = (f"https://api.bilibili.com/x/web-interface/{path}?"
               f"search_type=video&keyword={q}")
        try:
            req = urllib.request.Request(url, headers={"Referer": "https://www.bilibili.com/"})
            with opener.open(req, timeout=30) as r:
                d = json.loads(r.read().decode("utf8"))
        except (OSError, ValueError):
            continue
        results = (d.get("data") or {}).get("result") or []
        if results:
            break
    return pick_source(results, title)


def vocal_share(vocals, backing) -> float:
    """How loud the vocal stem is next to its backing, in dB."""
    v, b = read_mono(vocals), read_mono(backing)
    n = min(len(v), len(b))
    return 10 * np.log10(_power(v[:n]) / _power(b[:n]))


def check_source(vocals, backing) -> float:
    """The source sings, over real accompaniment. A sheet-music or karaoke
    video separates into a vocal stem of silence; a cappella or a collapsed
    separation into a backing of silence. Either costs one download caught
    here; left later it costs the whole render — a silent stem reads as a
    mix that failed, a silent backing as a cover sung over nothing."""
    share = vocal_share(vocals, backing)
    if share < MIN_VOCAL_DB:
        raise CoverError(f"the source has no singing: its vocal stem sits "
                         f"{abs(share):.0f} dB under the backing")
    if share > MAX_VOCAL_DB:
        raise CoverError(f"the source has no accompaniment: its vocal stem sits "
                         f"{share:.0f} dB over the backing")
    return share


# ---------- audio helpers (ffmpeg does the decoding; numpy does the math) ----------

def read_mono(path, sr: int = 16000) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le",
         "-ac", "1", "-ar", str(sr), "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def media_duration(path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return float(out.strip())


def newest(pattern_dir: Path, glob: str) -> Path:
    """A stage may have run before; take the file it wrote last."""
    files = sorted(pattern_dir.glob(glob), key=lambda p: p.stat().st_mtime)
    if not files:
        raise CoverError(f"nothing matching {glob!r} in {pattern_dir}")
    return files[-1]


def mix_filter(start: float, total: float) -> str:
    """Filter graph for the final mix. Both stems get the SAME trim and no
    delay: that single line is what keeps vocal and backing together."""
    fade_at = max(0.0, total - start - FADE)
    return (
        "[0:a]atrim={s:.3f},asetpts=PTS-STARTPTS,aresample=44100,"
        "highpass=f=90,equalizer=f=220:t=q:w=1:g=-2,"
        "equalizer=f=3800:t=q:w=1.4:g=3.5,treble=g=2:f=8000,"
        "volume=1.1,afade=t=in:d=0.05,afade=t=out:st={f:.3f}:d={d}[v];"
        "[1:a]atrim={s:.3f},asetpts=PTS-STARTPTS,volume=0.8,"
        "afade=t=out:st={f:.3f}:d={d}[a];"
        "[v][a]amix=inputs=2:duration=first:normalize=0,"
        "alimiter=limit=0.95").format(s=start, f=fade_at, d=FADE)


# ---------- the rules, measured ----------

def _power(x: np.ndarray) -> float:
    return float(np.mean(x * x)) + 1e-12


def _is_main_singer(vocals, stem) -> bool:
    """Correlation and loudness of `stem` against the whole vocal stem."""
    v, s = read_mono(vocals), read_mono(stem)
    n = min(len(v), len(s))
    if n <= 0:
        return False
    v, s = v[:n], s[:n]
    corr = float(np.dot(v, s) / np.sqrt(_power(v) * _power(s)) / n)
    gain_db = 10 * np.log10(_power(s) / _power(v))
    return corr >= MIN_LEAD_CORRELATION and gain_db >= MIN_LEAD_GAIN_DB


def order_stems(vocals, lead, harmony) -> tuple[Path, Path, bool]:
    """Rule 1's safety net. The karaoke model names one output "Vocals" and
    the other "Instrumental", but which one holds the main singer is the
    model's guess — on 2026-12-13 七里香's singer came out under
    "Instrumental", with a residue under "Vocals". The stem that is the main
    singer of the vocal stem is the lead; return (lead, harmony, swapped)."""
    lead, harmony = Path(lead), Path(harmony)
    if not _is_main_singer(vocals, lead) and _is_main_singer(vocals, harmony):
        return harmony, lead, True
    return lead, harmony, False


def check_lead(vocals, lead, harmony) -> float:
    """Rule 1. `lead` must be the main singer of `vocals`, not the harmony
    layer under another name. Returns how loud the removed harmonies were,
    in dB relative to the vocal stem."""
    if not _is_main_singer(vocals, lead):
        raise CoverError(
            "lead stem does not look like the main vocal; the separator "
            "found neither output to be the singer")
    return 10 * np.log10(_power(read_mono(harmony)) / _power(read_mono(vocals)))


def _onsets(x: np.ndarray, lo: int, hi: int, sr: int = 16000) -> np.ndarray:
    """What rises in [lo, hi] Hz, per 10 ms frame: note and syllable onsets.
    On a log scale, so a soft note counts as much as a loud one — from
    NOISE_FLOOR under the signal's loudest frame, not from zero."""
    n = 1024
    if len(x) < n:
        return np.zeros(0)
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::sr // 100] * np.hanning(n)
    spec = np.abs(np.fft.rfft(frames, axis=1))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    power = spec[:, (freqs >= lo) & (freqs < hi)].sum(1)
    loud = np.log(power + power.max() * NOISE_FLOOR + 1e-7)
    return np.maximum(0.0, np.diff(loud, prepend=loud[:1]))


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-12)


def lag_windows(cover: np.ndarray, ref: np.ndarray, base: float, lo: int,
                hi: int, sr: int = 16000) -> list[tuple[float, float, float]]:
    """Rule 2's measurement. Successive windows of the cover are each matched
    against every position of `ref`, which is on the cut's own timeline: cover
    time 0 is ref time `base` seconds, and lag 0 means in place. Each window
    gives (peak, lag, runner-up): peak and runner-up are correlations in
    [-1, 1], the runner-up being the best match further than 40 ms away."""
    a, b = _onsets(cover, lo, hi, sr), _onsets(ref, lo, hi, sr)
    w, hop, reach = int(WINDOW_SECONDS * 100), int(HOP_SECONDS * 100), 100
    b0 = int(round(base * 100))
    if len(a) < w or b0 + w + reach > len(b) - 1:
        raise CoverError(f"cover is too short to check the {lo}-{hi} Hz alignment")
    cols = np.lib.stride_tricks.sliding_window_view(b, w).T
    z = cols - cols.mean(0)
    z /= np.maximum(np.linalg.norm(z, axis=0), 1e-9)
    rows, c0 = [], 0
    while c0 + w <= len(a) and b0 + c0 + w + reach <= len(b) - 1:
        want = b0 + c0
        lo_i, hi_i = max(0, want - reach), min(z.shape[1], want + reach + 1)
        score = _unit(a[c0:c0 + w] - a[c0:c0 + w].mean()) @ z[:, lo_i:hi_i]
        k = int(np.argmax(score))
        rest = np.concatenate([score[: max(0, k - 4)], score[k + 5:]])
        rows.append((float(score[k]), (lo_i + k - want) / 100,
                     float(rest.max()) if len(rest) else -1.0))
        c0 += hop
    return rows


def judge(name: str, rows: list[tuple[float, float, float]], limit: float) -> dict:
    """The verdict on one chain. Only a window whose peak stands clear of
    every other position counts (MIN_PEAK, MIN_MARGIN above its runner-up);
    in the others the true peak is buried under whatever else is sounding, and
    its argmax is noise. A chain passes when at least MIN_SYNC_WINDOWS clear
    windows sit within `limit` of zero and at least twice as many do as do
    not — one stray clear window cannot fail a chain, nor can it save one."""
    clear = [(lag, peak) for peak, lag, second in rows if peak >= MIN_PEAK and peak - second >= MIN_MARGIN]
    held = [round(lag, 3) for lag, _peak in clear if abs(lag) <= limit]
    off = [(round(lag, 3), round(peak, 2)) for lag, peak in clear if abs(lag) > limit]
    if len(held) < MIN_SYNC_WINDOWS or len(held) < 2 * len(off):
        raise CoverError(
            f"{name} is not provably in sync: {len(held)} of {len(rows)} windows hold "
            f"within {limit * 1000:.0f} ms"
            + (f", these read off: {off}" if off else ", and none clearly reads off"))
    return {"lags_s": held, "windows": len(rows), "off": off}


def _without_backing(mix: np.ndarray, backing: np.ndarray,
                     sr: int) -> tuple[np.ndarray, int]:
    """Take the backing out of the mix: mix − g × backing, with the delay in
    samples and gain g that leave the least. In the plain mix the vocal is
    buried under the backing's onsets and cannot be timed; the limiter at the
    end delays everything by its look-ahead (5 ms on the renders of
    2026-12-13), so the delay is found first, sample by sample."""
    n = len(mix)
    best = None
    for d in range(int(MAX_LATENCY * sr) + 1):
        k = np.zeros(n)
        use = min(n - d, len(backing))
        k[d:d + use] = backing[:use]
        g = float(np.dot(mix, k) / (np.dot(k, k) + 1e-12))
        left = float(np.mean((mix - g * k) ** 2))
        if best is None or left < best[2]:
            best = (d, g, left)
    d, g, _left = best
    k = np.zeros(n)
    use = min(n - d, len(backing))
    k[d:d + use] = backing[:use]
    return mix - g * k, d


def check_sync(cover, backing, converted, lead, start: float,
               sr: int = 16000) -> dict[str, dict]:
    """Rule 2, measured on the rendered mix, three ways:

    backing     the backing in the mix sits where the cut says (bass band);
    vocal       the vocal in the mix sits at the same instant — timed on the
                mix with the backing subtracted;
    conversion  the converted singing is where the original singer was: the
                voice conversion may not drag or rush the melody.
    """
    mixed, back = read_mono(cover, sr), read_mono(backing, sr)
    base = int(round(start * sr))
    if start < 0:  # a negative index into the backing silently took its tail
        raise CoverError("the mix starts before the cut: the plan is inconsistent")
    n = min(len(mixed), len(back) - base)
    if n <= 0:
        raise CoverError("cover is too short to check the alignment")
    mixed, back = mixed[:n], back[base:base + n]
    report = {"backing": judge("backing", lag_windows(mixed, back, 0.0, 40, 160, sr),
                               MAX_SYNC_ERROR)}
    vocal, delay = _without_backing(mixed, back, sr)
    conv = read_mono(converted, sr)[:n]
    # 150-1500 Hz is the voice's own band: there the vocal's onsets dominate
    # what is left, where 300-3000 Hz also lets through the backing's residue.
    report["vocal"] = judge(
        "vocal", lag_windows(vocal, conv, start + delay / sr, 150, 1500, sr),
        MAX_SYNC_ERROR)
    report["conversion"] = judge(
        "converted singing", lag_windows(conv, read_mono(lead, sr), 0.0, 300, 8000, sr),
        MAX_CONVERSION_DRIFT)
    return report


# Rule 4. The voice conversion never gives the same take twice, and one draw
# in so many comes out garbled. Measured 2026-12-14 (whisper-small on the dry
# vocals, 22-char chorus): a good take read 3 characters off its own lead
# (0.13), the take then sitting in the library read 10 off (0.43) — the
# difference between 泪水淹没天地 and 累碎烟幕天津.
MAX_CER = 0.28           # a take above this is made again
CER_GIVE_UP = 0.45       # above this even the better take is not sung
JUDGE_SECONDS = 15.0     # the longest window; a shorter cut is judged over what it has
JUDGE_FLOOR = 5.0        # below this there is too little singing to judge at all
JUDGE_WINDOWS = 8


def judge_plan(n: int, sr: int) -> tuple[list[int], int] | None:
    """Where the judging windows start and how wide they are, or None when
    the cut is too short to say anything. A verse excerpt is often 8-12s —
    shorter than the classic 15s window — and was rejected whole for that
    (live 2026-12-15 20:30 and 20:36, 2002年的第一场雪 and 告白气球: the
    covers were made, then died at their own diction check)."""
    if n < int(JUDGE_FLOOR * sr):
        return None
    width = min(int(JUDGE_SECONDS * sr), n)
    starts = sorted({k * (n - width) // max(1, JUDGE_WINDOWS - 1)
                     for k in range(JUDGE_WINDOWS)})
    return starts, width
JUDGE_MIN_CONFIDENCE = 0.5  # a window where the original itself is unclear proves nothing
_KEEP_CHARS = re.compile(r"[0-9A-Za-z㐀-鿿]")


def _norm_heard(text: str) -> str:
    """What a recogniser said, comparable: simplified, letters and CJK only."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # zhconv still imports pkg_resources
        import zhconv
    return "".join(_KEEP_CHARS.findall(zhconv.convert(text or "", "zh-cn")))


def cer(ref: str, said: str) -> float:
    """Characters of `ref` that `said` gets wrong, 0 to 1 (Levenshtein over
    the normalised texts, against whichever is longer)."""
    a, b = _norm_heard(ref), _norm_heard(said)
    if not a and not b:
        return 0.0
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            cur = row[j]
            row[j] = min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
            prev = cur
    return row[-1] / max(len(a), len(b))


def check_diction(lead: Path, converted: Path, tc: Toolchain = TOOLCHAIN,
                  sr: int = 16000) -> dict:
    """Rule 4. Windows of the converted vocal are transcribed next to the same
    windows of the original lead: the melody and timing are the conversion's
    to keep, and so is every word. Returns the character error rate against
    the lead, over the windows that proved anything."""
    if not Path(tc.whisper).is_dir():
        log.warning("diction check skipped: no whisper model at %s", tc.whisper)
        return {"cer": 0.0, "windows": 0, "skipped": True}
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from faster_whisper import WhisperModel
        model = WhisperModel(tc.whisper, device="cpu", compute_type="int8",
                             local_files_only=True)
    ref, conv = read_mono(lead, sr), read_mono(converted, sr)
    n = min(len(ref), len(conv))
    plan = judge_plan(n, sr)
    if plan is None:
        raise CoverError("the cut is too short to judge the singing")
    starts, width = plan

    def heard(x: np.ndarray) -> tuple[str, float]:
        # word_timestamps=True is what makes s.words exist: without it every
        # probability read 0 and each window looked "unclear", skipping the
        # whole rule (live 2026-12-14: the first whole-song render of 神话).
        # Windows are independent: one window's drift must not haunt the next.
        segments, _ = model.transcribe(x.astype(np.float32), language="zh",
                                       beam_size=5, temperature=0.0,
                                       condition_on_previous_text=False,
                                       word_timestamps=True)
        text, p = "", []
        for s in segments:
            text += s.text
            p += [w.probability for w in (s.words or [])]
        return _norm_heard(text), (float(np.mean(p)) if p else 0.0)

    errors, chars = 0.0, 0
    for s in starts:
        want, _wp = heard(ref[s:s + width])
        if len(want) < 6 or _wp < JUDGE_MIN_CONFIDENCE:
            continue  # the original itself is not clearly spoken here
        said, _sp = heard(conv[s:s + width])
        errors += cer(want, said) * len(want)
        chars += len(want)
    if not chars:
        log.warning("diction check found no window it could read; not judged")
        return {"cer": 0.0, "windows": 0, "skipped": True}
    return {"cer": round(errors / chars, 3), "windows": len(starts)}


# ---------- stages ----------

def download_audio(bvid: str, out_dir: Path) -> Path:
    """The audio of one video, kept under its own bvid: a render that moves
    on to the next source must not find the last one's download here."""
    audio, wav = out_dir / f"raw.{bvid}.m4a", out_dir / f"raw.{bvid}.wav"
    if not wav.exists():
        # A transfer that the CDN drops is the commonest way a song dies
        # (live 2026-12-13 18:45: exit 1 after 45s with no message; asked
        # again, the same file came through in 263s). Asked again twice
        # before the song is given up. A timeout is not retried: it took
        # the whole deadline already.
        for attempt in (1, 2, 3):
            try:
                _run(["yt-dlp", "-f", "bestaudio", "-o", str(audio),
                      f"https://www.bilibili.com/video/{bvid}"], _STEM_ENV, "download")
                break
            except CoverError as e:
                if "failed" not in str(e) or attempt == 3:
                    raise
                log.warning("download of %s dropped (try %d): %s", bvid, attempt, e)
                time.sleep(3)
        _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio),
              "-ar", "44100", str(wav)], _STEM_ENV, "mix")
    return wav


def slice_audio(source: Path, start: float, length: float, out: Path) -> Path:
    _run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, start):.3f}",
          "-t", f"{length:.3f}", "-i", str(source), str(out)], _STEM_ENV, "mix")
    return out


def separate(cut: Path, out_dir: Path, tc: Toolchain = TOOLCHAIN) -> tuple[Path, Path]:
    """Vocal stem and (vocal-free) backing of the cut."""
    _run([tc.demucs, "-n", "htdemucs_ft", "--two-stems=vocals",
          "-o", str(out_dir / "sep"), str(cut)],
         {**_HUB_ENV, "TORCH_HOME": tc.torch_home}, "demucs")
    stems = out_dir / "sep" / "htdemucs_ft" / cut.stem
    return stems / "vocals.wav", stems / "no_vocals.wav"


def lead_only(vocals: Path, out_dir: Path, tc: Toolchain = TOOLCHAIN) -> tuple[Path, Path]:
    """Rule 1's action: split the vocal stem into the lead singer and the
    harmony layers, so only the lead goes through the voice conversion."""
    out = out_dir / "lead"
    _run([tc.separator, str(vocals), "--model_filename", tc.lead_model,
          "--model_file_dir", tc.separator_models, "--output_dir", str(out),
          "--output_format", "WAV", "--log_level", "warning",
          "--custom_output_names",
          json.dumps({"Vocals": "lead", "Instrumental": "harmony"})],
         {**_HUB_ENV, "HF_HOME": f"{tc.torch_home}/hf"}, "lead")
    return out / "lead.wav", out / "harmony.wav"


# Seed-VC's diffusion steps per segment: 60 is twice the model's own default
# (30) and what every cover so far was made with. Each step is about 0.19s
# over a song's segments.
DIFFUSION_STEPS = 60

# The stitch timeline: Seed-VC's own output rate, mono.
SR_STITCH = 44100


def _quiet_splits(x: np.ndarray, sr: int = 16000,
                  span: float = SEGMENT_SECONDS) -> list[int]:
    """Sample offsets (ending in len(x)) cutting x into stretches at most
    `span` long, each cut on the quietest 0.4s window near its target —
    between words, never through one."""
    n = len(x)
    step, win, search = int(0.1 * sr), int(0.4 * sr), int(3.0 * sr)
    cuts, at = [0], 0
    while n - at > int(span * sr):
        target = at + int(span * sr)
        lo = max(at + int(5 * sr), target - search)
        hi = min(n - int(2 * sr), target + search)
        if lo + win >= hi:  # no room to search: cut on the target itself
            at = target
        else:
            level = [float(np.mean(x[i:i + win] ** 2))
                     for i in range(lo, hi - win, step)]
            at = lo + int(np.argmin(level)) * step
        cuts.append(at)
    return cuts + [n]


def _reference(tc: Toolchain) -> str:
    """The timbre's singing voice when one has been earned — a cut of a cover
    of ours that passed its verdict — else its speaking voice. The speaking
    voice is where the timbre came from, but it has never sung: asked for
    notes outside a talker's range, the conversion drops them or fakes a
    falsetto (live 2026-12-15, 七里香: every chorus note, either gone or
    hollow). Same timbre either way — the singing cut is the bot's own
    converted voice, not another singer's."""
    singing = Path(tc.work_root) / "reference-singing.wav"
    return str(singing) if singing.exists() else tc.reference


def _seedvc(source: Path, out: Path, tc: Toolchain) -> Path:
    """One Seed-VC pass over `source`. It must run from its own directory:
    inference.py keeps its model cache relative to the working directory,
    and anywhere else the offline lookup finds nothing (2026-12-13
    end-to-end run)."""
    _run([tc.seedvc_python, str(Path(tc.seedvc_dir) / "inference.py"),
          "--source", str(source), "--target", _reference(tc),
          "--output", str(out),
          "--diffusion-steps", str(DIFFUSION_STEPS), "--length-adjust", "1.0",
          "--inference-cfg-rate", "0.5", "--f0-condition", "True",
          "--auto-f0-adjust", "False", "--semi-tone-shift", "0",
          "--f0-thred", "0.03"],
         {**_HUB_ENV, "TORCH_HOME": tc.torch_home,
          "HF_HOME": f"{tc.torch_home}/hf"},
         "convert", cwd=tc.seedvc_dir)
    return newest(out, "vc_*.wav")


def _stitch(parts: list[Path], spans: list[tuple[float, float]], total: float,
            out: Path) -> Path:
    """Lay the converted parts back on the source's timeline: each at its
    span's start and trimmed to the span's room, silence filling any
    shortfall — so the stitched vocal stays where the backing is."""
    buf = np.zeros(int(total * SR_STITCH), dtype="<f4")
    for part, (t0, t1) in zip(parts, spans):
        y = read_mono(part, SR_STITCH)
        i = int(t0 * SR_STITCH)
        take = min(len(y), int((t1 - t0) * SR_STITCH))
        buf[i:i + take] = y[:take]  # a part that lands short leaves silence
    raw = out.with_suffix(".raw")
    raw.write_bytes(buf.tobytes())
    _run(["ffmpeg", "-y", "-loglevel", "error", "-f", "f32le",
          "-ar", str(SR_STITCH), "-ac", "1", "-i", str(raw), str(out)],
         _STEM_ENV, "stitch")
    return out


def convert(vocal: Path, out_dir: Path, tc: Toolchain = TOOLCHAIN) -> Path:
    """Seed-VC: the vocal's melody and timing, the bot's own TTS timbre.
    A long input is converted stretch by stretch and stitched back on the
    source's timeline — one pass over a whole song drifts (live 2026-12-15,
    七里香), each fresh stretch stays anchored to the reference."""
    out = out_dir / "vc"
    out.mkdir(parents=True, exist_ok=True)  # the stretches land here before Seed-VC ever makes it
    cuts = _quiet_splits(read_mono(vocal))
    spans = [(a / 16000, b / 16000) for a, b in zip(cuts[:-1], cuts[1:])]
    if len(spans) <= 1:  # a short ask needs no stitch
        return _seedvc(vocal, out, tc)
    parts = []
    for i, (t0, t1) in enumerate(spans):
        seg = slice_audio(vocal, t0, t1 - t0, out / f"seg-{i:03d}.wav")
        parts.append(_seedvc(seg, out, tc).replace(out / f"part-{i:03d}.wav"))
    return _stitch(parts, spans, media_duration(vocal), out / "vc_stitched.wav")


def mix(vocal: Path, backing: Path, start: float, out: Path) -> Path:
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(vocal),
          "-i", str(backing), "-filter_complex",
          mix_filter(start, media_duration(vocal)), str(out)], _STEM_ENV, "mix")
    return out


def make_intro(song_name: str, out: Path, tc: Toolchain = TOOLCHAIN) -> Path:
    # The self-introduction is the song's curtain-raiser and part of the
    # character's consistency (user, live 2026-12-15: "怎么没有了自我介绍").
    # d033cc9 once cut it to the bare title citing a style call nobody made;
    # reverted the same day.
    script = (
        "import asyncio,edge_tts\n"
        "asyncio.run(edge_tts.Communicate(\n"
        f"    \"大家好，我是小智，今天给大家带来一首{song_name}。\", \"{VOICE}\",\n"
        f"    rate=\"-8%\").save({str(out)!r}))\n")
    _run([tc.tts_python, "-c", script], _STEM_ENV, "tts")
    return out


def finish(cover: Path, intro: Path, out: Path) -> Path:
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(intro),
          "-i", str(cover), "-filter_complex",
          "[0:a]aresample=44100,apad=pad_dur=0.6[a0];"
          "[a0][1:a]concat=n=2:v=0:a=1", str(out)], _STEM_ENV, "mix")
    return out


# ---------- one directory per song: cache, scratch, review ----------

_KEY_CHARS = re.compile(r"[0-9A-Za-z㐀-鿿぀-ヿ가-힯]")
REVIEWS = "reviews.json"  # operator verdicts, by song key: true = may go to a group
# What stays once a cover has passed: the cover (bare, and with the spoken
# intro) and the measurements behind the verdict.
KEEP = ("cover.wav", "full.wav", "report.json")
# A song is held in two shapes, each in its own directory under the song's:
# an excerpt (the opening verse, the default ask) and the whole song (asked for in
# so many words). One does not stand in for the other, and neither is
# overwritten by a render of the other. The report's "scope" repeats its
# directory's name — a take that was not judged does not count as made
# (live 2026-12-14: 神话's first whole render slipped through unjudged).
SCOPE_EXCERPT = "excerpt"
SCOPE_WHOLE = "full"
# Scratch the pipeline itself wrote. Removed only after a successful render,
# only these names, only directly inside the song's own directory.
INTERMEDIATES = ("raw.m4a", "raw.wav", "raw.*.m4a", "raw.*.wav", "cut.wav", "intro.wav",
                 "cover-unchecked.wav", "vc-take1.wav", "sep", "lead", "vc")


def song_key(query: str) -> str:
    """A song's directory name under work_root. Only letters, digits and CJK
    survive, so a title typed in a group can never name a path."""
    key = "".join(_KEY_CHARS.findall(query))[:40]
    if not key:
        raise CoverError("not a song name")
    return key


def work_dir(query: str, root=None) -> Path:
    return Path(root or TOOLCHAIN.work_root) / song_key(query)


# A song is known by the name QQ gives it, not by how it was typed: the same
# cover must answer '稻香', '周杰伦的稻香' and '唱一首稻香'. song key (as typed,
# or as QQ names it) -> the one directory holding that song's cover. Written
# only when a render finishes a take — cleared or awaiting the operator — so
# nothing points at a song that was never made.
NAMES = "names.json"


def scope_name(whole: bool) -> str:
    """The directory (and report field) of the shape asked for."""
    return SCOPE_WHOLE if whole else SCOPE_EXCERPT


def _finished(d: Path, whole: bool = False) -> Path | None:
    scope = scope_name(whole)
    full = d / scope / "full.wav"
    if not full.exists() or not (d / scope / "report.json").exists():
        return None
    try:
        report = json.loads((d / scope / "report.json").read_text())
    except (OSError, ValueError):
        return None
    return full if report.get("scope") == scope else None


def _names(root) -> dict:
    try:
        return json.loads((Path(root or TOOLCHAIN.work_root) / NAMES).read_text() or "{}")
    except (OSError, ValueError, AttributeError):
        return {}


def _filed(query: str, root=None) -> list[str]:
    """Directory names `query` may be filed under: the one the index names
    for it — the song is held there even if this name has a directory of
    its own — then its own."""
    try:
        key = song_key(query)
    except CoverError:
        return []
    return [k for k in [_names(root).get(key)] if k] + [key]


def keeper(query: str, alt: str = "", root=None, whole: bool = False,
           named: str = "") -> Path | None:
    """The directory holding the cover of the song `query` names, whichever
    way it has been asked for and in the shape asked for (excerpt by default,
    whole song on request); `named` — the catalog's own name for the same
    song — is searched too, so a cover made under one phrasing answers
    another; None when it has not been made."""
    root = Path(root or TOOLCHAIN.work_root)
    for q in (query, alt, named):
        if q:
            for key in _filed(q, root):
                d = root / key
                if _finished(d, whole):
                    return d
    return None


def cached(query: str, alt: str = "", root=None, whole: bool = False,
           named: str = "") -> Path | None:
    """The verified cover for `query` — or for `alt`, the same request read
    with its last word kept as part of the title, or for `named`, the
    catalog's name for it — when one exists, in the shape asked for."""
    d = keeper(query, alt, root, whole, named)
    return d / scope_name(whole) / "full.wav" if d is not None else None


def _file(root: Path, canon: str, asked: list[str], holder: str, whole: bool = False) -> None:
    """Record that the song QQ names `canon` has its cover in `holder`, and
    that every name in `asked` is that song. The song's own entry keeps the
    first directory holding that shape of it — the one every later ask for
    the same shape gets — unless that cover is gone; a name for the song
    always points at wherever the song is held now."""
    root.mkdir(parents=True, exist_ok=True)
    names = _names(root)
    if names.get(canon) is None or not _finished(root / names[canon], whole):
        names[canon] = holder
    for key in asked:
        names[key] = holder
    tmp = root / (NAMES + ".tmp")
    tmp.write_text(json.dumps(names, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(root / NAMES)


def cleanup(out_dir: Path, names: tuple[str, ...] = INTERMEDIATES) -> list[str]:
    """Drop the scratch files a finished render leaves in `out_dir`. A name
    holding a `*` stands for everything matching it."""
    removed = []
    for name in names:
        paths = sorted(out_dir.glob(name)) if "*" in name else [out_dir / name]
        for p in paths:
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            elif p.is_symlink() or p.exists():
                p.unlink()
            else:
                continue
            removed.append(p.name)
    return removed


def migrate_old(root=None, apply: bool = False) -> list[str]:
    """Move the pre-scope covers into today's layout — the ones made before
    2026-12-14, when a song's excerpt sat flat in its directory. Without the
    move _finished() cannot see them and the same song is rendered again (live
    2026-12-16: 豆浆油条 was made a second time under a second name while the
    better chorus take sat unreachably one directory over). A cover is moved
    only on iron evidence: its report carries sync.conversion — the paired
    check of the converted voice, so IR-1's floor (no product of the
    no-conversion era is ever answered) holds — and its cut names a chorus,
    the one shape the old layout ever wrote. Everything else is left where it
    lies, said so. With `apply` the files are moved; without it nothing is
    touched and the lines say what would happen."""
    root = Path(root or TOOLCHAIN.work_root)
    lines = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        report_p, full_p = d / "report.json", d / "full.wav"
        if not report_p.exists() or not full_p.exists():
            continue  # not a flat-layout product
        try:
            report = json.loads(report_p.read_text())
        except (OSError, ValueError):
            lines.append(f"{d.name}: report unreadable, left as it is")
            continue
        if report.get("scope"):
            continue  # already in today's shape (a stray report at the root)
        if "conversion" not in (report.get("sync") or {}):
            lines.append(f"{d.name}: no sync.conversion evidence, left as it is")
            continue  # IR-1: a product of the no-conversion era is never revived
        cut = report.get("cut") or {}
        if not ("chorus" in cut or "warmup" in cut):
            lines.append(f"{d.name}: cut names no chorus, shape not ours to guess, "
                         "left as it is")
            continue
        area = d / SCOPE_EXCERPT
        if (area / "report.json").exists():
            lines.append(f"{d.name}: excerpt/ already holds a report, left as it is")
            continue
        moved = [full_p.name, report_p.name] + [
            n for n in ("cover.wav", "intro.wav") if (d / n).exists()]
        if not apply:
            lines.append(f"{d.name}: would move {', '.join(moved)} into excerpt/ "
                         "and stamp the report (scope=excerpt, chosen=chorus)")
            continue
        area.mkdir(parents=True, exist_ok=True)
        for n in moved:
            if n != report_p.name:  # the report moves as its stamped self, below
                (d / n).replace(area / n)
        # stamp in place, then the move is one rename — no copy, no unlink
        report_p.write_text(json.dumps(
            {**report, "scope": SCOPE_EXCERPT, "chosen": "chorus", "migrated": True},
            ensure_ascii=False, indent=2) + "\n")
        report_p.replace(area / report_p.name)
        lines.append(f"{d.name}: moved {', '.join(moved)} into excerpt/")
    return lines


def review_verdict(query: str, root=None) -> bool | None:
    """The operator's verdict on this song: True (may be sent), False, or
    None when nobody has listened yet. Heard once under any of its names."""
    verdicts = _reviews(root)
    for key in _filed(query, root):
        if key in verdicts:
            return verdicts[key]
    return None


def wants_the_ear(query: str, alt: str = "", root=None, whole: bool = False) -> bool:
    """True when the finished take's diction sits in the grey band — over
    MAX_CER (a re-roll could not save it) yet under CER_GIVE_UP (not refused
    outright): the machine can neither clear it nor reject it, so only a
    listener can (live 2026-12-16 豆浆油条: a CER 0.36 take went straight to
    the group unheard). A verdict from the operator, once recorded, is what
    answers instead."""
    d = keeper(query, alt, root, whole)
    if d is None:
        return False
    try:
        diction = (json.loads(
            (d / scope_name(whole) / "report.json").read_text()).get("diction") or {})
    except (OSError, ValueError):
        return False
    return (not diction.get("skipped") and "cer" in diction
            and diction["cer"] > MAX_CER)


def record_review(query: str, ok: bool, root=None) -> None:
    root = Path(root or TOOLCHAIN.work_root)
    root.mkdir(parents=True, exist_ok=True)
    verdicts = _reviews(root)
    verdicts[song_key(query)] = ok
    tmp = root / (REVIEWS + ".tmp")
    tmp.write_text(json.dumps(verdicts, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(root / REVIEWS)


FAILURES = "failures.json"  # song key -> [reason, when]: not worth another try for a while
FAILURE_MEMORY = 86400.0  # the song's own doing: no source, no singing
# The machine gave up — a download dropped, a stage crashed or ran out of
# time. That says nothing about the song: live 2026-12-13 18:45 稻香's download
# dropped, and the same file came down fine at 18:52, while every ask for it
# was answered with the old failure until 19:02. A take that did not land in
# time is kept down no longer: the voice conversion never gives the same
# take twice (神话, 2026-12-13 20:11, 20:50 and 20:52: out, out, in place),
# so the song was never the one at fault.
MACHINE_MEMORY = 900.0


def machine_failure(reason: str) -> bool:
    """True when a cover failed for the machine's sake, not the song's: a
    stage crashed, hung or could not start, or this one take did not land in
    time. Worth asking again; the song's own walls (no source, no singing)
    are not."""
    r = reason or ""
    return (r.startswith("stage ") or "did not finish" in r or "could not start" in r
            or "crashed" in r or "exited with status" in r or "not provably in sync" in r
            or "not provably clear" in r or "ended without a cover" in r
            # a cut too short for the judge is the measurement's limit, not the
            # song's wall (live 2026-12-15: the old fixed window booked 告白气球
            # and 2002 as the songs' failures for a day)
            or "too short to judge" in r)


def memory_of(reason: str) -> float:
    """How long `reason` keeps a song from being tried again."""
    return MACHINE_MEMORY if machine_failure(reason) else FAILURE_MEMORY


def note_failure(query: str, reason: str, root=None, now: float | None = None) -> None:
    root = Path(root or TOOLCHAIN.work_root)
    root.mkdir(parents=True, exist_ok=True)
    notes = _failures(root)
    notes[song_key(query)] = [reason, time.time() if now is None else now]
    tmp = root / (FAILURES + ".tmp")
    tmp.write_text(json.dumps(notes, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(root / FAILURES)


def known_failure(query: str, alt: str = "", root=None, now: float | None = None) -> str:
    """Why this song could not be made lately, or "" if it is worth a try."""
    notes = _failures(root)
    now = time.time() if now is None else now
    for q in (query, alt):
        if not q:
            continue
        for key in _filed(q, root):
            note = notes.get(key)
            if note and now - note[1] < memory_of(note[0]):
                return note[0]
    return ""


def _failures(root) -> dict:
    try:
        return json.loads((Path(root or TOOLCHAIN.work_root) / FAILURES).read_text() or "{}")
    except (OSError, ValueError, AttributeError):
        return {}


def pending_reviews(root=None) -> list[dict]:
    """Covers that are rendered and still waiting for a verdict."""
    root = Path(root or TOOLCHAIN.work_root)
    verdicts, names = _reviews(root), _names(root)
    out = []
    for report_file in sorted(root.glob("*/*/report.json")):
        key = report_file.parent.parent.name  # the song's directory, not its shape
        if key in verdicts or not (report_file.parent / "full.wav").exists():
            continue
        try:
            report = json.loads(report_file.read_text())
        except (OSError, ValueError):
            continue
        if "canonical" in report and names.get(report["canonical"]) != key:
            continue  # asked for twice before it was filed: one copy is heard
        out.append({"key": key, "song": report.get("song", key),
                    "full": str(report_file.parent / "full.wav"),
                    "seconds": report.get("seconds")})
    return out


def _reviews(root) -> dict:
    try:
        return json.loads((Path(root or TOOLCHAIN.work_root) / REVIEWS).read_text() or "{}")
    except (OSError, ValueError):
        return {}


# ---------- the whole thing ----------

def _stage(name: str, fn: Callable, *args):
    """Run one stage and log how long it took: a render the bot waits on must
    be accountable minute by minute when it is slow or fails."""
    began = time.time()
    try:
        return fn(*args)
    except CoverError as e:
        log.warning("%s: rejected after %.0fs: %s", name, time.time() - began, e)
        raise
    finally:
        log.info("%s: %.0fs", name, time.time() - began)


def render(query: str, out_dir: Path, tc: Toolchain = TOOLCHAIN,
           opener: urllib.request.OpenerDirector | None = None,
           screen: Callable[[str], bool] | None = None,
           alt: str = "", whole: bool = False) -> tuple[Path, dict]:
    """Render `query` into `out_dir`, enforcing every rule: an excerpt that
    tries the chorus and drops to the verse when the chorus take comes out
    weak, the whole song when `whole` is asked for — each in its own
    directory under the song's, so neither throws the other away. Returns the
    verified cover and the measurements behind the verdict. `screen` sees the
    downloaded lyrics before anything is sung: False means the song is not
    for this audience. `alt` is the same request read with the last word
    taken for a measure kept in the title ('唱下一站' → 一站 / 下一站); it is
    tried when the first reading is no song, and when it is the real title
    the cover lands in that title's own directory. The song is the one QQ
    names: a cover already made under another phrasing of the ask is
    returned as it is, nothing is rendered twice."""
    candidates = (query, alt) if alt else (query,)
    read_as = None
    for i, q in enumerate(candidates):
        try:
            songmid, named = _stage("find", lambda q=q: lookup(q))
        except CoverError as e:
            # only the first reading may miss: 'no such song' there means the
            # last word was part of the title; anything else is the song's verdict
            if i == len(candidates) - 1 or not str(e).startswith("no such song"):
                raise
            continue
        read_as = q
        break
    assert read_as is not None  # the last reading re-raises instead of continuing
    if read_as != query:
        query, out_dir = read_as, work_dir(read_as, out_dir.parent)
    canon = song_key(named)
    scope = scope_name(whole)
    held = keeper(canon, "", out_dir.parent, whole)
    if held is not None and held != out_dir:
        try:
            report = json.loads((held / scope / "report.json").read_text())
        except (OSError, ValueError):
            report = None  # unreadable: made again under this name
        if report is not None:
            # filed under this name too: the next ask for it needs no lookup
            _file(out_dir.parent, canon, [song_key(query)], held.name, whole)
            return held / scope / "full.wav", report
    lines = _stage("lyrics", lambda: fetch_lrc(songmid))
    if screen is not None and not screen("\n".join(text for _t, text in lines)):
        raise CoverError("lyrics did not pass the content screen")
    # each shape keeps to its own directory; nothing is written for a refused song
    area = out_dir / scope
    area.mkdir(parents=True, exist_ok=True)
    # What to sing is judged by what the throat can do (user call 2026-12-16):
    # an excerpt tries the chorus first — the take with the hook — and drops
    # to the opening verse only when the chorus take comes out provably weak
    # (both conversions garbled). A song with no chorus to locate sings the
    # verse, as one cut.
    if whole:
        cuts, chosen = [plan_cut(lines, whole)], "whole"
    else:
        chorus, verse = plan_cut(lines, prefer="chorus"), plan_cut(lines)
        # no chorus locatable: plan_cut fell back to the verse, and the two
        # cuts are the same one — no fallback to burn a second render on
        cuts = [chorus, verse] if (chorus.start, chorus.end) != (verse.start, verse.end) \
            else [verse]
        chosen = "chorus" if len(cuts) == 2 else "verse"
    cut = cuts[0]

    # QQ's name finds the song better than what was typed ('艾辰的错位时空'):
    # the singer is no longer taken for part of the title.
    sources = bili_search(named, opener or browser(), named.split()[0])[:MAX_SOURCES]
    source = None
    for i, bvid in enumerate(sources):
        source = _stage("download", download_audio, bvid, area)
        _stage("slice", slice_audio, source, cut.start,
               min(cut.end, media_duration(source)) - cut.start, area / "cut.wav")
        if i:  # the stems of the source that did not sing are not this one's
            cleanup(area, ("sep",))
        vocals, backing = _stage("separate", separate, area / "cut.wav", area, tc)
        try:
            share = check_source(vocals, backing)
        except CoverError as e:
            if i == len(sources) - 1:
                raise CoverError(f"no source with singing among {len(sources)} tried "
                                 f"(last: {e})") from None
            log.warning("source %s: %s; trying the next one", bvid, e)
            continue
        log.info("source %s sings: vocal stem %+.1f dB against the backing", bvid, share)
        break
    for attempt, cut in enumerate(cuts):
        if attempt:  # the fallback verse: slice and separate its own cut
            _stage("slice", slice_audio, source, cut.start,
                   min(cut.end, media_duration(source)) - cut.start, area / "cut.wav")
            cleanup(area, ("sep",))
            vocals, backing = _stage("separate", separate, area / "cut.wav", area, tc)
            chosen = "verse"
        lead, harmony = _stage("lead only", lead_only, vocals, area, tc)
        lead, harmony, swapped = order_stems(vocals, lead, harmony)
        harmony_db = _stage("lead check", check_lead, vocals, lead, harmony)
        if swapped:
            log.warning("the separator's outputs were swapped for %r: the singer was under "
                        "'Instrumental'; harmonies could not be told from the lead", query)
        converted = _stage("convert", convert, lead, area, tc)
        # Rule 4: the conversion is a lottery; a garbled take is made again, and
        # the better of the two is sung. Nothing earlier is lost to a re-roll.
        diction = _stage("diction check", check_diction, lead, converted, tc)
        if not diction.get("skipped") and diction["cer"] > MAX_CER:
            log.warning("take 1 came out garbled (CER %.2f > %.2f); converting again",
                        diction["cer"], MAX_CER)
            take1 = area / "vc-take1.wav"
            converted.replace(take1)
            again = _stage("convert again", convert, lead, area, tc)
            redone = _stage("diction check", check_diction, lead, again, tc)
            if redone["cer"] < diction["cer"]:
                converted, diction = again, redone
            else:  # the first take was the better one; bring its file back, or the
                # mix reads the second take under the first take's score
                take1.replace(converted)
        if (attempt + 1 < len(cuts) and not diction.get("skipped")
                and diction["cer"] > MAX_CER):
            # The chorus take is provably weak — the top notes were where the
            # conversion faltered (live 2026-12-15 七里香, every note gone or
            # hollow). The verse keeps to one plain range: it gets this cut's
            # stems made again rather than a bad chorus sung (user call
            # 2026-12-16: judge by the whole take, not by which part it is).
            log.warning("chorus take weak (CER %.2f after a re-roll); singing the "
                        "opening verse instead", diction["cer"])
            cleanup(area, ("sep", "lead", "vc"))  # the verse's own stems, made fresh
            continue
        # Rule 5: the machine's yardstick (can whisper still hear every word) and
        # the operator's ear (does it glide, does it sound like her) do not agree
        # in the deep red either — 七里香 2026-12-15: CER 0.90 machine-refused, the
        # ear passed it. A take past the line is still finished and left for the
        # ear in pending; the render still fails, so nothing unclear is sung unheard.
        unclear = diction["cer"] > CER_GIVE_UP
        break

    # Rule 3: the whole song is sung from its first line, nothing trimmed off
    # the head; an excerpt opens on its entry line's breath, nothing earlier.
    unchecked = _stage("mix", mix, converted, backing, cut.mix_start,
                       area / "cover-unchecked.wav")
    sync = _stage("sync check", check_sync, unchecked, backing, converted, lead,
                  cut.mix_start)

    unchecked.replace(area / "cover.wav")
    intro = area / "intro.wav"
    if not intro.exists():
        _stage("intro", make_intro, named.split()[0], intro, tc)  # QQ's title, singer left out
    full = _stage("finish", finish, area / "cover.wav", intro, area / "full.wav")
    report = {"song": named, "out": str(area),
              "scope": scope,
              "chosen": chosen,
              # which upload sang, and how its mix balanced — the first thing
              # to look at when a cover sounds thin (2026-12-16 豆浆油条)
              "source": {"bvid": bvid, "vocal_db": round(share, 1)},
              "cut": {"start": round(cut.start, 3), "end": round(cut.end, 3),
                      "entry": round(cut.entry, 3) if cut.entry is not None else None,
                      "first_line": lines[0][1]},
              "harmony_removed_db": round(harmony_db, 1),
              # True when the cover is the whole vocal stem: no harmony could be
              # told apart from the lead, so only a listener can clear it.
              "stems_swapped": swapped,
              "sync": sync,
              "diction": diction,
              "canonical": canon,
              "seconds": round(media_duration(full), 2)}
    (area / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    _file(out_dir.parent, canon, [song_key(query)], out_dir.name, whole)
    # Last, with the verdict on disk: a failed render keeps its scratch, a
    # finished one leaves only the cover and the report.
    cleanup(area)
    if unclear:
        raise CoverError(f"converted singing is not provably clear: CER "
                         f"{diction['cer']:.2f} over {diction['windows']} windows")
    return full, report


# ---------- operator commands ----------

def main(argv: list[str] | None = None) -> int:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    ap = argparse.ArgumentParser(
        prog="python -m xiaozhi.cover",
        description="render <song> [artist] | pending | approve <song> | reject <song>")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="render now (the bot does this in the background)")
    r.add_argument("song", nargs="+")
    r.add_argument("--out", help="work directory (default: one per song)")
    r.add_argument("--alt", default="", help="same request, last word kept in the title")
    r.add_argument("--whole", action="store_true",
                   help="sing the whole song, not the verse excerpt")
    sub.add_parser("pending", help="covers waiting for a verdict")
    for name in ("approve", "reject"):
        p = sub.add_parser(name, help=f"give the verdict on a rendered cover ({name})")
        p.add_argument("song", help="a word of the song's name")
    args = ap.parse_args(argv)

    if args.cmd == "render":
        from .guard import Guard

        query = " ".join(args.song)
        out_dir = Path(args.out) if args.out else work_dir(query)
        try:
            # what is about to be sung is read first, as any outgoing text is
            final, report = render(query, out_dir, alt=args.alt, whole=args.whole,
                                   screen=lambda text: Guard.clean(text, 1_000_000)[0])
        except CoverError as e:
            print(f"REJECTED: {e}")
            return 1
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print("DONE:", final)
        return 0

    pending = pending_reviews()
    if args.cmd == "pending":
        for p in pending:
            print(f"{p['key']}\t{p['seconds']}s\t{p['full']}")
        print(f"{len(pending)} cover(s) waiting for a verdict")
        return 0

    # A word of the title is enough; it must pick out exactly one cover.
    word = song_key(args.song)
    hits = [p for p in pending if word in p["key"]]
    if len(hits) != 1:
        print(f"{len(hits)} pending covers match {args.song!r}; "
              f"one of: {[p['key'] for p in pending]}")
        return 1
    record_review(hits[0]["key"], args.cmd == "approve")
    print(f"{'approved' if args.cmd == 'approve' else 'rejected'}: {hits[0]['song']}")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
