"""Watch a video the group pointed at (ADR 0003, stage 1: watch it, then
talk about it in the group).

What a watch is: the video is downloaded from its public page, its speech is
transcribed and a handful of stills are taken — nothing is visited on the
site, nothing is logged in, nothing is posted. What the bot knows afterwards
is what it heard and what it saw, and that is what it talks about.

The stages are sized to stay a background errand, not a second cover queue:
one video at a time, its first part and first hour at most, scratch under the
covers root, everything measured with a deadline like every other model stage.
A talk is heard only; stills are fetched when the words point at the screen.
"""
from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from pathlib import Path

import logging

import numpy as np

log = logging.getLogger("watch")

# ---------- the plan, in numbers ----------

FULL_MINUTES = 30.0  # up to this the talk is detailed; past it the take is coarse
CAP_MINUTES = 60.0   # past this only the first hour is watched (and said so)
FRAMES = 6           # stills spread over the video: what the eyes get
FRAME_WIDTH = 720    # tall enough to read, small enough to stay a background errand
DEADLINE = {"download": 900.0, "probe": 60.0, "stills": 120.0, "speech": 60.0,
            "meta": 60.0, "transcribe": 2400.0}

# ---------- errors ----------


class WatchError(Exception):
    """Why this video could not be watched, in words the log keeps."""


_CONFIG = {"enabled": True, "cap_minutes": CAP_MINUTES}


def configure(section: dict | None) -> None:
    """Tunables from the config's watch section. Defaults keep the module
    self-sufficient without one; enabled=false turns the plugin away."""
    if section:
        _CONFIG.update({k: section[k] for k in _CONFIG if k in section})
        _CONFIG["cap_minutes"] = float(_CONFIG["cap_minutes"])


def _run(argv: list[str], stage: str) -> None:
    """One stage, bounded: a watch that hangs must die as its own stage, not
    take the thread with it."""
    try:
        subprocess.run(argv, check=True, capture_output=True,
                       timeout=DEADLINE[stage])
    except subprocess.TimeoutExpired:
        raise WatchError(f"stage {stage!r} did not finish within {DEADLINE[stage]:.0f}s") from None
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or b"")[-300:].decode("utf8", "replace").strip()
        raise WatchError(f"stage {stage!r} failed ({e.returncode}): {tail}") from None


# ---------- what counts as a video link ----------

_BILI = re.compile(r"(?:https?://)?(?:www\.|m\.)?bilibili\.com/video/(BV[0-9A-Za-z]+)", re.I)
_B23 = re.compile(r"(?:https?://)?b23\.tv/([0-9A-Za-z]+)", re.I)


def _resolve_short(code: str) -> str:
    """Where a b23.tv short link lands, followed by hand: http.client eats
    repeated Set-Cookie headers, and a cookie-less loop is how a link reader
    died before (feishu, 2026-12-14)."""
    url = f"https://b23.tv/{code}"
    for _hop in range(8):
        req = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.geturl() or url
        except urllib.error.HTTPError as e:
            where = e.headers.get("Location")
            if not where:
                raise WatchError(f"short link b23.tv/{code} did not open") from None
            url = where
    raise WatchError(f"short link b23.tv/{code} kept redirecting")


def find_bili(text: str) -> str | None:
    """The bilibili page URL in `text`, its short link resolved; None when
    the message does not point at one."""
    if not text:
        return None
    m = _BILI.search(text)
    if m:
        return f"https://www.bilibili.com/video/{m.group(1)}"
    m = _B23.search(text)
    if m:
        try:
            landed = _resolve_short(m.group(1))
        except WatchError:
            log.warning("b23.tv/%s did not resolve; trying it as a page url", m.group(1))
            landed = f"https://b23.tv/{m.group(1)}"
        again = _BILI.search(landed)
        return (f"https://www.bilibili.com/video/{again.group(1)}"
                if again else landed)
    return None


# ---------- the pipeline ----------

def probe_minutes(video: Path) -> float:
    """How long the video runs, read off the container."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "json", str(video)], capture_output=True, timeout=DEADLINE["probe"])
    try:
        return float(json.loads(out.stdout)["format"]["duration"]) / 60.0
    except (KeyError, ValueError) as e:
        raise WatchError(f"could not read the video's length: {e}") from None


def whole_minutes(url: str) -> float | None:
    """How long the whole first part runs, read before anything is fetched.
    None when the page will not say (a capped download still lands, just
    without its full length known)."""
    try:
        out = subprocess.run(["yt-dlp", "--skip-download", "--print", "%(duration)s",
                              "-I", "1", url], capture_output=True, timeout=DEADLINE["meta"])
    except subprocess.TimeoutExpired:
        return None
    try:
        return float(out.stdout.decode().strip().splitlines()[-1]) / 60.0
    except (IndexError, ValueError):
        return None


def download(url: str, out_dir: Path) -> Path:
    """The video itself, read at a height the eyes need and no higher: a
    watch is a background errand, not an archive. Only the first part, and
    only the first CAP_MINUTES of it — past that the group asked for a
    take, not a screening."""
    out_dir.mkdir(parents=True, exist_ok=True)
    video = out_dir / "video.mp4"
    if not video.exists():
        for attempt in (1, 2, 3):
            try:
                _run(["yt-dlp", "-f", "bv*[height<=720]+ba/b",
                      "--merge-output-format", "mp4",
                      "-I", "1",
                      "--download-sections", f"*0-{int(_CONFIG['cap_minutes'] * 60)}",
                      "-o", str(video), url], "download")
                break
            except WatchError as e:
                if "failed" not in str(e) or attempt == 3:
                    raise
                log.warning("download of %s dropped (try %d): %s", url, attempt, e)
    return video


def stills(video: Path, out_dir: Path) -> list[Path]:
    """FRAMES stills spread evenly over the video, top-and-tail included."""
    out_dir.mkdir(parents=True, exist_ok=True)
    have = sorted(out_dir.glob("frame-*.jpg"))
    if len(have) >= FRAMES:
        return have[-FRAMES:]
    minutes = probe_minutes(video)
    _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
          "-vf", f"fps={FRAMES / (minutes * 60):.6f},scale={FRAME_WIDTH}:-2",
          "-frames:v", str(FRAMES), str(out_dir / "frame-%03d.jpg")], "stills")
    made = sorted(out_dir.glob("frame-*.jpg"))
    if not made:
        raise WatchError("no stills came out of the video")
    return made


def speech(video: Path, out_dir: Path, whisper_dir: str) -> str:
    """What the video says, transcribed with its times: one [mm:ss] line per
    stretch of speech, the shape a chaptered summary quotes. The language is
    left to the model to hear: a bilibili link is as often an anime clip as a
    talk. An unsure ear, though, is not trusted: the model once called a
    chinese song russian at 0.28, so a low-confidence non-chinese verdict is
    re-heard as chinese — the page leans that way, and a sure verdict (a
    japanese clip usually is) keeps its language."""
    wav = out_dir / "speech.wav"
    if not wav.exists():
        _run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
              "-vn", "-ar", "16000", "-ac", "1", str(wav)], "speech")
    if not Path(whisper_dir).is_dir():
        log.warning("transcribe skipped: no whisper model at %s", whisper_dir)
        return ""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from faster_whisper import WhisperModel
        model = WhisperModel(whisper_dir, device="cpu", compute_type="int8",
                             local_files_only=True)
    # handed in as samples, not a path: this build's PyAV cannot open files for
    # faster-whisper (the cover pipeline has always read its audio in)
    from .cover import read_mono
    audio = read_mono(wav).astype(np.float32)
    kwargs = dict(beam_size=5, temperature=0.0,
                  condition_on_previous_text=False, word_timestamps=True)
    segments, info = model.transcribe(audio, **kwargs)
    if info.language != "zh" and info.language_probability < 0.5:
        log.warning("language heard as %s at %.2f; listening again as chinese",
                    info.language, info.language_probability)
        segments, _ = model.transcribe(audio, language="zh", **kwargs)
    return _stamped(segments)


CHUNK_SECONDS = 45.0  # how much speech one [mm:ss] line carries


def _stamped(segments) -> str:
    """Segments folded into [mm:ss] lines, a stretch of CHUNK_SECONDS each,
    so the talk that follows can cite where things were said."""
    def stamp(sec: float) -> str:
        m, s = divmod(max(0, int(sec)), 60)
        return f"[{m:02d}:{s:02d}]"

    lines: list[str] = []
    words: list[str] = []
    start = None
    for seg in segments:
        s, e = getattr(seg, "start", 0.0), getattr(seg, "end", 0.0)
        if start is not None and e - start >= CHUNK_SECONDS:
            lines.append(f"{stamp(start)} " + "".join(w for w in words if w))
            words, start = [], None
        if start is None:
            start = s
        text = getattr(seg, "text", "").strip()
        if text:
            words.append(text)
    if words:
        lines.append(f"{stamp(start)} " + "".join(w for w in words if w))
    return "\n".join(lines).strip()


# when the words alone cannot carry the video — it shows things — the eyes
# are sent for. A false hit costs six stills; a miss costs a blind summary.
_VISUAL = re.compile(r"如图|看图|画面|演示|截图|操作|步骤|界面|图表|软件|安装|教程|对照|效果")


def needs_stills(transcript: str) -> bool:
    """True when the words point at what is shown: a tutorial says 如图, a
    demo says 大家看屏幕. A talk that never looks at itself stays ears-only."""
    return bool(_VISUAL.search(transcript or ""))


def watch(url: str, work_root: Path, whisper_dir: str) -> dict:
    """One video watched end to end: what it says, what it shows when the
    words point at the screen, how long it runs and whether only an hour of
    it was taken in. The scratch stays; a watch is cheap and a repeat ask is
    answered from it."""
    if "bilibili.com" not in url and "b23.tv" not in url:
        raise WatchError(f"not a bilibili page: {url}")
    m = _BILI.search(url)
    key = m.group(1) if m else url.rstrip("/").rsplit("/", 1)[-1]
    out_dir = Path(work_root) / "watched" / key
    whole = whole_minutes(url)
    video = download(url, out_dir)
    said = speech(video, out_dir, whisper_dir)
    # the ears first: stills only when the words point at the screen, so a
    # talk costs no frames and a tutorial gets its eyes
    frames = stills(video, out_dir) if needs_stills(said) else []
    minutes = probe_minutes(video)
    return {"url": url, "bvid": key, "minutes": minutes,
            "full_minutes": whole,
            "capped": whole is not None and whole > _CONFIG["cap_minutes"],
            "coarse": (whole if whole is not None else minutes) > FULL_MINUTES,
            "frames": [str(p) for p in frames], "transcript": said}
