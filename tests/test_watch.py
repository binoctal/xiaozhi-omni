"""The watch pipeline and plugin: a video the group pointed at is downloaded,
heard and seen, then talked about (ADR 0003 stage 1)."""
from __future__ import annotations

import random
import subprocess
from types import SimpleNamespace
from pathlib import Path

import pytest

from xiaozhi import watch
from xiaozhi.brain import Brain, _decision
from xiaozhi.core.job import Job
from xiaozhi.plugins import REGISTRY
from xiaozhi.plugins import watch as watch_plugin


# ---------- what counts as a bilibili link ----------

def test_a_full_bilibili_url_is_found():
    assert (watch.find_bili("看看 https://www.bilibili.com/video/BV1qD4y1U7fs 这个")
            == "https://www.bilibili.com/video/BV1qD4y1U7fs")
    assert (watch.find_bili("m.bilibili.com/video/BV1qD4y1U7fs?spm=xx")
            == "https://www.bilibili.com/video/BV1qD4y1U7fs")


def test_a_short_link_is_resolved_to_its_page(monkeypatch):
    monkeypatch.setattr(watch, "_resolve_short",
                        lambda code: "https://www.bilibili.com/video/BV1short0p0")
    assert (watch.find_bili("https://b23.tv/AbCdEf 来看这个")
            == "https://www.bilibili.com/video/BV1short0p0")


def test_other_links_and_plain_text_are_not_videos():
    assert watch.find_bili("看看 https://example.com/a") is None
    assert watch.find_bili("https://www.youtube.com/watch?v=x") is None
    assert watch.find_bili("没有链接的一句话") is None
    assert watch.find_bili("") is None


# ---------- the pipeline, with every stage faked ----------

def test_a_half_hour_video_is_watched_coarse(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "whole_minutes", lambda url: 42.0)
    monkeypatch.setattr(watch, "probe_minutes", lambda v: 42.0)
    monkeypatch.setattr(watch, "download", lambda url, out: out / "video.mp4")
    monkeypatch.setattr(watch, "speech", lambda v, out, w: "")
    seen = watch.watch("https://www.bilibili.com/video/BV1qD4y1U7fs", tmp_path, "/no/whisper")
    assert seen["coarse"] and not seen["capped"] and seen["frames"] == []


def test_an_hour_and_a_half_video_is_capped_at_an_hour(tmp_path, monkeypatch):
    monkeypatch.setattr(watch, "whole_minutes", lambda url: 95.0)
    monkeypatch.setattr(watch, "probe_minutes", lambda v: 60.0)  # what actually landed
    monkeypatch.setattr(watch, "download", lambda url, out: out / "video.mp4")
    monkeypatch.setattr(watch, "speech", lambda v, out, w: "")
    seen = watch.watch("https://www.bilibili.com/video/BV1qD4y1U7fs", tmp_path, "/no/whisper")
    assert seen["capped"] and seen["full_minutes"] == 95.0


def test_cap_minutes_is_configurable(tmp_path, monkeypatch):
    watch.configure({"cap_minutes": 5})
    try:
        monkeypatch.setattr(watch, "whole_minutes", lambda url: 9.0)
        monkeypatch.setattr(watch, "probe_minutes", lambda v: 5.0)
        monkeypatch.setattr(watch, "download", lambda url, out: out / "video.mp4")
        monkeypatch.setattr(watch, "speech", lambda v, out, w: "")
        seen = watch.watch("https://www.bilibili.com/video/BV1qD4y1U7fs", tmp_path, "/no/whisper")
        assert seen["capped"]
    finally:
        watch.configure(None)
        watch._CONFIG["cap_minutes"] = watch.CAP_MINUTES


def test_a_non_bilibili_url_is_refused(tmp_path):
    with pytest.raises(watch.WatchError, match="not a bilibili page"):
        watch.watch("https://example.com/a", tmp_path, "/no/whisper")


def test_a_talk_is_heard_without_stills(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(watch, "download",
                        lambda url, out: ran.append("download") or out / "video.mp4")
    monkeypatch.setattr(watch, "stills",
                        lambda v, out: ran.append("stills") or [out / "frame-001.jpg"] * watch.FRAMES)
    monkeypatch.setattr(watch, "speech",
                        lambda v, out, w: ran.append("speech") or "视频里说的话")
    monkeypatch.setattr(watch, "whole_minutes", lambda url: None)
    monkeypatch.setattr(watch, "probe_minutes", lambda v: 5.0)
    seen = watch.watch("https://www.bilibili.com/video/BV1qD4y1U7fs", tmp_path, "/no/whisper")
    assert seen["bvid"] == "BV1qD4y1U7fs"
    assert seen["minutes"] == 5.0
    assert seen["transcript"] == "视频里说的话"
    assert seen["frames"] == []  # the words never point at the screen
    assert ran == ["download", "speech"]


def test_a_tutorial_gets_its_stills(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(watch, "download",
                        lambda url, out: ran.append("download") or out / "video.mp4")
    monkeypatch.setattr(watch, "stills",
                        lambda v, out: ran.append("stills") or [out / "frame-001.jpg"] * watch.FRAMES)
    monkeypatch.setattr(watch, "speech",
                        lambda v, out, w: ran.append("speech") or "如图所示配置参数")
    monkeypatch.setattr(watch, "whole_minutes", lambda url: None)
    monkeypatch.setattr(watch, "probe_minutes", lambda v: 5.0)
    seen = watch.watch("https://www.bilibili.com/video/BV1qD4y1U7fs", tmp_path, "/no/whisper")
    assert ran == ["download", "speech", "stills"]
    assert len(seen["frames"]) == watch.FRAMES


def test_needs_stills_reads_the_words_for_screen_pointers():
    assert watch.needs_stills("下一步如图所示安装驱动")
    assert watch.needs_stills("大家看屏幕上的操作")
    assert not watch.needs_stills("今天聊聊天气和心情")
    assert not watch.needs_stills("")


def test_segments_fold_into_timestamped_lines():
    seg = lambda start, end, text: SimpleNamespace(start=start, end=end, text=text)
    said = watch._stamped([
        seg(0.0, 6.0, " 开场白"), seg(6.0, 12.0, "第二句"),
        seg(50.0, 58.0, " 新一段"), seg(58.0, 64.0, "接着说")])
    assert said == "[00:00] 开场白第二句\n[00:50] 新一段接着说"


def _fake_whisper(monkeypatch, tmp_path, language, probability):
    """A wav that exists and a model that heard `language` at `probability`;
    the calls it took are recorded so a re-listen can be told apart."""
    import wave

    wav = tmp_path / "speech.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\0\0" * 8000)
    calls: list[str | None] = []

    def transcribe(audio, **kwargs):
        calls.append(kwargs.get("language"))
        seg = SimpleNamespace(text=" 一句 ")
        info = SimpleNamespace(language=language, language_probability=probability)
        return iter([seg]), info

    monkeypatch.setattr("faster_whisper.WhisperModel",
                        lambda *a, **k: SimpleNamespace(transcribe=transcribe))
    return calls


def test_an_unsure_ear_is_reheard_as_chinese(tmp_path, monkeypatch):
    calls = _fake_whisper(monkeypatch, tmp_path, language="ru", probability=0.28)
    assert watch.speech(tmp_path / "v.mp4", tmp_path, str(tmp_path)) == "[00:00] 一句"
    assert calls == [None, "zh"]


def test_a_sure_ear_keeps_its_language(tmp_path, monkeypatch):
    calls = _fake_whisper(monkeypatch, tmp_path, language="ja", probability=0.9)
    watch.speech(tmp_path / "v.mp4", tmp_path, str(tmp_path))
    assert calls == [None]


def test_chinese_is_not_reheard(tmp_path, monkeypatch):
    calls = _fake_whisper(monkeypatch, tmp_path, language="zh", probability=0.3)
    watch.speech(tmp_path / "v.mp4", tmp_path, str(tmp_path))
    assert calls == [None]


def test_probe_minutes_reads_the_container(monkeypatch):
    out = SimpleNamespace(stdout=b'{"format": {"duration": "90.0"}}')
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: out)
    assert watch.probe_minutes(Path("x.mp4")) == pytest.approx(1.5)


def test_a_stage_that_hangs_dies_as_its_own_stage(monkeypatch):
    def hang(*a, **k):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(subprocess, "run", hang)
    with pytest.raises(watch.WatchError, match="did not finish"):
        watch._run(["sleep", "10"], "download")


# ---------- the plugin: ack now, talk when it is done ----------

def _bot(brain=None, root=None):
    bot = SimpleNamespace(rng=random.Random(7), pending=[])
    bot.covers = SimpleNamespace(root=root or Path("/tmp/covers"))
    bot.brain = brain or SimpleNamespace(
        comment_on_video=lambda *a, **k: ("关于视频的一句话", ""))
    bot.context_for = lambda job: []
    return bot


def _job(text, quoted=""):
    return Job("小王", "text", text, group="测试", quoted_url=quoted)


def test_a_video_ask_is_acked_and_the_talk_lands_in_pending(monkeypatch):
    seen_calls = []

    def fake_watch(url, root, whisper):
        seen_calls.append((url, root, whisper))
        return {"url": url, "bvid": "BV1qD4y1U7fs", "minutes": 5.0,
                "frames": ["/tmp/f.jpg"] * watch.FRAMES, "transcript": "说的话"}

    monkeypatch.setattr(watch, "watch", fake_watch)
    from xiaozhi import cover as cover_mod
    monkeypatch.setattr(cover_mod, "TOOLCHAIN", SimpleNamespace(whisper="/w"))
    started = []

    class _Thread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            started.append(True)

    monkeypatch.setattr(watch_plugin.threading, "Thread", _Thread)
    bot = _bot()
    line = watch_plugin.answer(bot, _job("看看 https://www.bilibili.com/video/BV1qD4y1U7fs"))
    assert line in watch_plugin.ACKS and started == [True]
    watch_plugin._watch_and_say(bot, "https://www.bilibili.com/video/BV1qD4y1U7fs",
                                _job("看看这个"))
    assert seen_calls and seen_calls[0][2] == "/w"
    assert [j.kind for j in bot.pending] == ["watch"]
    assert bot.pending[0].question == "关于视频的一句话"
    assert bot.pending[0].image == ""  # the brain picked no still: none rides


def test_the_picked_still_is_carried_by_the_pending_job(monkeypatch):
    def fake_watch(url, root, whisper):
        return {"url": url, "bvid": "BV1qD4y1U7fs", "minutes": 5.0,
                "frames": ["/home/user/xiaozhi-home/tmp/covers/w/frame-000.jpg",
                           "/home/user/xiaozhi-home/tmp/covers/w/frame-001.jpg"],
                "transcript": "说的话"}

    monkeypatch.setattr(watch, "watch", fake_watch)
    from xiaozhi import cover as cover_mod
    monkeypatch.setattr(cover_mod, "TOOLCHAIN", SimpleNamespace(whisper="/w"))
    monkeypatch.setattr(watch_plugin.threading, "Thread",
                        lambda *a, **k: SimpleNamespace(start=lambda: None))
    bot = _bot(brain=SimpleNamespace(
        comment_on_video=lambda *a, **k: ("第二张图说明问题", "/home/user/xiaozhi-home/tmp/covers/w/frame-001.jpg")))
    watch_plugin.answer(bot, _job("看看 https://www.bilibili.com/video/BV1qD4y1U7fs"))
    watch_plugin._watch_and_say(bot, "https://www.bilibili.com/video/BV1qD4y1U7fs", _job("看看"))
    assert bot.pending[0].image.endswith("frame-001.jpg")


def test_a_failed_watch_says_so(monkeypatch):
    def boom(url, root, whisper):
        raise watch.WatchError("stage 'download' failed (1): nope")

    monkeypatch.setattr(watch, "watch", boom)
    from xiaozhi import cover as cover_mod
    monkeypatch.setattr(cover_mod, "TOOLCHAIN", SimpleNamespace(whisper="/w"))
    bot = _bot()
    watch_plugin._watch_and_say(bot, "https://www.bilibili.com/video/BV1qD4y1U7fs", _job("看"))
    assert [j.kind for j in bot.pending] == ["notice"]
    assert bot.pending[0].question == watch_plugin.FAILED


def test_a_too_long_watch_says_that(monkeypatch):
    def too_long(url, root, whisper):
        raise watch.WatchError("video runs 30 minutes; over the 10 a watch takes in")

    monkeypatch.setattr(watch, "watch", too_long)
    from xiaozhi import cover as cover_mod
    monkeypatch.setattr(cover_mod, "TOOLCHAIN", SimpleNamespace(whisper="/w"))
    bot = _bot()
    watch_plugin._watch_and_say(bot, "https://www.bilibili.com/video/BV1qD4y1U7fs", _job("看"))
    assert bot.pending[0].question == watch_plugin.TOO_LONG


def test_no_link_is_asked_for_one():
    bot = _bot()
    assert watch_plugin.answer(bot, _job("给我讲个视频")) in watch_plugin.NO_LINK


def test_a_non_bilibili_link_is_declined():
    bot = _bot()
    line = watch_plugin.answer(bot, _job("看看 https://example.com/a 这个视频"))
    assert line in watch_plugin.NOT_A_VIDEO


# ---------- the brain: stills plus transcript, strong model ----------

def _brain(*answers):
    b = Brain.__new__(Brain)
    b.context_n, b.max_chars, b.model, b.model_strong = 8, 120, "weak", "strong"
    b.use_strong = False
    b.calls = []
    queued = iter(answers)
    b._ask = lambda system, messages, max_tokens=300, strong=False, tools=None: (
        b.calls.append((system, messages, strong)) or next(queued))
    return b


def _stills(tmp_path):
    paths = []
    for i in range(watch.FRAMES):
        p = tmp_path / f"frame-{i:03d}.jpg"
        p.write_bytes(b"\xff\xd8jpeg")
        paths.append(str(p))
    return paths


def test_the_talk_sees_every_still_and_the_transcript(tmp_path):
    b = _brain(_plain_blocks("这视频讲了个道理，挺有意思"))
    seen = {"frames": _stills(tmp_path), "transcript": "视频说的话", "minutes": 5.0}
    said, still = b.comment_on_video("小王", "看看这个", [("小王", "看看这个")], seen)
    assert said == "这视频讲了个道理，挺有意思"
    assert still == ""  # no 【发图】line: nothing rides along
    _s, messages, strong = b.calls[0]
    assert strong  # the weak model cannot see
    content = messages[0]["content"]
    images = [b for b in content if b["type"] == "image"]
    text = next(b for b in content if b["type"] == "text")
    assert len(images) == watch.FRAMES
    assert "视频说的话" in text["text"] and "5 分钟" in text["text"]


def test_an_empty_transcript_is_said_to_be_empty(tmp_path):
    b = _brain(_plain_blocks("没听出有人说话，画面是风景"))
    seen = {"frames": _stills(tmp_path), "transcript": "", "minutes": 2.0}
    b.comment_on_video("小王", "看看", [], seen)
    text = next(b for b in b.calls[0][1][0]["content"] if b["type"] == "text")
    assert "没听出有人说话" in text["text"]


def test_a_picked_still_rides_with_the_talk_and_the_marker_line_does_not(tmp_path):
    frames = _stills(tmp_path)
    b = _brain(_plain_blocks("第二张图那个实验装置最说明问题\n【发图】frame-001.jpg"))
    said, still = b.comment_on_video("小王", "看看", [], {"frames": frames, "transcript": "x"})
    assert said == "第二张图那个实验装置最说明问题"
    assert still == frames[1]


def test_a_still_name_the_model_was_never_shown_is_not_sent(tmp_path):
    frames = _stills(tmp_path)
    b = _brain(_plain_blocks("讲得好\n【发图】frame-999.jpg"))
    said, still = b.comment_on_video("小王", "看看", [], {"frames": frames, "transcript": "x"})
    assert said == "讲得好" and still == ""


def test_no_stills_means_no_pick_to_make():
    from xiaozhi.brain import _split_still
    assert _split_still("看完了\n【发图】frame-001.jpg", []) == ("看完了\n【发图】frame-001.jpg", "")


def _plain_blocks(text):
    return [{"type": "text", "text": text}]


# ---------- the registry and the decision ----------

def test_watch_is_offered_and_picked():
    names = [t["name"] for t in REGISTRY.tools()]
    assert "watch" in names
    assert REGISTRY.rule().endswith("选 watch；") or "选 watch；" in REGISTRY.rule()
    d = _decision([{"type": "tool_use", "name": "watch", "input": {}}])
    assert d.tool == "watch"
