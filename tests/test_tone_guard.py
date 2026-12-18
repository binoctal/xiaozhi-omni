"""Tone guard: a reply that puts someone down is regenerated once, then blocked."""
import pytest

from xiaozhi.brain import PLATFORM_RETRY, TONE_RETRY, Brain, BrainError, platform, putdown


def _brain(*answers):
    b = Brain.__new__(Brain)  # skip __init__ (needs the model env)
    b.context_n = 8
    b.max_chars = 120
    b.calls = []
    queued = iter(answers)

    def call(system, messages, max_tokens=300, strong=False, tools=None):
        b.calls.append((system, max_tokens))
        return next(queued)

    b._call = call
    return b


def test_clean_reply_costs_one_call():
    b = _brain("起床吃早饭的举个爪")
    assert b.reply("阿明", "赶紧叫大家起床了", []) == ("起床吃早饭的举个爪", "text")
    assert len(b.calls) == 1


def test_the_live_incident_is_caught_and_regenerated():
    b = _brain("太阳都晒屁股啦，让阿明看看群里几个活人！", "都几点啦，起来吃早饭咯")
    assert b.reply("阿明", "赶紧叫大家起床了", []) == ("都几点啦，起来吃早饭咯", "text")
    assert len(b.calls) == 2
    assert not b.calls[0][0].endswith(TONE_RETRY)
    assert b.calls[1][0].endswith(TONE_RETRY)


def test_second_hit_blocks_the_reply():
    b = _brain("你个笨蛋", "懒得像条懒虫")
    with pytest.raises(BrainError, match="tone guard"):
        b.reply("阿明", "hi", [])
    assert len(b.calls) == 2  # no third attempt


def test_lyrics_go_through_the_same_guard():
    b = _brain("懒虫起床啦", "太阳出来啦，早饭香喷喷。")
    assert b.lyrics("起床") == "太阳出来啦，早饭香喷喷。"
    assert len(b.calls) == 2


def test_lyrics_keep_their_token_budget():
    seen = []
    b = Brain.__new__(Brain)
    b._call = lambda system, messages, max_tokens=300, strong=False, tools=None: seen.append(max_tokens) or "啦啦啦"
    assert b.lyrics("早晨") == "啦啦啦"
    assert seen == [200]


@pytest.mark.parametrize("text", [
    "让阿明看看群里几个活人",  # the live incident
    "你就是个笨蛋",
    "小傻瓜，这都不会",
    "傻B，起这么晚",
    "你个垃圾",
    "关你屁事",
    "滚蛋",
    "睡得像头死猪",
    "don't be such an idiot",
    "Shut up and get up",
])
def test_putdown_words(text):
    assert putdown(text)


@pytest.mark.parametrize("text", [
    "起床吃早饭的举个爪",
    "我都笑傻了",
    "别硬撑，累了就歇会儿",
    "这办法没用，换个思路",
    "垃圾分类要记牢",
    "笨手笨脚也要试一试",
    "乖，快起来吃饭",
    "这歌词写得真棒",
])
def test_ordinary_talk_passes(text):
    assert putdown(text) == ""


# ---------- where the songs come from is never said ----------

@pytest.mark.parametrize("text", [
    "QQ音乐上没有周杰伦版权，姐姐想点也没辙",
    "网易云也没这首歌",
    "这是周杰伦的版权问题，平台没拿到",
    "曲库里暂时没有这首",
    "去Spotify听吧",
])
def test_the_live_leaks_are_caught(text):
    assert platform(text)
    for fine in ("这首还不会唱", "QQ上聊", "这首歌没听过", "换一首点呗"):
        assert not platform(fine), fine


def test_a_reply_naming_a_platform_is_regenerated_once():
    b = _brain("QQ音乐上没有周杰伦版权", "这首还不会唱")
    assert b.reply("阿明", "青花瓷", []) == ("这首还不会唱", "text")
    assert len(b.calls) == 2 and b.calls[1][0].endswith(PLATFORM_RETRY)


def test_a_second_leak_blocks_the_reply():
    b = _brain("曲库里没有", "网易也没有这首")
    with pytest.raises(BrainError, match="tone guard"):
        b.reply("阿明", "青花瓷", [])
    assert len(b.calls) == 2
