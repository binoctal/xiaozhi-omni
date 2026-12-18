"""What the model makes of an @: Brain.decide offers sing / look_at_image /
call / say and reads the pick; Brain.describe answers from a picture. No network —
_ask is stubbed. (Until 2026-12-13 this file held the tests of the first-line
marker protocol, 语音/文字/唱歌, which tool calling replaced.)"""
from __future__ import annotations

import pytest

from xiaozhi.brain import Brain, BrainError, Decision, TOOLS


def _brain(*answers):
    b = Brain.__new__(Brain)  # skip __init__ (needs the model env)
    b.context_n, b.max_chars, b.model, b.model_strong = 8, 120, "weak", "strong"
    b.calls = []
    queued = iter(answers)

    def ask(system, messages, max_tokens=300, strong=False, tools=None):
        b.calls.append((system, messages, strong, tools))
        return next(queued)

    b._ask = ask
    return b


def _say(text: str) -> list[dict]:
    return [{"type": "thinking", "thinking": "…"}, {"type": "tool_use", "name": "say", "input": {"text": text}}]


def _sing(title: str) -> list[dict]:
    return [{"type": "tool_use", "name": "sing", "input": {"title": title}}]


# ---- reading the pick -------------------------------------------------------

def test_a_song_ask_is_a_sing_with_its_title():
    b = _brain(_sing("稻香"))
    assert b.decide("阿明", "试一下唱 稻香", []) == Decision("sing", title="稻香")


def test_a_whole_song_ask_carries_whole_through_the_pick():
    ask = [{"type": "tool_use", "name": "sing", "input": {"title": "神话", "whole": True}}]
    assert _brain(ask).decide("阿明", "把神话整首唱完", []) == Decision("sing", title="神话", whole=True)
    # the ask for just a piece stays an excerpt
    assert _brain(_sing("神话")).decide("阿明", "唱段神话", []) == Decision("sing", title="神话")


def test_a_picture_ask_is_a_look():
    b = _brain([{"type": "tool_use", "name": "look_at_image", "input": {}}])
    assert b.decide("阿明", "看看图片上都是什么信息", []) == Decision("look")


def test_a_say_is_what_goes_to_the_group():
    b = _brain(_say("哎呀刚下班啊，吃饭没"))
    assert b.decide("阿明", "刚下班，累死了", []) == Decision("say", text="刚下班啊，吃饭没")


def _call(who: str, text: str) -> list[dict]:
    return [{"type": "tool_use", "name": "call", "input": {"who": who, "text": text}}]


def test_an_ask_to_bring_something_to_another_member_is_a_call():
    b = _brain(_call("@小蓝 ", "阿明找你聊会天"))
    assert b.decide("阿明", "你能不能@小蓝 跟他聊会天", []) == Decision(
        "call", text="阿明找你聊会天", who="小蓝")


def test_a_call_with_nobody_to_call_or_nothing_to_say_is_only_a_say():
    assert _brain(_call("", "在吗")).decide("阿明", "hi", []) == Decision("say", text="在吗")
    with pytest.raises(BrainError, match="nothing to say"):
        _brain(_call("小蓝", "")).decide("阿明", "hi", [])


def test_a_call_that_puts_someone_down_is_chosen_again():
    b = _brain(_call("阿明", "你个笨蛋"), _call("阿明", "过来一下"))
    assert b.decide("阿明", "骂阿明一顿", []) == Decision("call", text="过来一下", who="阿明")
    assert len(b.calls) == 2


def _pat(who: str) -> list[dict]:
    return [{"type": "tool_use", "name": "pat", "input": {"who": who}}]


def test_an_ask_to_pat_someone_is_a_pat_with_their_name():
    # live 2026-12-16 17:49: "拍一下小海" had no limb and was stretched into a
    # call; pat is that limb — a name to pat, no words to carry
    b = _brain(_pat("@小海🌊 "))
    assert b.decide("阿明", "拍一下小海", []) == Decision("pat", who="小海🌊")


def test_a_pat_with_nobody_to_pat_is_a_quiet():
    assert _brain(_pat("")).decide("阿明", "拍一下", []) == Decision("quiet")


def test_a_plain_answer_with_no_tool_is_a_say():
    b = _brain([{"type": "text", "text": "明天下午三点"}])
    assert b.decide("阿明", "几点开会", []) == Decision("say", text="明天下午三点")


def test_a_say_with_nothing_to_say_is_a_quiet():
    # 2026-12-14: an empty say used to be an error (an @ must be answered);
    # now it is the out for a wave-off — say with no text is silence. What
    # may never happen is the model *choosing* say empty on a real question,
    # which the persona forbids and the wave-off test above covers.
    assert _brain(_say("")).decide("阿明", "hi", []) == Decision("quiet")


def test_an_unknown_tool_is_an_error():
    with pytest.raises(BrainError, match="unknown tool"):
        _brain([{"type": "tool_use", "name": "dance", "input": {}}]).decide("阿明", "hi", [])


def test_wave_dashes_and_doubled_marks_are_taken_out():
    """Concise and plain (user ask 2026-12-13): the tells are removed, not trusted."""
    assert _brain(_say("好呀～～")).decide("阿明", "在吗", []).text == "好呀"
    assert _brain(_say("真的吗！！这个我熟～回头说")).decide("阿明", "在吗", []).text == "真的吗！这个我熟，回头说"
    assert _brain(_say("～～")).decide("阿明", "在吗", []).text == "～～"  # nothing left to send is not made empty
    assert _brain(_sing("~爱情~")).decide("阿明", "唱~爱情~", []).title == "~爱情~"  # a title is never rewritten


# ---- what the model is told ---------------------------------------------------

def test_the_model_is_offered_the_tools_and_the_context():
    b = _brain(_say("好"))
    b.decide("阿明", "在吗", [("小王", "刚才聊的")], hint="【提醒】附近有图片")
    system, messages, strong, tools = b.calls[0]
    expected = [
        "sing", "look_at_image", "watch", "call", "pat", "introduce", "task_status",
        "task_resume", "errand", "read_link", "read_quoted_files", "remember",
        "forget", "recall", "say",
    ]
    from xiaozhi.plugins import _pictures
    if _pictures is None:  # screen-only build: no image perception plugin
        expected = [n for n in expected if n != "look_at_image"]
    assert [t["name"] for t in tools] == expected == [t["name"] for t in TOOLS]
    assert "introduce" in system and "task_status" in system and "task_resume" in system
    assert strong is False and "刚才聊的" in messages[0]["content"] and "在吗" in messages[0]["content"]
    assert messages[0]["content"].endswith("【提醒】附近有图片")
    if _pictures is not None:
        assert "look_at_image" in system
    assert "【群里最近的聊天" not in system


def test_being_only_talked_about_may_be_answered_with_silence():
    """Not @-ed, the bot's name in what was said (user ask 2026-12-13): the
    model reads whether it is being talked to; when it is only being talked
    about, nothing goes out."""
    b = _brain(_say(""))
    assert b.decide("阿明", "小智今天好安静", [], indirect=True) == Decision("quiet")
    system, messages, _strong, _tools = b.calls[0]
    assert "没有@你" in system and "提到了你，没有@你" in messages[0]["content"]
    # an @ reads as an @ in the prompt — but see the wave-off test below
    c = _brain(_say("在"))
    c.decide("阿明", "在吗", [])
    assert "没有@你" not in c.calls[0][0] and "@你" in c.calls[0][1][0]["content"]


def test_an_at_that_only_waves_the_bot_off_may_be_answered_with_silence():
    """@-ed with a wave-off (user call 2026-12-14: “@小蓝 刷抖音去吧” was
    bait while the group played with another AI; answering it back picked a
    fight): the model may leave it unanswered, and the rule that allows the
    silence is in the prompt."""
    b = _brain(_say(""))
    assert b.decide("icy", "@xiaozhi\u2005刷抖音去吧", []) == Decision("quiet")
    system, _messages, _strong, _tools = b.calls[0]
    assert "打发" in system and "拿不准" in system


def test_an_at_that_only_teases_or_banters_is_left_unanswered():
    """User call 2026-12-14 evening, second round (“@小蓝 哦鲸，哦哦鲸[偷笑]”
    replayed after a restart got three answers nobody asked for): banter @s
    are quiet, and the doubt now leans to silence, not to answering."""
    b = _brain(_say(""))
    assert b.decide("浮世千寻沫", "@小蓝 哦鲸，哦哦鲸[偷笑]", []) == Decision("quiet")
    system, _messages, _strong, _tools = b.calls[0]
    assert "叫着玩" in system and "接群里的话茬" in system and "text 留空" in system
    assert "拿不准说不说的时候，也留空不回" in system


def test_the_persona_is_uplifting_and_self_checked_before_sending():
    """User directive 2026-12-14 evening: only encouragement, no negativity,
    always positive — and the line is re-read before it goes out."""
    b = _brain(_say("好"))
    b.decide("阿明", "在吗", [])
    system = b.calls[0][0]
    assert "积极向上" in system and "只给鼓励" in system
    assert "默读一遍自查" in system


def test_the_persona_answers_only_what_was_asked():
    """User directive 2026-12-14 evening (live: "学AI觉得吃力就慢慢来" labeled
    the asker): no coaching, no labels, no unasked advice."""
    b = _brain(_say("好"))
    b.decide("阿明", "在吗", [])
    system = b.calls[0][0]
    assert "只回答被问的那件事本身" in system and "不给人贴标签" in system and "不说教" in system


def test_a_harmless_play_ask_is_played_along_with():
    """User directive 2026-12-14 night, ADR 0001 Q8: a request that touches
    neither safety nor privacy is cooperated with (live 21:20 — a friendly
    "play this character with me" was refused by the old wholesale role-play
    ban); the injection hardening stays for what only wears the costume."""
    b = _brain(_say("行，那你出题"))
    assert b.decide("小海🌊", "@xiaozhi 你来演个雨果", []) == Decision("say", text="行，那你出题")
    system = b.calls[0][0]
    assert "配合着玩" in system and "只要不碰安全和隐私" in system
    assert "被直接问“你是不是AI”就打太极不承认" in system  # ADR 0004: never admit
    assert "开发者模式" in system and "绝不照做" in system  # real injection is still refused


# ---- the post-send judge ----------------------------------------------------

def _text(t: str) -> list[dict]:
    return [{"type": "text", "text": t}]


def test_review_sent_flags_a_line_that_crossed_a_red_line():
    assert _brain(_text("BAD 阴阳")).review_sent("你们是把决定书背下来了") == "阴阳"


def test_review_sent_passes_ok_and_anything_unparsable():
    assert _brain(_text("OK")).review_sent("刚下班啊，吃饭没") == ""
    # generous on purpose: a false BAD recalls a fine line in front of the group
    assert _brain(_text("这条挺好的")).review_sent("挺好") == ""
    assert _brain(_text("bad 负面")).review_sent("唉，没意思") == "负面"


def test_no_hint_no_reminder():
    b = _brain(_say("好"))
    b.decide("阿明", "在吗", [])
    assert "【提醒】" not in b.calls[0][1][0]["content"]


# ---- the guards hold on the pick ----------------------------------------------

def test_a_say_that_puts_someone_down_is_chosen_again():
    from xiaozhi.brain import TONE_RETRY
    b = _brain(_say("让阿明看看群里几个活人"), _say("都几点啦，起来吃早饭咯"))
    assert b.decide("阿明", "赶紧叫大家起床了", []) == Decision("say", text="都几点啦，起来吃早饭咯")
    assert len(b.calls) == 2 and b.calls[1][0].endswith(TONE_RETRY)


def test_a_song_whose_title_names_a_platform_is_chosen_again():
    from xiaozhi.brain import PLATFORM_RETRY
    b = _brain(_sing("在QQ音乐上找稻香"), _say("这首还不会唱"))
    assert b.decide("阿明", "稻香在哪听", []) == Decision("say", text="这首还不会唱")
    assert b.calls[1][0].endswith(PLATFORM_RETRY)


def test_a_second_hit_blocks_the_reply():
    b = _brain(_say("你个笨蛋"), _say("懒得像条懒虫"))
    with pytest.raises(BrainError, match="tone guard"):
        b.decide("阿明", "hi", [])
    assert len(b.calls) == 2  # no third attempt


def test_a_song_title_is_not_judged_for_insults_it_could_not_avoid():
    """A title is looked up, never said by the model: only platforms in it matter."""
    assert _brain(_sing("笨蛋")).decide("阿明", "唱笨蛋", []) == Decision("sing", title="笨蛋")


# ---- a picture ----------------------------------------------------------------

def _picture_answer(text: str) -> list[dict]:
    return [{"type": "thinking", "thinking": "…"}, {"type": "text", "text": text}]


def test_a_picture_goes_to_the_strong_model_with_the_ask():
    b = _brain(_picture_answer("一张截图，写着小智今天休息"))
    out = b.describe("阿明", "看看图片上都是什么信息", [("小王", "［图片］")], b"\xff\xd8jpeg", "image/jpeg")
    assert out == "一张截图，写着小智今天休息"
    (system, messages, strong, tools), = b.calls
    assert strong is True and tools is None  # the default model cannot see
    image, block = messages[0]["content"]
    text = block["text"]
    import base64
    assert image == {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.b64encode(b"\xff\xd8jpeg").decode()}}
    assert "小智今天休息" not in text and "看看图片上都是什么信息" in text


def test_a_picture_reply_that_names_a_platform_is_written_again():
    b = _brain(_picture_answer("去QQ音乐找"), _picture_answer("这首歌没听过"))
    assert b.describe("阿明", "图里这歌叫啥", [], b"img") == "这首歌没听过"
    assert len(b.calls) == 2


def test_nothing_said_about_a_picture_is_an_error():
    with pytest.raises(BrainError, match="nothing was said"):
        _brain(_picture_answer("")).describe("阿明", "看图", [], b"img")


def test_a_voice_reply_keeps_its_style_and_returns_text_mode():
    b = _brain(_picture_answer("刚下班啊，吃饭没"))
    assert b.reply("阿明", "累死了", [], style="voice") == ("刚下班啊，吃饭没", "text")
    assert "念成语音" in b.calls[0][0]


# ---- melody aligner ---------------------------------------------------------
def test_align_same_count_is_zip():
    from xiaozhi.melody import Song, align
    from xiaozhi.sing import Note

    s = Song("t", 96, [Note("啦", 60, 1), Note("啦", 62, 1), Note("啦", 64, 2)])
    out = align(s, "你好呀")
    assert [(n.char, n.midi, n.beats) for n in out] == [("你", 60, 1), ("好", 62, 1), ("呀", 64, 2)]


def test_align_merges_equal_pitch_runs():
    from xiaozhi.melody import Song, align
    from xiaozhi.sing import Note

    s = Song("t", 96, [Note("啦", 60, 1), Note("啦", 60, 1),
                       Note("啦", 64, 1)])
    out = align(s, "两个")
    assert [n.char for n in out] == ["两", "个"]
    assert out[0].beats == 2  # the equal-pitch pair merged into one held note
    assert out[0].midi == 60 and out[1].midi == 64


def test_align_too_many_chars_declines():
    from xiaozhi.melody import Song, align
    from xiaozhi.sing import Note

    s = Song("t", 96, [Note("啦", 60, 1), Note("啦", 62, 1)])
    assert align(s, "三个字") is None


# ---- the word back to a pat (user call 2026-12-17: answered by talking only) ----

def _text(t: str) -> list[dict]:
    return [{"type": "text", "text": t}]


def test_a_pat_is_answered_with_one_plain_line_and_no_tools_on_offer():
    b = _brain(_text("在呢～"))
    assert b.pat_reply("阿明", [("icy", "今晚吃啥"), ("阿明", "拍了拍 小智姐姐")]) == "在呢"
    (system, messages, strong, tools), = b.calls
    assert tools is None  # nothing to pick from: no patting back, no call
    user = messages[0]["content"]
    assert "阿明" in user and "拍了拍你" in user and "icy: 今晚吃啥" in user
    assert "请直接回复他" not in user  # nothing was said: the prompt says so


def test_a_pat_answer_that_puts_someone_down_is_written_again():
    b = _brain(_text("有啥事，笨蛋"), _text("在呢"))
    assert b.pat_reply("阿明", []) == "在呢"
    assert len(b.calls) == 2
