import pytest

from xiaozhi import chatparse
from xiaozhi.actuator import Actuator
from xiaozhi.bot import SeenSet, parse_command
from xiaozhi.chatparse import Message
from xiaozhi.ocr import Line

NAMES = ["xiaozhi"]


def test_find_mention_exact_and_fuzzy():
    assert chatparse.find_mention("@xiaozhi 你好", NAMES)
    # OCR drops a character / confuses one
    assert chatparse.find_mention("@xiaozh 你好", NAMES)
    assert chatparse.find_mention("@xioozhi 你好", NAMES)
    assert chatparse.find_mention("@别人 你好", NAMES) is None
    assert chatparse.find_mention("xiaozhi没有at符号", NAMES) is None


def test_strip_mention():
    assert chatparse.strip_mention("@xiaozhi 今天天气", NAMES) == "今天天气"
    assert chatparse.strip_mention("你好 @xiaozhi", NAMES) == "你好"
    assert chatparse.strip_mention("没有提及", NAMES) == "没有提及"
    # punctuation right after the name must NOT be swallowed into the mention:
    # '/voice' lost its slash this way and was parsed as plain text (live incident)
    assert chatparse.strip_mention("@xiaozhi/语音 今天天气", NAMES) == "/语音 今天天气"
    assert chatparse.strip_mention("@xiaozhi，/唱 周五下班", NAMES) == "，/唱 周五下班"
    # whitespace after the name (real-mention separator) still gets consumed
    assert chatparse.strip_mention("@xiaozhi 你好", NAMES) == "你好"


def test_other_mention():
    assert chatparse.other_mention("@小蓝\u2005你们俩的比赛结束了吗")
    assert chatparse.other_mention("@小蓝 比赛结束了吗")
    assert not chatparse.other_mention("比赛结束了吗")
    assert not chatparse.other_mention("邮箱是foo@bar.com，收到吗")  # no space after


def test_ask_text_keeps_raw_when_others_are_mentioned_too():
    # live 2026-12-16 10:08: '@xiaozhi @小蓝 …' was stripped to '@小蓝 …' and
    # the model answered 你@的好像不是我 — the question must stay whole instead
    raw = "@xiaozhi\u2005@小蓝\u2005你们俩的比赛结束了吗"
    assert chatparse.ask_text(raw, NAMES) == ("text", raw)
    # single mention strips as ever
    assert chatparse.ask_text("@xiaozhi 今天天气", NAMES) == ("text", "今天天气")
    # slash commands still pick the kind and lose the prefix
    assert chatparse.ask_text("@xiaozhi /语音 讲个笑话", NAMES) == ("voice", "讲个笑话")
    # other @ present: the kind still comes from the stripped text, the
    # question is the whole raw message
    raw2 = "@xiaozhi\u2005@小蓝\u2005/语音 讲个笑话"
    assert chatparse.ask_text(raw2, NAMES) == ("voice", raw2)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("你好", ("text", "你好")),
        ("/语音 讲个笑话", ("voice", "讲个笑话")),
        ("/唱 周五下班", ("song", "周五下班")),
        ("/唱", ("song", "")),
        ("/help", ("help", "")),
    ],
)
def test_parse_command(text, expected):
    assert parse_command(text) == expected


def test_record_text_renders_every_message_and_truncates():
    # a record's own row keeps its texts in full, file and link names, and
    # bare markers for CDN media — nested records flatten after their forwarder
    inner = ("<recordinfo><datalist>"
             "<dataitem datatype='1'><datadesc>第一句&#10;第二行</datadesc>"
             "<sourcename>阿明</sourcename><sourcetime>2026-12-15 19:46:35</sourcetime></dataitem>"
             "<dataitem datatype='8'><datatitle>quote.py</datatitle>"
             "<sourcename>阿明</sourcename><sourcetime>2026-12-15 19:46:36</sourcetime></dataitem>"
             "<dataitem datatype='99'><sourcename>阿明</sourcename>"
             "<sourcetime>2026-12-15 19:46:37</sourcetime></dataitem>"
             "</datalist></recordinfo>")
    body = "<msg><recorditem><![CDATA[" + inner + "]]></recorditem></msg>"
    text = chatparse.record_text(body)
    assert "阿明（2026-12-15 19:46:35）：第一句\n第二行" in text
    assert "[文件] quote.py" in text and "[类型99]" in text
    assert chatparse.record_text(body, cap=20).endswith("（太长，后面截断了）")
    assert chatparse.record_text("plain") == "" and chatparse.record_items("") == []


def _msg(sender, text):
    return Message("recv", sender, text, 0, 0, 10, 10, False)


def test_seen_set_is_fuzzy_against_ocr_noise():
    s = SeenSet()
    s.add(_msg("小海潮兴", "@xiaozhi 今天天气怎么样呀"))
    assert s.has(_msg("小海", "@xiaozhi 今天天气怎么样呀"))
    assert s.has(_msg("小海", "@xiaozhi 今天天汽怎么样呀"))
    assert not s.has(_msg("小海", "@xiaozhi 明天去哪玩"))


def test_seen_set_expires_so_identical_text_is_new_again():
    s = SeenSet(ttl=900)
    s.add(_msg("阿明", "@xiaozhi 还加班？"), now=1000.0)
    assert s.has(_msg("阿明", "@xiaozhi 还加班？"), now=1000.5)  # scroll re-read
    assert not s.has(_msg("阿明", "@xiaozhi 还加班？"), now=3000.0)  # sent again later


def L(y, text):
    return Line(10, y, 100, y + 16, text, 0.9)


def test_search_hits_ignore_internet_section():
    # layout 1: web suggestions first, real group after
    lines = [L(18, "Internet searchresults"), L(51, "AI茶话会"), L(87, "Group Chats"), L(134, "AI茶话会")]
    assert [l.cy for l in Actuator._real_hits(lines)] == [142.0]
    # layout 2: real group first, web section and ID search after
    lines = [L(10, "Group Chats"), L(50, "AI茶话会"), L(100, "More"), L(140, "Search Weixin ID:abc"), L(180, "Internet search results"), L(220, "AI茶话会")]
    assert [l.cy for l in Actuator._real_hits(lines)] == [58.0]


def test_search_hits_keep_names_containing_keywords():
    lines = [L(10, "Group Chats"), L(50, "more internet club")]
    assert len(Actuator._real_hits(lines)) == 1


def test_search_hits_drop_chat_history_rows():
    # Chat-history rows are link-share messages whose titles contain the query;
    # clicking them opens articles outside the chat (live 2026-12-13 11:38).
    lines = [L(10, "Group Chats"), L(50, "测试"), L(100, "Chat History"),
             L(140, "测试：一篇文章标题"), L(180, "Functions"), L(220, "测试相关功能")]
    assert [l.cy for l in Actuator._real_hits(lines)] == [58.0]


def test_search_hits_take_one_card_and_only_above_every_header():
    # The panel as OCR read it live 2026-12-13 18:45 for '测试': web
    # suggestions above 'Group Chats', chat-history rows below it. Every one
    # of them contains the name; the suggestion 'Q测试' was clicked and
    # opened the web search in the in-app browser (18:22).
    lines = [L(10, "Internet search results"), L(43, "Q测试"), L(78, "测试小程序"),
             L(114, "测试人格mbti"), L(220, "Group Chats"), L(268, "测试"),
             L(320, "Chat History"), L(360, "测试"), L(380, "测试真@提醒，收到请忽略这条")]
    assert [l.cy for l in Actuator._real_hits(lines, "测试")] == [276.0]


def test_search_hits_card_above_every_header_is_the_topmost_match():
    lines = [L(12, "测试"), L(52, "测试小程序"), L(100, "Group Chats"), L(140, "测试")]
    assert [l.cy for l in Actuator._real_hits(lines, "测试")] == [20.0, 148.0]  # the card, then the section rows
    # the name merged with avatar text still counts as the card
    assert [l.cy for l in Actuator._real_hits([L(12, "原创Ai树屋考拉的Ai树屋2025年1月22")], "考拉的Ai树屋")] == [20.0]
