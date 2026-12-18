"""send_text mention handling: the LLM sometimes opens its reply with its own
'@name ' (imitating chat history); pasting that plus our prefix rendered a
double mention live 2026-12-12. Only tests the string shaping with the UI
fully stubbed."""
from __future__ import annotations

import random
from unittest.mock import MagicMock

from xiaozhi.actuator import Actuator, record_quote_point, record_row_point
from xiaozhi import ocr


def _actuator(real_mention: bool = True) -> tuple[Actuator, list[str]]:
    act = Actuator.__new__(Actuator)  # skip __init__ (settings/rng wiring)
    act.rng = random.Random(0)
    act._layout = None
    act._cancel_logout_dialog = lambda: False  # type: ignore[method-assign]
    act._input_changed = lambda before: True  # type: ignore[method-assign]
    act._insert_real_mention = lambda name: real_mention  # type: ignore[method-assign]
    pasted: list[str] = []
    act.paste = lambda text: pasted.append(text)  # type: ignore[method-assign]
    act.click = MagicMock()
    act.key = MagicMock()
    act.snap = MagicMock()
    lay = MagicMock()
    lay.input_box = (560, 550)
    act.layout = MagicMock(return_value=lay)
    return act, pasted


def test_self_mention_prefix_is_deduplicated():
    # real-mention path: WeChat already inserted the highlighted '@阿明 ', so
    # only the body (own prefix stripped) is pasted — never '@阿明 @阿明 ...'
    act, pasted = _actuator()
    act.send_text("@阿明 这个我还真不知道", mention="阿明")
    assert pasted == ["这个我还真不知道"]


def test_plain_reply_gets_the_mention_once():
    act, pasted = _actuator()
    act.send_text("我叫xiaozhi呀", mention="阿明")
    assert pasted == ["我叫xiaozhi呀"]


def test_other_mention_in_reply_is_left_alone():
    act, pasted = _actuator()
    act.send_text("@班长 今天聚餐吗", mention="阿明")
    assert pasted == ["@班长 今天聚餐吗"]


def test_mention_popup_failure_falls_back_to_plain_prefix():
    # popup hiccup: paste the plain '@name body' text instead (no notification)
    act, pasted = _actuator(real_mention=False)
    act.send_text("我叫xiaozhi呀", mention="阿明")
    assert pasted == ["@阿明 我叫xiaozhi呀"]


def test_no_mention_keeps_text_verbatim():
    act, pasted = _actuator()
    act.send_text("随便说句话", mention=None)
    assert pasted == ["随便说句话"]


def _line(y: int, text: str, x1: int = 300) -> ocr.Line:
    return ocr.Line(0, y, x1, y + 10, text, 0.9)


def test_the_quote_line_is_the_newest_chatrecord_line():
    lines = [_line(10, "小海：[Chat History]群聊的聊天记录"),
             _line(110, "把聊天记录发我一下"),
             _line(210, "[Chat History]群聊的聊天记录")]
    x, y = record_quote_point(lines)
    assert (x, y) == (150, 215)  # the bottom-most hit: the freshest ask's quote


def test_plain_lines_alone_open_nothing():
    assert record_quote_point([_line(10, "今天天气不错")]) is None


def test_a_record_row_needs_a_strong_match():
    lines = [_line(10, "AI视频提示词助手V2.md 82.8K"),
             _line(110, "无关的一行字")]
    assert record_row_point("AI视频提示词助手V2.md", lines) == (150, 15)
    assert record_row_point("爆款视频拆解Skill_V2.4.md", lines) is None


def test_a_row_that_contains_the_name_counts_even_with_icon_noise():
    lines = [_line(10, "已下载 爆款视频拆解Skill_V2.4.md")]
    assert record_row_point("爆款视频拆解Skill_V2.4.md", lines) is not None


def test_send_picture_only_sends_from_the_bots_own_work_area(tmp_path, monkeypatch):
    # the send limb must never push an arbitrary disk file into a group
    # (user call 2026-12-17): outside the gate, or missing, is refused
    # before anything is clicked
    act, _ = _actuator()
    sent = []
    monkeypatch.setattr(act, "send_file", lambda p, confirm_enter=True: sent.append(p))
    import pytest
    from xiaozhi.actuator import ActuatorError
    with pytest.raises(ActuatorError, match="outside the bot's own work area"):
        act.send_picture("/home/user/.ssh/id_rsa")
    with pytest.raises(ActuatorError, match="outside"):
        act.send_picture("../../etc/passwd")
    with pytest.raises(ActuatorError, match="does not exist"):
        from xiaozhi.config import BOT_HOME
        act.send_picture(str(BOT_HOME / "tmp" / "covers" / "w" / "frame-999.jpg"))
    assert sent == []
