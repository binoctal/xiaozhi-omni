"""The post-send self-review (user directive 2026-12-14 evening: reflect on
what we say; a line that should not have gone out is recalled within a
minute). A fine line stands, a judged-unfit one is recalled through the
bubble it was matched to, and a judge that cannot run never recalls blind."""
from __future__ import annotations

import time
from collections import deque
from types import SimpleNamespace

from xiaozhi import bot as bot_mod
from xiaozhi.bot import Bot
from xiaozhi.brain import BrainError
from xiaozhi.chatparse import Message


class ReviewBrain:
    def __init__(self, verdict=""):
        self.verdict, self.saw = verdict, []

    def review_sent(self, text):
        self.saw.append(text)
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


class FakeAct:
    """open_chat / layout / snap / revoke_bubble over a faked chat screen."""

    def __init__(self, on_screen):
        self.opened, self.revoked = [], []
        self.on_screen = on_screen  # list[Message] the (faked) parse returns

    def open_chat(self, group):
        self.opened.append(group)

    def layout(self):
        return SimpleNamespace(messages=(0, 0, 400, 600))

    def snap(self):
        return SimpleNamespace(crop=lambda box: None)

    def revoke_bubble(self, box):
        self.revoked.append(box)
        return True


def review_bot(on_screen=(), verdict=""):
    b = Bot.__new__(Bot)
    b.brain = ReviewBrain(verdict)
    b.act = FakeAct(on_screen)
    b._sent = deque(maxlen=50)
    return b


def _aged(b, text="你们是把决定书背下来了", age=40.0, group="测试"):
    b._note_sent(group, text)
    e = b._sent[-1]
    e["at"] = time.time() - age
    return e


def test_an_unfit_line_is_recalled_through_its_bubble(monkeypatch):
    mine = Message("self", "我", "你们是把决定书背下来了", 10, 100, 200, 140, False)
    theirs = Message("recv", "阿明", "看这个", 10, 20, 200, 40, False)
    b = review_bot([theirs, mine], verdict="阴阳")
    monkeypatch.setattr(bot_mod.chatparse, "parse", lambda frame: b.act.on_screen)
    _aged(b)
    b._review_sent()
    assert b.brain.saw == ["你们是把决定书背下来了"]
    assert b.act.opened == ["测试"]
    assert b.act.revoked == [(10, 100, 200, 140)]  # the matching self bubble
    assert not b._sent  # reviewed once, then gone


def test_a_fine_line_stands():
    b = review_bot(verdict="")
    _aged(b, "刚下班啊，吃饭没")
    b._review_sent()
    assert b.brain.saw and not b.act.revoked and not b.act.opened


def test_a_judge_that_cannot_run_never_recalls_blind():
    b = review_bot(verdict=BrainError("model down"))
    _aged(b)
    b._review_sent()
    assert b.brain.saw and not b.act.revoked and not b._sent


def test_a_young_line_is_not_reviewed_yet():
    b = review_bot(verdict="阴阳")
    b._note_sent("测试", "刚发出去")
    b._review_sent()
    assert not b.brain.saw and len(b._sent) == 1


def test_a_line_past_the_recall_window_is_forgotten():
    b = review_bot(verdict="阴阳")
    _aged(b, age=400.0)
    b._review_sent()
    assert not b.brain.saw and not b.act.revoked


def test_recall_leaves_a_bubble_it_cannot_attribute_alone(monkeypatch):
    # Only other people's bubbles on screen, nothing matching what we sent:
    # the click is never guessed at.
    b = review_bot([Message("recv", "阿明", "聊点别的", 10, 20, 200, 40, False)])
    monkeypatch.setattr(bot_mod.chatparse, "parse", lambda frame: b.act.on_screen)
    b._recall_message("测试", "你们是把决定书背下来了")
    assert b.act.opened == ["测试"] and not b.act.revoked


def test_recall_takes_the_newest_matching_self_bubble(monkeypatch):
    older = Message("self", "我", "你们是把决定书背下来了", 10, 60, 200, 90, False)
    newest = Message("self", "我", "你们是把决定书背下来了", 10, 400, 200, 440, False)
    b = review_bot([older, newest])
    monkeypatch.setattr(bot_mod.chatparse, "parse", lambda frame: b.act.on_screen)
    b._recall_message("测试", "你们是把决定书背下来了")
    assert b.act.revoked == [(10, 400, 200, 440)]


def test_a_successful_recall_reanswers_the_ask(monkeypatch):
    """Live 2026-12-15 18:39: a promo-image description was judged 推销,
    recalled — and the @ was never answered. The recall now queues one
    re-answer that knows what was withdrawn and why."""
    mine = Message("self", "我", "是WorkBuddy AI的推广，写着限时免费", 10, 100, 200, 140, False)
    b = review_bot([mine], verdict="推销")
    monkeypatch.setattr(bot_mod.chatparse, "parse", lambda frame: b.act.on_screen)
    b.pending = deque()
    b._note_sent("AI茶话会", "是WorkBuddy AI的推广，写着限时免费",
                 asker="阿明", ask="这个里面讲的什么")
    e = b._sent[-1]
    e["at"] = time.time() - 40.0
    b._review_sent()
    assert b.act.revoked
    assert len(b.pending) == 1
    j = b.pending[0]
    assert (j.asker, j.question, j.group) == ("阿明", "这个里面讲的什么", "AI茶话会")
    assert j.recalled.startswith("是WorkBuddy") and j.recall_why == "推销"
    hint = b._recall_hint(j)
    assert "重答" in hint and "撤回" in hint and "别踩同一条线" in hint


def test_a_fix_line_that_is_recalled_again_does_not_loop(monkeypatch):
    mine = Message("self", "我", "重说一遍：是推广图", 10, 100, 200, 140, False)
    b = review_bot([mine], verdict="推销")
    monkeypatch.setattr(bot_mod.chatparse, "parse", lambda frame: b.act.on_screen)
    b.pending = deque()
    b._note_sent("测试", "重说一遍：是推广图", asker="阿明", ask="这是啥", no_fix=True)
    e = b._sent[-1]
    e["at"] = time.time() - 40.0
    b._review_sent()
    assert b.act.revoked and not b.pending  # taken back, but no second fix


def test_a_recall_that_cannot_find_the_bubble_does_not_reanswer(monkeypatch):
    # the line still stands on screen; a second answer on top of it would
    # say the same thing twice
    b = review_bot([Message("recv", "阿明", "聊点别的", 10, 20, 200, 40, False)], verdict="阴阳")
    monkeypatch.setattr(bot_mod.chatparse, "parse", lambda frame: b.act.on_screen)
    b.pending = deque()
    b._note_sent("测试", "气话", asker="阿明", ask="在吗")
    e = b._sent[-1]
    e["at"] = time.time() - 40.0
    b._review_sent()
    assert not b.act.revoked and not b.pending
