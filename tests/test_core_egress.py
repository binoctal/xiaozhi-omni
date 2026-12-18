"""ADR 0002 Q14: the egress onion is the one way out.

What must hold here:
- scrub runs at the door — even a text that never passed generation's
  redaction (a cover's line) meets the leak firewall
- pace owns denials: a denied send never reaches the actuator, and says why
- assert: a revoked mention is not answered; the write-ahead mark lands
  before the transport, so a crash between the two loses one answer,
  never doubles one
- every outcome leaves an event on the bus (sent / send_failed / denied)
"""
from __future__ import annotations

import types

import pytest

from xiaozhi.bot import Job
from xiaozhi.core.egress import Egress
from xiaozhi.guard import Guard


def _ctx(**over):
    events = []
    bus = types.SimpleNamespace(publish=lambda kind, **f: events.append((kind, f)))
    marked = []
    state = types.SimpleNamespace(mark_answered=marked.append)
    c = types.SimpleNamespace(
        live=True, groups=["测试"], active_group="测试",
        guard=types.SimpleNamespace(
            allow=lambda *a: over.get("allow", (True, "")),
            reply_delay=lambda t, with_delay=True: 0.0,
            record=lambda *a: None, trip=lambda r: pytest.fail(r)),
        act=types.SimpleNamespace(
            open_chat=lambda g: over.get("open_chat", lambda g: None)(g),
            send_text=over.get("send_text", lambda t, mention=None: None)),
        voice=types.SimpleNamespace(deliver=over.get("deliver", lambda p: None)),
        bus=bus, state=state,
        _src_still_valid=lambda src, at=0: over.get("src_valid", True),
        _denied_forever=lambda why: over.get("forever", False),
        _note_sent=lambda g, t, **k: None,
        _note_thread=over.get("_note_thread", lambda g, a, t, hops=0: None),
        _dismiss_or_trip=lambda: None,
        _alert=lambda t, b: None,
        _send_cool_until=0.0,
    )
    c.events, c.marked = events, marked
    return c


def _job(src=("g@chatroom", "wxid_u", 7)):
    return Job("阿明", "text", "在吗", group="测试", src=src)


def test_the_door_scrubs_even_a_cover_line():
    # a leak-looking text that never passed generation's redaction: the door
    # meets it with the same leak firewall (SECRET_TERMS: "wxid_" etc.)
    leaked = "那个人的号是 wxid_synthetic12345 哦"
    sent = []
    c = _ctx(send_text=lambda t, mention=None: sent.append(t))
    out = Egress(c).commit(_job(src=None), text=leaked, audio=None, to=None,
                           user="阿明", kind="text")
    assert out is True and len(sent) == 1
    assert "wxid_" not in sent[0]  # redacted at the door


def test_a_denied_send_never_reaches_the_actuator_and_says_why():
    sent = []
    c = _ctx(allow=(False, "min gap"), send_text=lambda t, mention=None: sent.append(t))
    out = Egress(c).commit(_job(), text="hi", audio=None, to=None, user="阿明", kind="text")
    assert out is False and not sent  # deferred, nothing attempted
    assert c.events[0][0] == "denied" and c.events[0][1]["why"] == "min gap"


def test_a_revoked_mention_is_not_answered():
    sent = []
    c = _ctx(src_valid=False, send_text=lambda t, mention=None: sent.append(t))
    out = Egress(c).commit(_job(), text="hi", audio=None, to=None, user="阿明", kind="text")
    assert out is True and not sent and not c.marked


def test_a_sent_reply_opens_the_thread_for_a_bare_continuation():
    # what was said TO the asker is remembered at the door: their next bare
    # message (no @) is caught and judged as a possible continuation
    threads = []

    def note(g, a, t, hops=0):
        threads.append((g, a, t, hops))

    c = _ctx(send_text=lambda t, mention=None: None, _note_thread=note)
    job = _job()
    job.followup, job.followup_hops = "上一句问的", 0  # this send answers a caught continuation
    Egress(c).commit(job, text="那清唱", audio=None, to=None, user="阿明", kind="text")
    assert threads == [("测试", "阿明", "那清唱", 1)]  # answering it deepens the thread by one hop


def test_a_real_mention_answer_ats_the_asker_back():
    # user 2026-12-16: a reply to a real @ carries a real @-back — politeness,
    # and a '该你了' must actually reach the other side. A continuation or a
    # by-name answer stays plain; a call's target wins over the asker.
    sent = []
    c = _ctx(send_text=lambda t, mention=None: sent.append((t, mention)))
    Egress(c).commit(_job(), text="在", audio=None, to=None, user="阿明", kind="text")
    assert sent == [("在", "阿明")]

    sent.clear()
    job = _job()
    job.followup = "上一句问的"
    Egress(c).commit(job, text="那清唱", audio=None, to=None, user="阿明", kind="text")
    assert sent == [("那清唱", None)]

    sent.clear()
    job = _job()
    job.by_name = True
    Egress(c).commit(job, text="在", audio=None, to=None, user="阿明", kind="text")
    assert sent == [("在", None)]

    sent.clear()
    Egress(c).commit(_job(), text="喊他", audio=None, to="小蓝", user="阿明", kind="text")
    assert sent == [("喊他", "小蓝")]


def test_write_ahead_lands_before_the_transport():
    order = []
    c = _ctx(send_text=lambda t, mention=None: order.append("send"))
    c.state = types.SimpleNamespace(
        mark_answered=lambda src: order.append("mark"))
    Egress(c).commit(_job(), text="hi", audio=None, to=None, user="阿明", kind="text")
    assert order == ["mark", "send"]  # crash between the two: lost, never doubled


def test_a_sent_answer_leaves_its_event_and_a_failure_its_own():
    # clean send: one sent event, nothing on the failure channel
    c = _ctx()
    Egress(c).commit(_job(), text="hi", audio=None, to=None, user="阿明", kind="text")
    assert [k for k, _ in c.events] == ["sent"]
    assert c.events[0][1]["src"] == ["g@chatroom", "wxid_u", 7]

    from xiaozhi.actuator import ActuatorError

    def _boom(t, mention=None):
        raise ActuatorError("paste failed")

    c2 = _ctx(send_text=_boom)
    out = Egress(c2).commit(_job(), text="hi", audio=None, to=None, user="阿明", kind="text")
    assert out is False  # back to pending
    assert [k for k, _ in c2.events] == ["send_failed"]
    assert c2.marked  # write-ahead held: this @ will never be answered twice


def test_dry_run_never_touches_the_actuator():
    sent = []
    c = _ctx(send_text=lambda t, mention=None: sent.append(t))
    c.live = False
    Egress(c).commit(_job(), text="hi", audio=None, to=None, user="阿明", kind="text")
    assert not sent and not c.marked


def test_a_picture_rides_right_after_the_words():
    # one of the bot's own stills (user call 2026-12-17): the words leave as
    # any reply does, then the picture goes out and the bus hears it
    sent, pics, events = [], [], []
    c = _ctx(send_text=lambda t, mention=None: sent.append(t))
    c.act.send_picture = pics.append
    c.bus.publish = lambda kind, **f: events.append((kind, f))
    job = _job()
    ok = Egress(c).commit(job, text="第二张图最说明问题", audio=None, to=None,
                         user="阿明", kind="watch",
                         image="/home/user/xiaozhi-home/tmp/covers/w/frame-001.jpg")
    assert ok and sent == ["第二张图最说明问题"]
    assert pics == ["/home/user/xiaozhi-home/tmp/covers/w/frame-001.jpg"]
    assert ("sent_picture", {"group": "测试", "asker": "阿明",
                             "path": "/home/user/xiaozhi-home/tmp/covers/w/frame-001.jpg"}) in events


def test_a_denied_reply_never_reaches_the_picture():
    c = _ctx(allow=(False, "too many replies"))
    c.act.send_picture = lambda p: pytest.fail("picture sent on a denied reply")
    job = _job()
    # not forever-denied: the job goes back on pending — but nothing left
    Egress(c).commit(job, text="x", audio=None, to=None, user="阿明",
                     kind="watch", image="/home/user/xiaozhi-home/tmp/f.jpg")


def test_a_pats_word_back_is_plain_no_at_back():
    # a pat on the bot is answered with a word (user call 2026-12-17); they
    # are right there — no ping, and the thread opens as after any line
    sent, note = [], []
    c = _ctx(send_text=lambda t, mention=None: sent.append((t, mention)),
             _note_thread=lambda g, a, t, hops=0: note.append((a, t)))
    job = Job("阿明", "pat", "阿明拍了拍你", group="测试", src=("g@chatroom", "wxid_u", 7))
    Egress(c).commit(job, text="在呢", audio=None, to=None, user="阿明", kind="text")
    assert sent == [("在呢", None)]  # no @-back
    assert note == [("阿明", "在呢")]
    assert [k for k, _f in c.events] == ["sent"]
