"""The pat plugin: a landed pat is quiet (the pat itself is the answer, it
notifies), a miss says so plainly instead of pretending (live ask
2026-12-16 17:49: "拍一下小海" once got narrated at by call instead)."""
from __future__ import annotations

from types import SimpleNamespace

from xiaozhi.plugins import pat as pat_plugin


class FakeAct:
    def __init__(self, ok):
        self.ok = ok
        self.opened = []
        self.patted = []

    def open_chat(self, group):
        self.opened.append(group)

    def pat_member(self, who):
        self.patted.append(who)
        return self.ok


def _bot(act, resolved):
    b = SimpleNamespace()
    b.act = act
    b.active_group = ""
    b._resolve_target = lambda group, who: resolved
    return b


def _job():
    return SimpleNamespace(group="测试", asker="阿明")


def test_a_landed_pat_is_quiet_the_pat_itself_answers():
    act = FakeAct(True)
    out = pat_plugin._run(_bot(act, "小海🌊"), SimpleNamespace(who="小海", text=""), _job())
    assert act.opened == ["测试"] and act.patted == ["小海🌊"]
    assert out.quiet is True and out.raw is None and out.label == "pat"
    # the pat settles the @: without this the audit net re-ran it and the
    # bot patted the same person twice (live 2026-12-16 20:53 '拍我')
    assert out.settled is True


def test_a_missed_pat_says_so_plainly_and_never_fakes_one():
    act = FakeAct(False)
    out = pat_plugin._run(_bot(act, None), SimpleNamespace(who="小海", text=""), _job())
    assert act.patted == ["小海"]
    assert out.quiet is False and "没拍成" in out.raw and "小海" in out.raw
    assert out.settled is False  # nothing happened: the @ stays answerable


def test_a_pat_with_words_sends_them_after_it_lands():
    # user idea 2026-12-17: a pat carries no words of its own, so `say` rides
    # on the landed pat — same settlement, one send, still Guard-cleaned
    act = FakeAct(True)
    out = pat_plugin._run(_bot(act, "小海🌊"),
                          SimpleNamespace(who="小海", text="", say="来开会啦"), _job())
    assert act.patted == ["小海🌊"]
    assert out.quiet is False and out.raw == "来开会啦"
    assert out.settled is True and out.label == "pat"


def test_words_never_speak_for_a_pat_that_did_not_happen():
    act = FakeAct(False)
    out = pat_plugin._run(_bot(act, None),
                          SimpleNamespace(who="小海", text="", say="来开会啦"), _job())
    assert out.raw is not None and "没拍成" in out.raw and "来开会啦" not in out.raw
