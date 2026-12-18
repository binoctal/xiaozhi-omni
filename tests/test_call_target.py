"""The call plugin's target resolution: '群主' is key information, not a
person (user 2026-12-15, after '@群主' went out as a fake ping to nobody)."""
from __future__ import annotations

from types import SimpleNamespace

from xiaozhi.bot import Bot


class OwnerReader:
    def __init__(self, owner):
        self.owner = owner

    def chatroom_owner(self, talker):
        return self.owner

    def display_name(self, username):
        return {"wxid_owner": "阿华"}.get(username, username)

    def tail(self, talker, limit=20):
        return []


class TailReader(OwnerReader):
    """A reader whose db still remembers speakers the live window lost."""

    def __init__(self, owner, contents):
        super().__init__(owner)
        self.contents = list(contents)
        self.tail_calls = 0

    def tail(self, talker, limit=20):
        self.tail_calls += 1
        return [SimpleNamespace(content=c) for c in self.contents]


def _bot(reader, histories, names=None):
    b = Bot.__new__(Bot)
    b.groups = ["测试"]
    b.talkers = {"测试": "room0@chatroom"}
    b.reader = reader
    b.histories = {"测试": list(histories)}
    b.names = list(names) if names else []
    b._name_cache = {}
    b._owner_cache = {}
    b._deep_speakers_cache = {}
    return b


def test_the_people_hint_names_the_owner_for_the_model_to_think_with():
    b = _bot(OwnerReader("wxid_owner"), [("阿明", "hi")])
    hint = b._people_hint(SimpleNamespace(group="测试"))
    assert "群主是阿华" in hint and "阿明" in hint


def test_a_recent_speaker_is_ated_as_is():
    b = _bot(OwnerReader("wxid_owner"), [("阿明", "hi"), ("小蓝", "yo")])
    assert b._resolve_target("测试", "阿明") == "阿明"


def test_the_owner_role_resolves_to_the_real_person():
    b = _bot(OwnerReader("wxid_owner"), [("阿明", "hi")])
    assert b._resolve_target("测试", "群主") == "阿华"


def test_a_name_nobody_used_is_not_ated():
    b = _bot(OwnerReader("wxid_owner"), [("阿明", "hi")])
    assert b._resolve_target("测试", "不存在的人") is None


def test_a_stranger_to_the_thread_is_not_ated():
    b = _bot(OwnerReader("wxid_owner"), [])
    assert b._resolve_target("测试", "小蓝") is None


def test_our_own_room_nick_is_never_ated_even_if_it_spoke():
    # live 2026-12-16 18:30: the model read 小智姐姐 as another member and
    # called it — that is the bot's own room nick, so the @ pinged itself and
    # the reply echoed back as a fresh mention. Our name is never a target.
    b = _bot(OwnerReader("wxid_owner"),
             [("小智姐姐", "有人给你介绍新朋友，叫小美，来打个招呼吧")],
             names=["xiaozhi", "小智", "小智姐姐"])
    assert b._resolve_target("测试", "小智姐姐") is None
    assert b._resolve_target("测试", "小 智 姐 姐") is None


def test_a_replayed_target_older_than_the_window_is_found_in_the_db():
    # live 2026-12-16: 小美 spoke at 18:36; a replayed '拍一拍小美' landed at
    # 20:30 and matched nobody, because resolve only saw the 2h backlog
    # window. The db still holds her shown-name prefix on old rows.
    b = _bot(TailReader("wxid_owner", ["阿明:\n早", "小美:\n在忙吗"]),
             [("阿明", "hi")])
    assert b._resolve_target("测试", "小美") == "小美"


def test_the_deeper_look_costs_one_read_per_ten_minutes_not_per_miss():
    r = TailReader("wxid_owner", ["小美:\n在忙吗"])
    b = _bot(r, [("阿明", "hi")])
    assert b._resolve_target("测试", "阿明") == "阿明"  # window hit: no read
    assert r.tail_calls == 0
    assert b._resolve_target("测试", "小美") == "小美"
    assert b._resolve_target("测试", "不存在的人") is None
    assert r.tail_calls == 1  # both misses shared the cached set


def test_a_name_only_in_someone_elses_sentence_still_matches_nobody():
    # the shown-name prefix is a *speaker* record, not a mention: but a row
    # that merely talks about 小美 carries no prefix, so the miss stays honest
    b = _bot(TailReader("wxid_owner", ["阿明:\n有人给你介绍新朋友，叫小美"]),
             [("阿明", "hi")])
    assert b._resolve_target("测试", "小美") is None
