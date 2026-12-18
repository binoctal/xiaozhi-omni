"""read_quoted_files: reading what a quoted record's files actually say —
and saying plainly when a file nobody opened cannot be read (a summary on
file names alone is guesswork, live 2026-12-16)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from xiaozhi.bot import Job
from xiaozhi.brain import Decision, _decision
from xiaozhi.plugins import record as record_plugin


def fake_bot(tmp_path: Path):
    files = tmp_path / "msg" / "file"
    (files / "2026-12").mkdir(parents=True)
    (files / "2026-11").mkdir()
    return SimpleNamespace(file_root=files)


def test_a_landed_file_is_read_in_full_and_a_miss_is_said_plainly(tmp_path):
    b = fake_bot(tmp_path)
    (b.file_root / "2026-12" / "skill.md").write_text("# 步骤\n第一步 这样做", encoding="utf-8")
    out = record_plugin.read(b, ["skill.md", "没打开过.md"])
    assert "「skill.md」的正文：\n# 步骤" in out
    assert "「没打开过.md」：群里没人打开过，这边没有正文。" in out


def test_the_newest_copy_wins_and_travel_and_binaries_are_handled(tmp_path):
    b = fake_bot(tmp_path)
    old, new = b.file_root / "2026-11", b.file_root / "2026-12"
    (old / "a.md").write_text("旧版", encoding="utf-8")
    (new / "a.md").write_text("新版正文", encoding="utf-8")
    (new / "书.pdf").write_bytes(b"%PDF-1.4" * 100)
    out = record_plugin.read(b, ["../../../etc/passwd", "a.md", "书.pdf"])
    assert "新版正文" in out and "旧版" not in out
    assert "「passwd」：群里没人打开过" in out  # the name is bare, no travel
    assert "「书.pdf」：不是文本文件" in out


def test_the_read_is_capped(tmp_path):
    b = fake_bot(tmp_path)
    (b.file_root / "2026-12" / "big.md").write_text("字" * 9000, encoding="utf-8")
    out = record_plugin.read(b, ["big.md"])
    assert "太长截断" in out and len(out) < 4000


def test_the_tool_hands_the_read_back_and_returns_for_a_second_round(tmp_path):
    b = fake_bot(tmp_path)
    (b.file_root / "2026-12" / "skill.md").write_text("真正的步骤", encoding="utf-8")
    job = Job("阿明", "record", "评一下有什么价值")
    out = record_plugin._run(b, Decision("record", files="skill.md"), job)
    assert out.retry and out.raw is None
    assert job.kind == "record" and "真正的步骤" in job.record_read
    # no names given: a plain ask-back, no second round
    bare = Job("阿明", "text", "评一下有什么价值")
    out = record_plugin._run(b, Decision("record", files=""), bare)
    assert not out.retry and out.raw == "想读哪几个文件，说一下文件名。"


def test_the_model_names_the_files_it_wants_read():
    d = _decision([{"type": "tool_use", "name": "read_quoted_files",
                    "input": {"files": ["a.md", "b.md"]}}])
    assert d.tool == "record" and d.files == "a.md\nb.md"
    d = _decision([{"type": "tool_use", "name": "read_quoted_files", "input": {"files": []}}])
    assert d.tool == "say"  # nothing named: not an answer to build on


def test_the_hint_carries_what_was_read_and_teaches_not_to_fake_it(tmp_path):
    from xiaozhi.bot import Bot
    b = Bot.__new__(Bot)
    job = Job("阿明", "text", "评一下有什么价值", quoted="xx转发的聊天记录，全文：…",
              quoted_digest="开头摘要", record_read="「a.md」的正文：\n真正的步骤")
    hint = b._quote_hint(job)
    assert "真材实料" in hint and "真正的步骤" in hint and "别装读过" in hint
    digest_hint = b._quote_hint(Job("阿明", "text", "评", quoted="x", quoted_digest="d"))
    assert "read_quoted_files" in digest_hint
    # a plain link card carries its url — the model must be told to read it,
    # not to answer from the title (live 2026-12-16: answered from a Bing
    # search instead, "这篇的具体内容我没查到")
    link_hint = b._quote_hint(Job("阿明", "text", "评", quoted="某作者发文",
                                  quoted_url="https://example.com/a.html"))
    assert "read_link" in link_hint and "https://example.com/a.html" in link_hint
    assert "read_quoted_files" not in link_hint
    # a bilibili card is a video to watch, not an article to open: read_link
    # on a video page lifts only the shell (live 2026-12-17: a quoted card
    # got '这个网页我打不开')
    bili_hint = b._quote_hint(Job("阿明", "text", "这个视频怎么样", quoted="3分钟看完XX",
                                  quoted_url="https://www.bilibili.com/video/BV1xx411c7mD"))
    assert "选 watch" in bili_hint and "BV1xx411c7mD" in bili_hint
    assert "不要选 read_link" in bili_hint


def test_a_file_clicked_in_the_record_viewer_is_found_in_the_attach_tree(tmp_path):
    b = fake_bot(tmp_path)
    deep = tmp_path / "msg" / "attach" / "h1" / "2026-12" / "Rec" / "fa04" / "F" / "0_0"
    deep.mkdir(parents=True)
    (deep / "Skill.md").write_text("正文落在 attach 树里", encoding="utf-8")
    out = record_plugin.read(b, ["Skill.md"])
    assert "正文落在 attach 树里" in out


def test_a_file_landed_in_both_places_is_read_from_the_newest(tmp_path):
    b = fake_bot(tmp_path)
    deep = tmp_path / "msg" / "attach" / "h" / "2026-11" / "Rec" / "r" / "F" / "0_0"
    deep.mkdir(parents=True)
    (deep / "a.md").write_text("查看器里的旧版", encoding="utf-8")
    import os, time
    new = b.file_root / "2026-12" / "a.md"
    new.write_text("聊天文件的新版", encoding="utf-8")
    os.utime(new, (time.time() + 5, time.time() + 5))  # the newest wins, not the newest tree
    out = record_plugin.read(b, ["a.md"])
    assert "聊天文件的新版" in out and "旧版" not in out


def test_glob_characters_in_a_name_stay_literal(tmp_path):
    b = fake_bot(tmp_path)
    (b.file_root / "2026-12" / "电商白底图[1].md").write_text("字面文件名", encoding="utf-8")
    out = record_plugin.read(b, ["电商白底图[1].md"])
    assert "字面文件名" in out


def test_a_live_bot_clicks_the_rows_nobody_clicked(tmp_path):
    b = fake_bot(tmp_path)
    seen = {}

    class Act:
        def open_chat(self, group):
            seen["group"] = group

        def fetch_file(self, names, landed):
            seen["names"] = names
            (b.file_root / "2026-12" / "星.md").write_text("点开取回的正文", encoding="utf-8")
            return ["星.md"]

    b.act, b.live = Act(), True
    out = record_plugin.read(b, ["星.md", "没戏.md"], group="AI茶话会")
    assert seen == {"group": "AI茶话会", "names": ["星.md", "没戏.md"]}
    assert "点开取回的正文" in out
    assert "「没戏.md」：这边取不到正文" in out


def test_a_bot_that_is_not_live_never_drives_the_ui(tmp_path):
    b = fake_bot(tmp_path)

    class Act:
        def open_chat(self, group):
            raise AssertionError("must not drive the UI when not live")

    b.act, b.live = Act(), False
    out = record_plugin.read(b, ["x.md"], group="AI茶话会")
    assert "群里没人打开过，这边没有正文。" in out


def test_a_failed_fetch_is_tolerated(tmp_path):
    b = fake_bot(tmp_path)

    class Act:
        def open_chat(self, group):
            pass

        def fetch_file(self, names, landed):
            raise record_plugin.ActuatorError("record viewer would not open")

    b.act, b.live = Act(), True
    out = record_plugin.read(b, ["x.md"], group="AI茶话会")
    assert "这边取不到正文" in out
