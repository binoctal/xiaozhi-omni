"""The task board: what the bot owes right now, one line per thread.

The decisions of 2026-12-16, as tests:
- only what concerns us boards: a real @, a follow-up, a recovered @;
  a name-only mention publishes "named" and never reaches the board
- one thread per (group, asker): a new ask while owed refreshes the
  LATEST, it does not queue; the board file holds only live threads
- one reply settles the whole thread; quiet/expired settle it too;
  only send failure keeps it on the board, marked
- anything unmanaged for a day is swept off the board
"""
from __future__ import annotations

import time

from xiaozhi.core.bus import EventBus
from xiaozhi.core.ledger import SWEEP_AFTER, TaskBoard, report

SRC = ["43299863195@chatroom", "wxid_u", 1719]


def wired(home=None) -> tuple[EventBus, TaskBoard]:
    board = TaskBoard(home)
    bus = EventBus()
    bus.subscribe("", board.hear)
    return bus, board


def test_a_thread_lives_from_mention_to_reply(tmp_path):
    bus, board = wired(tmp_path)
    bus.publish("mention", group="AI茶话会", asker="小蓝", cmd="text",
                src=SRC, ask="文字评价一下")
    live = board.owed()
    assert len(live) == 1 and live[0]["ask"] == "文字评价一下"
    bus.publish("sent", group="AI茶话会", asker="小蓝", voice=False,
                text="这篇的主张是…", src=SRC)
    assert board.owed() == []  # done is removed, not archived on the board
    import json
    assert json.loads((tmp_path / "tasks.json").read_text())["threads"] == []


def test_a_new_ask_refreshes_the_same_thread_not_a_queue(tmp_path):
    bus, board = wired(tmp_path)
    bus.publish("mention", group="g", asker="u", cmd="text", src=["g", "u", 1], ask="第一个问题")
    bus.publish("mention", group="g", asker="u", cmd="text", src=["g", "u", 2], ask="第二个问题")
    live = board.owed()
    assert len(live) == 1 and live[0]["ask"] == "第二个问题"  # the latest
    assert live[0]["since"] <= live[0]["last"]  # born earlier, asked later
    # a follow-up while owed refreshes it too — same thread
    bus.publish("followup", group="g", asker="u", src=["g", "u", 3], ask="那第二点呢")
    live = board.owed()
    assert len(live) == 1 and live[0]["ask"] == "那第二点呢" and live[0]["cmd"] == "followup"
    # settled by a stranger's key: another person's thread is untouched
    bus.publish("sent", group="g", asker="别人", voice=False, text="答", src=["g", "x", 9])
    assert len(board.owed()) == 1


def test_name_only_mentions_stay_off_and_cannot_settle_someone(tmp_path):
    bus, board = wired(tmp_path)
    bus.publish("mention", group="g", asker="u", cmd="text", src=SRC, ask="真@的问题")
    # the "named" event (name without @) never boards: nothing to assert on
    # the board beyond it — but its quiet must not settle the owed thread
    bus.publish("quiet", group="g", asker="u", by_name=True)
    assert len(board.owed()) == 1
    bus.publish("quiet", group="g", asker="u", by_name=False)
    assert board.owed() == []


def test_send_failure_keeps_the_thread_marked(tmp_path):
    bus, board = wired(tmp_path)
    bus.publish("mention", group="g", asker="u", cmd="voice", src=SRC, ask="唱")
    bus.publish("send_failed", group="g", asker="u", error="open_chat miss",
                tries=1, src=SRC)
    live = board.owed()
    assert live[0]["state"] == "failed" and live[0]["tries"] == 1
    bus.publish("sent", group="g", asker="u", voice=True, text="…", src=SRC)
    assert board.owed() == []


def test_expired_and_recovered(tmp_path):
    bus, board = wired(tmp_path)
    bus.publish("mention", group="g", asker="u", cmd="text", src=SRC, ask="问")
    bus.publish("expired", group="g", asker="u", src=SRC, age=301)
    assert board.owed() == []
    bus.publish("recovered", group="g", asker="u", cmd="text", src=SRC, ask="问")
    live = board.owed()
    assert live[0]["recovered"] is True
    bus.publish("sent", group="g", asker="u", voice=False, text="补答", src=SRC)
    assert board.owed() == []


def test_a_day_unmanaged_is_swept_off(tmp_path):
    bus, board = wired(tmp_path)
    bus.publish("mention", group="g", asker="u", cmd="text", src=SRC, ask="问")
    # age the thread past the sweep line, then any event triggers the sweep
    key = ("g", "u")
    board.threads[key]["last"] = time.time() - SWEEP_AFTER - 60
    bus.publish("mention", group="别的群", asker="别人", cmd="text", src=["w", "d", 1], ask="新")
    assert key not in board.threads
    assert len(board.owed()) == 1  # only the fresh one stays


def test_the_board_survives_a_restart(tmp_path):
    bus, _ = wired(tmp_path)
    bus.publish("mention", group="g", asker="u", cmd="text", src=SRC, ask="问")
    bus2, board2 = wired(tmp_path)  # a fresh boot reads the same board
    live = board2.owed()
    assert len(live) == 1 and live[0]["asker"] == "u"
    bus2.publish("sent", group="g", asker="u", voice=False, text="答", src=SRC)
    assert board2.owed() == []


def test_report_reads_like_a_task_list(tmp_path):
    bus, _ = wired(tmp_path)
    bus.publish("mention", group="AI茶话会", asker="小蓝", cmd="text",
                src=SRC, ask="这篇怎么看")
    out = report(tmp_path)
    assert "AI茶话会" in out and "这篇怎么看" in out and "owed (1)" in out
    bus.publish("sent", group="AI茶话会", asker="小蓝", voice=False,
                text="答", src=SRC)
    assert "owed: none" in report(tmp_path)


def test_memory_only_board_never_writes(tmp_path):
    bus, board = wired()  # no home
    bus.publish("mention", group="g", asker="u", cmd="text", src=SRC, ask="问")
    assert board.owed() and board.path is None
    assert list(tmp_path.rglob("tasks.json")) == []


def test_songs_section_reads_the_cover_queue_itself(tmp_path, monkeypatch):
    import json
    from xiaozhi import cover
    from xiaozhi.core.ledger import _songs_section
    (tmp_path / "requests.json").write_text(json.dumps([
        {"status": "running", "query": "听海", "title": "听海", "seen_at": time.time(),
         "waiters": [{"group": "g", "asker": "u"}]},
        {"status": "holding", "query": "稻香", "title": "稻香",
         "seen_at": time.time() - 90000, "waiters": [{"group": "g", "asker": "d"}]},
        {"status": "sent", "query": "已唱", "title": "已唱",
         "seen_at": time.time(), "waiters": []},
    ]))
    from types import SimpleNamespace
    monkeypatch.setattr(cover, "TOOLCHAIN", SimpleNamespace(work_root=str(tmp_path)))
    out = _songs_section()
    assert "rendering" in out and "听海" in out
    # a holding song unmanaged for over a day is not shown; a sent one is not
    # in the making either
    assert "稻香" not in out and "已唱" not in out
