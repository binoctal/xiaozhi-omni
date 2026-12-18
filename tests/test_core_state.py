"""ADR 0002 S1: the StateStore and the EventBus earn their keep.

What must hold (the three guarantees of the refactor, state half):
- one @, one committed answer, ever — and it survives a restart (disk)
- write-ahead: the mark is visible before the send, not after
- a bare Bot (no home) can never write a real file
- one bad bus listener must not take the reply path down
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

from xiaozhi.core.bus import EventBus
from xiaozhi.core.state import StateStore, summarize


def job(asker="u", at=None, seen_at=None, src=("g@chatroom", "wxid_u", 1)):
    return SimpleNamespace(asker=asker, group="g", kind="text", question="q",
                           at=at if at is not None else int(time.time()),
                           seen_at=seen_at if seen_at is not None else time.time(),
                           src=src, tries=0)


# ---- answered ----------------------------------------------------------------

def test_answered_survives_a_restart(tmp_path):
    a = StateStore(tmp_path)
    a.mark_answered(("g@chatroom", "wxid_u", 7))
    b = StateStore(tmp_path)  # a fresh instance = what a restart sees
    assert ("g@chatroom", "wxid_u", 7) in b.answered


def test_mark_answered_is_write_ahead(tmp_path):
    a = StateStore(tmp_path)
    a.mark_answered(("g@chatroom", "wxid_u", 8))
    # visible on disk before any send happened — crash right here must not
    # allow a second answer to the same @
    line = json.loads(a.answered_path.read_text().splitlines()[-1])
    assert (line["t"], line["s"], line["i"]) == ("g@chatroom", "wxid_u", 8)


def test_memory_only_store_never_writes(tmp_path):
    a = StateStore()  # no home: tests, or any path that never wired one
    assert a.answered_path is None
    a.mark_answered(("g", "u", 1))
    a.note("mention", src=["g", "u", 1])
    a.beat()
    assert list(tmp_path.rglob("*.jsonl")) == []  # nothing anywhere near disk


# ---- pending TTL ----------------------------------------------------------------

def test_pending_expires_by_when_the_at_was_sent(tmp_path):
    a = StateStore(tmp_path)
    expired_at = int(time.time()) - 720
    a.pending.append(job(at=expired_at, seen_at=time.time() - 5, src=None))
    a.pending.append(job(at=int(time.time()) - 30, seen_at=time.time() - 25,
                         src=("g", "u", 2)))
    dropped = a.drop_expired()
    assert [j.src for j in a.pending] == [("g", "u", 2)]
    # the dropped (job, age) pairs come back — the caller publishes
    # "expired" on the bus, the audit bridge writes it (not the store)
    assert len(dropped) == 1 and dropped[0][0].group == "g"  # job() hardcodes group="g"
    assert 700 < dropped[0][1] < 740
    assert not a.audit_path.exists() or "expired" not in a.audit_path.read_text()


# ---- the bus ----------------------------------------------------------------

def test_bus_delivers_in_subscription_order_and_isolates_failures():
    bus = EventBus()
    seen = []
    bus.subscribe("", lambda e: seen.append(("all", e["kind"])))
    bus.subscribe("mention", lambda e: seen.append(("mention", e["kind"])))
    bus.subscribe("mention", lambda e: (_ for _ in ()).throw(RuntimeError("boom")))
    ev = bus.publish("mention", group="g")
    assert seen == [("all", "mention"), ("mention", "mention")]
    assert ev["kind"] == "mention" and ev["group"] == "g"  # publish returns the event
    bus.publish("other")  # the kind subscriber is not called; the catch-all is
    assert seen == [("all", "mention"), ("mention", "mention"), ("all", "other")]


def test_state_hears_what_the_bus_publishes(tmp_path):
    store = StateStore(tmp_path)
    bus = EventBus()
    bus.subscribe("", store.hear)
    bus.publish("mention", group="g", asker="u", src=["g", "u", 9])
    bus.publish("sent", group="g", asker="u", src=["g", "u", 9], text="hi")
    rows = [json.loads(ln) for ln in store.audit_path.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["mention", "sent"]
    # the causal chain: one @, its mention, its send — src runs through both
    assert rows[0]["src"] == ["g", "u", 9] and rows[1]["src"] == ["g", "u", 9]


# ---- heartbeat & summarize ------------------------------------------------------

def test_heartbeat_writes_atomic_and_throttles(tmp_path):
    a = StateStore(tmp_path)
    a.beat(pid=123, min_interval=30)
    first = json.loads(a.heartbeat_path.read_text())
    assert first["pid"] == 123
    a.beat(pid=456, min_interval=30)  # too soon: the beat is a no-op
    again = json.loads(a.heartbeat_path.read_text())
    assert again["pid"] == 123


def test_summarize_counts_the_window_and_reads_the_heartbeat(tmp_path):
    (tmp_path / "logs").mkdir()
    now = time.time()
    with (tmp_path / "logs" / "audit.jsonl").open("w") as f:
        f.write(json.dumps({"ts": now - 60, "kind": "mention", "src": ["g", "u", 1]}) + "\n")
        f.write(json.dumps({"ts": now - 60, "kind": "sent", "src": ["g", "u", 1]}) + "\n")
        f.write(json.dumps({"ts": now - 90000, "kind": "ancient"}) + "\n")
    (tmp_path / "logs" / "heartbeat").write_text(json.dumps({"ts": now, "pid": 1}))
    out = summarize(tmp_path)
    counts = out.splitlines()[0]
    assert "mention=1" in counts and "sent=1" in counts and "ancient" not in counts
    assert "alive" in out
    (tmp_path / "logs" / "heartbeat").write_text(json.dumps({"ts": now - 999, "pid": 1}))
    assert "STALE" in summarize(tmp_path)


def test_summarize_on_a_silent_home_is_still_friendly(tmp_path):
    out = summarize(tmp_path)
    assert "none" in out and "heartbeat: none yet" in out
