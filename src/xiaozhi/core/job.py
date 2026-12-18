"""The Job: one ask, on its way to one answer (ADR 0002).

A Job is the currency every layer trades in — channels mint them from raw
perception, the core paces and routes them, the egress onion pays them out.
It lives here, in the core, so channels and plugins can import it without
touching the composition root.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Job:
    asker: str
    kind: str  # text | voice | song | help | notice | cover | look | pat
    question: str
    audio: str = ""  # a finished cover, to go out as a voice message
    image: str = ""  # one of the bot's own pictures (a watched video's still), sent after the text
    box: tuple[int, int, int, int] | None = None  # bubble box in history-region coordinates
    group: str = ""  # which target group the mention came from (reply routing)
    seen_at: float = field(default_factory=time.time)  # for deferred-reply TTL
    tries: int = 0  # send attempts that failed (open_chat misses etc.)
    # identity of the source message (talker, sender_username, local_id) so a
    # reply can re-check the mention still exists (revoke) and be logged as
    # answered across restarts
    src: tuple[str, str, int] | None = None
    # when the mention was sent (unix seconds; 0 = not known). A picture is
    # looked for by it: the nearest one to the @, above or below
    at: int = 0
    # the bot was named in the message but not @-ed: the reply is unasked-for
    by_name: bool = False
    # the ask is a reply quoting a message: what was quoted ("_lshady发的一张图片"),
    # and the quoted picture itself when it is one (it, not the nearest, is looked at)
    quoted: str = ""
    quoted_md5: str = ""
    quoted_at: float = 0.0  # when the quoted message itself was sent (its file is found by that time)
    quoted_url: str = ""
    quoted_digest: str = ""  # a quoted chat record's first lines, when it is one
    # what read_quoted_files brought back for this ask: the files' own text
    # (and the ones that had none), so the second round answers on it
    record_read: str = ""
    # an errand answer already made for this ask: a failed send retries the
    # job, and the pace and the lookup are paid once, not per attempt
    errand_answer: str = ""
    # the bot's last line to this asker, and their message (no @) may be
    # continuing that thread: carried so the reply knows what it continues
    followup: str = ""
    # how many bare messages deep that thread already is (caps the chain)
    followup_hops: int = 0
    # a re-answer after the last one was recalled by the post-send review:
    # the withdrawn line, and why it was judged unfit
    recalled: str = ""
    recall_why: str = ""
    # self-wake after a failed generation (live 2026-12-16 17:08: a rate-
    # limited LLM call dropped a real @ that the 5-min audit net could not
    # reach either): attempts so far, and when the next one may run
    gen_failures: int = 0
    gen_retry_at: float = 0.0
    # minted by a restart's backlog replay (or the audit net's recovery):
    # old by design. Its pacing TTL counts from the queue, not the send,
    # and the reply carries a lateness fact for the model to word.
    replayed: bool = False


def parse_command(text: str) -> tuple[str, str]:
    # Leading punctuation can survive mention stripping ('@name,/voice ...' keeps
    # its comma now that the mention match no longer swallows punctuation).
    t = text.strip().lstrip(" ：:，,、。；;")
    for prefix, kind in (("/语音", "voice"), ("/唱", "song"), ("/help", "help"), ("/帮助", "help")):
        if t.startswith(prefix):
            return kind, t[len(prefix):].strip(" ：:，,")
    return "text", t


def split_group_sender(content: str) -> tuple[str, str]:
    """Group bodies stored by WeChat carry a '<shown-name>: \\n' prefix where
    shown-name is exactly the name WeChat displays in that group (group nick,
    remark, or raw wxid) — the name an @-back must use. Return (body, shown_name);
    shown_name is '' when no prefix is present (private chats, odd messages)."""
    first, sep, rest = content.partition("\n")
    name = first.rstrip()
    if sep and name.endswith(":") and 0 < len(name) <= 65:
        return rest.lstrip("\n"), name[:-1].strip()
    return content, ""
