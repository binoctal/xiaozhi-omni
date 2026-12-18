"""The egress onion (ADR 0002 Q14): every line this bot says leaves through
here, five layers deep, in this order —

    scrub   the leak firewall, once more at the door: even a text that was
            redacted at generation time passes it again (a cover's line, a
            plugin's words — nobody bypasses the door)
    pace    quiet hours, rate windows, the reply delay: when to say it
    assert  risk-control assertions: a revoked mention is not answered, and
            the answer is counted the moment we commit to sending it
            (write-ahead — one @, one committed answer, ever)
    send    transport: open_chat, text, voice — the only wrappers touched
    audit   what went out, why, to whom: quota accounting, the sent-review
            list, the bus event; failures publish send_failed

Nothing else in this codebase may call the actuator's send or the voice
deliverer directly (old call sites are collected here as S3 moves them).
The layer that rejects owns the explanation: a silence is never mysterious,
it is a denied / send_failed / quiet line in the audit away.

S2 shape: the layers are methods on one object holding the Bot as its
context, so the code moved out of _answer_job verbatim. S4's composition
root wires explicit dependencies instead of the whole bot.
"""
from __future__ import annotations

import logging
import time

from ..actuator import ActuatorError, OpenChatError
from ..guard import Guard
from ..voiceinput import VoiceInputError

log = logging.getLogger(__name__)

# How many times a send may fail before the job is dropped. An open_chat miss
# is retried on a different budget than a failed paste: the chat search heals
# itself between rounds, a paste that fails twice in the same bad window will
# fail the third time too. After SEND_TRIES paste failures sending holds off
# for SEND_FAIL_COOLDOWN so a backlog cannot queue the same failures back to
# back. (Owned here since S2; bot.py re-exports for its callers and tests.)
OPEN_CHAT_TRIES = 3
SEND_TRIES = 2
SEND_FAIL_COOLDOWN = 300.0
SONG_AFTER_LINE = 4.0  # the line is read before the voice starts


class Egress:
    def __init__(self, ctx) -> None:
        self.ctx = ctx  # the Bot: its guard, actuator, voice, bus, state

    # ---- the one door ------------------------------------------------------
    def commit(self, job, *, text, audio, to, user, kind, ordered=False,
               with_delay=True, image=None) -> bool:
        """Send one answer for `job`. True = the job is done (drop it),
        False = it goes back on the pending queue for another round."""
        b = self.ctx
        text = self._scrub(text)
        verdict = self._pace(job, user, kind, text, audio, with_delay)
        if verdict is not None:
            return verdict
        # assert: a revoked (or deleted) mention must not be answered
        if job.src and not b._src_still_valid(job.src, job.at):
            log.info("mention from %r was revoked/removed before send; not answering", job.asker)
            return True
        return self._send(job, text=text, audio=audio, to=to, user=user,
                          kind=kind, ordered=ordered, image=image)

    # ---- layer 1: scrub ------------------------------------------------------
    def _scrub(self, text: str | None) -> str | None:
        if text is None:
            return None
        if (safe := Guard.redact(text)) is not None:
            log.warning("outbound text redacted at the door (leak firewall): %r", text)
            return safe
        return text

    # ---- layer 2: pace -------------------------------------------------------
    def _pace(self, job, user, kind, text, audio, with_delay) -> bool | None:
        b = self.ctx
        # A finished cover is a delivery, not an answer being typed: nothing
        # to wait for. The asker has already been waiting on the render.
        delay = 0.0 if job.audio else (b.guard.reply_delay(text or "") if with_delay else 0.0)
        log.info("will reply to %r in %.1fs: voice=%s text=%r", job.asker, delay, bool(audio), text or "")
        if not b.live:
            log.info("[dry-run] not sending")
            return True
        time.sleep(delay)
        ok, why = b.guard.allow(user, kind)
        if not ok:
            forever = b._denied_forever(why)
            log.info("%s after delay %s: %s", "skip" if forever else "defer", job.asker, why)
            b.bus.publish("denied", group=job.group or "", asker=job.asker,
                          why=why, forever=forever)
            return forever
        return None

    # ---- layers 4+5: send, then audit ----------------------------------------
    def _send(self, job, *, text, audio, to, user, kind, ordered, image=None) -> bool:
        b = self.ctx
        try:
            # Replies go to the group the mention came from; the OCR fallback
            # only ever sees this same chat, so the switch is a no-op for it.
            group = job.group or b.groups[0]
            b.act.open_chat(group)
            b.active_group = group
            if job.src:
                # Write-ahead: the answer counts the moment we commit to
                # sending it. Marking only after the send left a restart a
                # window to answer the same @ twice (live twice on 2026-12-14:
                # an icy link and a "是吧"). A send that then fails is a lost
                # answer, never a doubled one.
                b.state.mark_answered(job.src)
            if audio:
                if text:
                    # A finished cover: the line goes out, the song follows at
                    # once — one delivery, not two replies held apart by the
                    # cooldowns.
                    b.act.send_text(text, mention=None)  # no @-back on deliveries either
                    b._note_sent(group, text, asker=job.asker, ask=job.question,
                                 no_fix=bool(job.recalled))
                    b._note_thread(group, job.asker, text)
                    job.question = ""  # if the voice fails below, it is not said twice
                    b.guard.record(user, "text")
                    time.sleep(SONG_AFTER_LINE)
                # Native click-to-record voice message (no file, no text
                # teaser); a whole song leaves as several of them.
                b.voice.deliver(audio)
            else:
                # A real @ is answered with a real @-back (user 2026-12-16:
                # politeness — and a '该你了' without an @ never reached the
                # other side in the debate). A thread continuation (followup)
                # or a by-name answer stays plain: in-thread it is already
                # visible, and an unprompted @ pings people. A call still @s
                # the member asked for, and wins over the asker. A pat's word
                # back stays plain too: they are right there, a hand on the
                # shoulder is not answered with a ping.
                back = None if (job.followup or job.by_name or job.kind == "pat") else job.asker
                b.act.send_text(text, mention=to or back)
                b._note_sent(group, text, asker=job.asker, ask=job.question,
                             no_fix=bool(job.recalled))
                # The line was said TO the asker: their bare continuation
                # (no @) is caught for FOLLOWUP_WINDOW and judged by the
                # model. A continuation answered in turn deepens the thread
                # by one hop; a fresh @ re-opens it from zero.
                b._note_thread(group, job.asker, text,
                               hops=(job.followup_hops + 1) if job.followup else 0)
            if image:
                # One of the bot's own pictures (a watched video's still),
                # gated in the actuator to the bot's work area — it rides
                # right after the words it belongs to.
                b.act.send_picture(image)
                b.bus.publish("sent_picture", group=group, asker=job.asker,
                              path=str(image))
            b.guard.record(user, "song" if ordered else ("voice" if audio else kind))
            b.bus.publish("sent", group=group, asker=job.asker, voice=bool(audio),
                          text=(text or "")[:80], src=list(job.src) if job.src else [])
            return True
        except (ActuatorError, VoiceInputError) as e:
            find_only = isinstance(e, OpenChatError)
            limit = OPEN_CHAT_TRIES if find_only else SEND_TRIES
            log.error("send failed (try %d/%d): %s", job.tries + 1, limit, e)
            b.bus.publish("send_failed", group=job.group or "", asker=job.asker,
                          error=str(e)[:120], tries=job.tries + 1,
                          src=list(job.src) if job.src else [])
            if "logout dialog" in str(e):
                b.guard.trip(f"logout dialog during send: {e}")
                return True
            if not find_only:
                # After an open_chat miss the view may be the search panel or
                # an opened article; clicking "the input box" there can hit
                # comment/like controls. Do nothing — the next open_chat
                # recovers through the search box. Never wander off chatting.
                b._dismiss_or_trip()
            if getattr(e, "hopeless", False):
                job.tries = limit - 1  # the same click would open the same page again
            job.tries += 1
            if job.tries < limit:
                return False  # back to pending; the window state heals between rounds
            group = job.group or b.active_group
            if find_only:
                log.error("dropping reply to %r in %r: chat not found in %d tries",
                          job.asker, job.group, limit)
            else:
                log.error("dropping reply to %r in %r: send kept failing", job.asker, job.group)
                b._send_cool_until = time.time() + SEND_FAIL_COOLDOWN
                b._alert("微信 bot 发送失败",
                         f"给「{group}」的回复试了 {job.tries} 次都没发出去，已暂停发送 "
                         f"{int(SEND_FAIL_COOLDOWN)} 秒，请检查微信窗口")
            return True
