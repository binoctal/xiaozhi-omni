"""Group requests for a song the bot has not sung yet.

A cover takes minutes and the GPU, so it is never made on the bot's main
loop. The request is queued here, rendered by a separate process in the
background, and handed back to the main loop when there is something to
deliver or to explain. The queue is on disk: the asker has already been
told it is coming, so a restart must not lose that.
"""
from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import cover

log = logging.getLogger("coverqueue")

# Every stage has its own deadline inside the render; this one bounds the
# whole process, lookups included.
TOTAL_DEADLINE = sum(cover.DEADLINE.values()) + 120.0
QUEUED = ("queued", "running")  # count against max_pending: one song being made at a time
TURNED_DOWN = "turned down on review"  # why a made song was not sung
# A render that failed for the machine's sake (a dropped download, a stage
# that hung) is asked again before anyone is told (user call 2026-12-13: when
# it can be sung after all, sing it and send it — do not give up at the first
# drop). Live 18:45: one dropped download was the whole story of 稻香.
AGAIN = 3
AGAIN_WAIT = 120.0
# A take that did not land in time is made again at once: a dropped download
# or a crashed stage is given time to come back, a take has nothing to recover.
RETAKE_WAIT = 5.0
STAGE_LOG = re.compile(r".*: \d+s")  # a stage's timing: "cover: lead only: 17s"


@dataclass
class Request:
    query: str                    # the title as asked ("海")
    alt: str = ""                 # the same request, leading verb kept ("听海")
    whole: bool = False           # the whole song was asked for, not the excerpt
    waiters: list[dict] = field(default_factory=list)  # {"group", "asker"}, oldest first
    status: str = "queued"        # queued | running | ready | holding | failed; ended: expired | sent
    seen_at: float = field(default_factory=time.time)
    reason: str = ""              # why a render failed
    tries: int = 1                # how many times it has been queued (a resumed one is 2)
    ended_at: float = 0.0         # when it left the queue failed, expired or sent (0 = still open)
    brief: str = ""               # an adaptation ask: the render is the adapt pipeline, not cover
    title: str = ""               # the plain song name (query is the synthetic adapted name when brief)
    served: list = field(default_factory=list)  # waiters the sender confirmed delivered, peeled one by one


def again_wait_for(reason: str, default: float) -> float:
    """How long to wait before `reason` is asked again."""
    return RETAKE_WAIT if "not provably in sync" in reason else default


PID_FILE = "render.pid"


def render_alive(work_dir: Path) -> int | None:
    """The pid of a render still working in this directory, if any. Whoever
    starts a render writes its pid there; the child outlives a bot restart,
    so a restarting bot reads this instead of starting a rival against the
    same files (live 2026-12-14 19:08: two renders raced in one output
    directory and one died trampled). The cmdline is re-checked, so a pid
    that died and got recycled never counts."""
    try:
        pid = int((work_dir / PID_FILE).read_text().strip())
    except (OSError, ValueError):
        return None
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except OSError:
        return None  # dead, or not this kind of machine: nothing to wait for
    if ("xiaozhi.cover" not in cmd and "xiaozhi.adapt" not in cmd) \
            or str(work_dir) not in cmd:
        return None
    return pid


def render_elsewhere(query: str, alt: str, root: Path, whole: bool = False,
                     brief: str = "", title: str = "") -> str:
    """Make the cover in a fresh process, so the models' GPU memory and any
    hang die with it. Returns "" once the cover is on disk, else why it is not.
    With `brief` the render is an adaptation: the adapt pipeline runs on the
    plain `title` and files its artifact under the synthetic `query`'s own
    directory, so a plain ask never finds it and vice versa.

    A render another bot (before a restart) left running is waited for, never
    raced: its pid file says it is alive, so this side only watches for the
    cover to appear or the pid to die.

    The child's output goes to work/render.log, NEVER a pipe: a piped child
    outliving the bot gets EPIPE on its next progress line the moment the bot
    that spawned it dies (live 2026-12-14 21:33 and 21:50: two whole-song
    renders, each healthy at 55% CPU, each killed minutes after a bot restart
    — the "adopt the orphan" design was silently defeated by the pipe). A log
    file has no reader to lose."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home()),
           "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    work = cover.work_dir(query, root)
    if brief:
        argv = [sys.executable, "-m", "xiaozhi.adapt", title or query,
                "--brief", brief, "--out", str(work)]
    else:
        argv = [sys.executable, "-m", "xiaozhi.cover", "render", query,
                "--alt", alt, "--out", str(work)]
        if whole:
            argv.append("--whole")
    if whole:
        argv.append("--whole")
    if render_alive(work) is not None:
        # The deadline covers the orphan too: no stage of it runs longer than
        # the stages' own deadlines, which TOTAL_DEADLINE already bounds.
        deadline = time.monotonic() + TOTAL_DEADLINE
        while time.monotonic() < deadline:
            if cover.cached(query, alt, root, whole):
                log.info("adopted a render of %r left by a previous run", query)
                return ""
            if render_alive(work) is None:
                # it died without leaving a cover: the retry below owns it now
                ended = "the previous render ended without a cover"
                break
            time.sleep(5.0)
        else:
            ended = f"the previous render did not finish within {TOTAL_DEADLINE:.0f}s"
        return ended
    try:
        work.mkdir(parents=True, exist_ok=True)
        log_path = work / "render.log"
        with log_path.open("wb") as logf:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                env=env, start_new_session=True)
            (work / PID_FILE).write_text(str(proc.pid))
            try:
                proc.wait(timeout=TOTAL_DEADLINE)
            except subprocess.TimeoutExpired:
                try:  # its own process group: the model stages die with it
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                return f"stage 'render' did not finish within {TOTAL_DEADLINE:.0f}s"
    except OSError as e:
        return f"the render could not start: {e}"
    if cover.cached(query, alt, root, whole):
        return ""
    # The render's verdict is one line at the head of its log, its stage
    # timings right behind it — read back from render.log.
    try:
        lines = (work / "render.log").read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    for line in lines:
        if line.startswith("REJECTED: "):
            return line[len("REJECTED: "):].strip()
    # How long each stage took, kept with the bot's own log: a slow song
    # must be accountable stage by stage without digging for render.log.
    for ln in lines:
        if STAGE_LOG.fullmatch(ln.strip()):
            log.info("render of %r: %s", query, ln.strip())
    # No verdict line: the render died mid-stage — killed, crashed, or the
    # machine went down under it. Always the machine's doing (a stage's own
    # refusal prints REJECTED above), and the reason must say so: the last
    # progress line once stood in for a verdict, and a stopped render
    # poisoned the song's name for a day (live 2026-12-14 22:39, 七里香).
    return f"the render ended without a cover (status {proc.returncode})"


class CoverQueue:
    def __init__(self, root: Path | str, *, render: Callable = render_elsewhere,
                 review_first: bool = True, clock: Callable[[], float] = time.time,
                 max_pending: int = 2, ttl: float = 7200.0, again_wait: float | None = None) -> None:
        self.root = Path(root)
        self.path = self.root / "requests.json"
        self.render, self.clock = render, clock
        # With a review step a song waits for the operator's verdict; without
        # one every finished cover may go out.
        self.approved = (lambda key: None) if review_first else (lambda key: True)
        self.max_pending, self.ttl = max_pending, ttl
        self.again_wait = AGAIN_WAIT if again_wait is None else again_wait
        self.requests: list[Request] = []
        self.done: list[Request] = []  # ended: failed, expired or sent
        self.finished: list[Request] = []  # off the worker, not yet looked at
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # ---- the main loop's side ------------------------------------------
    def start(self) -> None:
        """Pick up what a previous run left and begin rendering in the
        background. Live runs only: a dry run must not make a cover whose
        delivery it would then throw away."""
        self.restore()
        if self._thread is None:
            self._thread = threading.Thread(target=self._work, name="cover", daemon=True)
            self._thread.start()

    def submit(self, query: str, alt: str, group: str, asker: str,
               whole: bool = False, brief: str = "",
               named: str = "") -> tuple[str, str]:
        """A song request, for the verse excerpt unless `whole` is asked for.
        With `brief` it is an adaptation: the request is keyed by the synthetic
        name 改编《song》：brief, so the same brief joins one render while a
        plain ask for the song never meets the adapted artifact. `named` is
        the catalog's name for the song: a cover made under it answers here
        without a render. Returns (outcome, what): "cached" carries the file
        to send now; "failed before" carries why it could not be made lately;
        "queued", "joined", "holding" and "full" carry nothing."""
        plain = query
        if brief:
            query, alt = f"改编《{query}》：{brief}", ""
        with self._lock:
            done = cover.cached(query, alt, self.root, whole, named=named)
            if done is not None and self._verdict_of(query, alt, whole) is True:
                return "cached", str(done)
            if done is None:
                before = cover.known_failure(query, alt, self.root, self.clock())
                if before:
                    return "failed before", before  # same song, same wall: say so now
            waiter = {"group": group, "asker": asker}
            for req in self.requests:
                # a whole-song ask does not ride along on an excerpt (or the
                # other way): the waiters would be promised the wrong shape
                if req.query == query and req.alt == alt and req.whole == whole:
                    if waiter not in req.waiters:
                        req.waiters.append(waiter)
                    self._save()
                    return ("holding" if req.status == "holding" else "joined"), ""
            if sum(r.status in QUEUED for r in self.requests) >= self.max_pending:
                return "full", ""
            status = "holding" if done is not None else "queued"
            self.requests.append(Request(query, alt, whole, [waiter], status, self.clock(),
                                         brief=brief, title=plain))
            self._save()
        log.info("cover %s: %r for %r in %r", status, query, asker, group)
        return status, ""

    def settle(self) -> list[tuple[Request, str]]:
        """What the main loop owes someone right now: (request, verdict) for
        verdict "review" (made, waiting for the operator), "ready", "failed"
        or "expired" (nobody waited this long). Each request is handed out
        once per verdict."""
        now, events = self.clock(), []
        with self._lock:
            kept = [r for r in self.done if now - (r.ended_at or r.seen_at) <= self.ttl]
            pruned = len(kept) != len(self.done)
            self.done = kept
            fresh, self.finished = self.finished, []
            for req in fresh:
                if req.status == "ready" and self._verdict_of(req.query, req.alt, req.whole) is not True:
                    req.status = "holding"
                    events.append((req, "review"))
            for req in list(self.requests):
                if req.status == "running":
                    continue  # past its time or not, it is not here to deliver
                verdict = self._verdict(req, now)
                if verdict == "ready":
                    # Handed to the sender, not sent yet: the request stays
                    # open until the sender confirms (delivered()). A restart
                    # in between hands it out again — a song played twice
                    # beats a song nobody got (live 2026-12-15 21:21: marked
                    # sent before the send, the restart dropped 唱好了 and
                    # the voice, and nobody was the wiser).
                    req.status = "sending"
                    events.append((req, verdict))
                elif verdict:
                    self.requests.remove(req)
                    req.ended_at = now
                    ended = Request(**asdict(req))
                    ended.status = verdict
                    self.done.append(ended)
                    events.append((req, verdict))
            if pruned or fresh or events:
                self._save()
        return events

    def delivered(self, group: str, asker: str) -> None:
        """The sender confirmed the delivery went out (egress said so): that
        group's waiter is settled. The last waiter ends the request as sent;
        until then a restart re-hands the rest out."""
        with self._lock:
            waiter = {"group": group, "asker": asker}
            for req in list(self.requests):
                if req.status != "sending" or waiter not in req.waiters:
                    continue
                req.waiters = [w for w in req.waiters if w != waiter]
                req.served = req.served + [waiter]
                if not req.waiters:
                    self.requests.remove(req)
                    ended = Request(**asdict(req))
                    ended.status, ended.ended_at = "sent", self.clock()
                    ended.waiters = req.served  # history keeps everyone it went to
                    self.done.append(ended)
            self._save()

    def _verdict(self, req: Request, now: float) -> str:
        if req.status == "failed":
            return "failed"
        if req.status == "sending":
            # in the sender's hands; only its own staleness can end it now
            return "expired" if now - req.seen_at > self.ttl else ""
        if req.status == "holding":
            heard = self._verdict_of(req.query, req.alt, req.whole)
            if heard is False:
                req.reason = TURNED_DOWN
                return "failed"
        if now - req.seen_at > self.ttl:
            return "expired"
        if req.status in ("ready", "holding") and self._verdict_of(req.query, req.alt, req.whole) is True:
            return "ready"
        return ""

    def _verdict_of(self, query: str, alt: str, whole: bool = False) -> bool | None:
        """The operator's verdict on this song: True (may be sent), False, or
        None when nobody has listened yet. A take whose diction sits in the
        grey band (over MAX_CER, under CER_GIVE_UP) is nobody's to send
        unheard, review step or no review step (2026-12-16 豆浆油条: CER 0.36
        went straight out) — the operator's ear clears it, once and for the
        song. Past that band, with no review step every finished cover may go
        out: one held back for a listener left the group waiting (live
        2026-12-13 19:21, 稻香 was made in 90s and never sung). Either
        reading of the title may carry the verdict."""
        for q in (query, alt):
            if q:
                heard = cover.review_verdict(q, self.root)
                if heard is not None:
                    return heard
        if cover.wants_the_ear(query, alt, self.root, whole):
            return None  # middling diction: only the operator's ear can clear it
        held = cover.keeper(query, alt, self.root, whole)  # one verdict per song, however it was asked
        return self.approved(held.name if held is not None else cover.song_key(query))

    def in_the_making(self, group: str) -> list[tuple[str, str, bool, bool]]:
        """(title, asker, made, whole) for every song asked for in this group
        that has not gone out yet; made = it is finished and about to be sung."""
        with self._lock:
            return [(r.query, w["asker"], r.status in ("ready", "holding"), r.whole)
                    for r in self.requests + self.finished
                    if r.status != "sending"  # in the sender's hands: owed by it now, not by the queue
                    for w in r.waiters if w["group"] == group]

    def ready_song(self, query: str, alt: str = "", whole: bool = False) -> Path | None:
        """The finished cover of this song when it may be sung now, else
        None. Read only: nothing is lined up."""
        done = cover.cached(query, alt, self.root, whole)
        if done is not None and self._verdict_of(query, alt, whole) is True:
            return done
        return None

    def whereabouts(self, title: str, group: str) -> tuple[str, str, int, bool] | None:
        """What became of the song `title` names, as this group asked for
        it: ("making", asker, made, whole) — still in line, or made and about
        to be sung; ("sent" | "failed" | "turned down", asker, tries) for the
        latest one that ended. None when the queue has no word of it: what
        it remembers lasts no longer than the delivery window."""
        asked = title.strip().casefold()

        def is_this(req: Request) -> bool:
            return any(asked == x.strip().casefold() for x in (req.query, req.alt) if x)

        def asker_of(req: Request) -> str:
            return next((w["asker"] for w in req.waiters if w["group"] == group), "")

        with self._lock:
            for req in self.requests + self.finished:
                if asker_of(req) and is_this(req):
                    return "making", asker_of(req), req.status in ("ready", "holding", "sending"), req.whole
            ended = [r for r in self.done if asker_of(r) and is_this(r)]
            if not ended:
                return None
            latest = max(ended, key=lambda r: r.ended_at)
            state = ("turned down" if latest.reason == TURNED_DOWN
                     else "failed" if self._ended_as(latest) == "expired" else self._ended_as(latest))
            return state, asker_of(latest), latest.tries

    def _ended_as(self, req: Request) -> str:
        """What ended a request in `done`; old records without a terminal
        status were sent before this was written down."""
        if req.status in ("failed", "expired", "sent"):
            return req.status
        return "sent"

    def lately(self, group: str) -> list[tuple[str, str, int]]:
        """(title, asker, tries) of this group's latest songs that did not
        get sung, newest first, at most two."""
        with self._lock:
            rows = []
            for req in sorted(self.done, key=lambda r: r.ended_at, reverse=True):
                if self._ended_as(req) not in ("failed", "expired"):
                    continue
                asker = next((w["asker"] for w in req.waiters if w["group"] == group), "")
                if asker:
                    rows.append((req.query, asker, req.tries))
                if len(rows) == 2:
                    break
            return rows

    def resume(self, group: str, asker: str, *, act: bool = True) -> tuple[str, str, str, str]:
        """Put this group's latest failed/expired song back in line once.
        Returns (outcome, title, alt reading, original asker) — both readings,
        as the render was asked, so the song can be named by either;
        `act=False` only reads what would be resumed (a dry run must not
        write or requeue)."""
        now = self.clock()
        with self._lock:
            # a song the listener did not like is made and stays made: lined
            # up again it would come back the same and fail the same way
            candidates = [r for r in self.done
                          if self._ended_as(r) in ("failed", "expired") and r.reason != TURNED_DOWN
                          and any(w["group"] == group for w in r.waiters)]
            if not candidates:
                active = [r for r in self.requests if any(w["group"] == group for w in r.waiters)]
                if not active:
                    return "none", "", "", ""
                current = max(active, key=lambda r: r.seen_at)
                original = next((w["asker"] for w in current.waiters if w["group"] == group), "")
                return "going", current.query, current.alt, original
            latest = max(candidates, key=lambda r: r.ended_at)
            original = next((w["asker"] for w in latest.waiters if w["group"] == group), "")
            active = next((r for r in self.requests if r.query == latest.query and r.alt == latest.alt), None)
            if active is not None:
                if act:
                    waiter = {"group": group, "asker": asker}
                    if waiter not in active.waiters:
                        active.waiters.append(waiter)
                        self._save()
                return "going", latest.query, latest.alt, original
            if latest.tries >= 2:
                return "given up", latest.query, latest.alt, original
            if sum(r.status in QUEUED for r in self.requests) >= self.max_pending:
                return "full", latest.query, latest.alt, original
            if act:
                self.done = [r for r in self.done if r is not latest]
                latest.status = "queued"
                latest.tries += 1
                latest.reason = ""
                latest.seen_at = now
                latest.ended_at = 0.0
                waiter = {"group": group, "asker": asker}
                if waiter not in latest.waiters:
                    latest.waiters.append(waiter)
                self.requests.append(latest)
                self._save()
            return "again", latest.query, latest.alt, original

    # ---- the worker's side ----------------------------------------------
    def restore(self) -> None:
        """Requests written by a previous run. One that was being made when
        that run died goes back in line, one that was made waits for its
        verdict, and stale ones are dropped."""
        try:
            saved = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        now = self.clock()
        with self._lock:
            for d in saved if isinstance(saved, list) else []:
                try:
                    req = Request(**d)
                except TypeError:
                    continue
                if req.ended_at:
                    if now - req.ended_at <= self.ttl:
                        self.done.append(req)
                    continue
                if req.status not in ("queued", "running", "ready", "holding", "sending"):
                    continue
                if now - req.seen_at > self.ttl:
                    continue
                # made but not yet approved -> waiting; being made -> back in
                # line; handed to a sender that died -> handed out again
                req.status = {"running": "queued", "ready": "holding",
                              "sending": "holding"}.get(req.status, req.status)
                self.requests.append(req)
            if self.requests or self.done:
                self._save()

    def _work(self) -> None:
        while not self._stop.wait(0.5):
            self._take_and_make()

    def _take_and_make(self) -> None:
        req = self._take()
        if req is not None:
            self._make(req)

    def _take(self) -> Request | None:
        with self._lock:
            if any(r.status == "running" for r in self.requests):
                return None
            for req in self.requests:
                if req.status == "queued":
                    req.status = "running"
                    self._save()
                    return req
            return None

    def _make(self, req: Request) -> None:
        for attempt in range(1, AGAIN + 1):
            req.reason = ""
            if cover.cached(req.query, req.alt, self.root, req.whole) is None:
                try:
                    if req.brief:
                        # the 6-arg call is the adapt pipeline's; the 4-arg one
                        # keeps every existing render stub working as it is
                        req.reason = self.render(req.query, "", self.root, req.whole,
                                                 req.brief, req.title or req.query)
                    else:
                        req.reason = self.render(req.query, req.alt, self.root, req.whole)
                except Exception as e:  # the asker was promised an answer: never stall silently
                    log.exception("cover render raised for %r", req.query)
                    req.reason = f"the render crashed: {e!r}"
            if not req.reason or not cover.machine_failure(req.reason) or attempt == AGAIN:
                break
            log.warning("cover: %r could not be made for the machine's sake (try %d/%d): %s; asking again",
                        req.query, attempt, AGAIN, req.reason)
            self._stop.wait(again_wait_for(req.reason, self.again_wait))
            if self._stop.is_set():
                break
            # the waiting was ours, not the asker's: the request is as good as new
            req.seen_at = self.clock()
        if req.reason:  # remembered: the next ask is answered at once, not after another try
            cover.note_failure(req.query, req.reason, self.root, self.clock())
        with self._lock:
            req.status = "ready" if not req.reason else "failed"
            self.finished.append(req)
            self._save()
        log.info("cover %s: %r (%s)", req.status, req.query, req.reason or "ok")

    def _save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / "requests.tmp"
        tmp.write_text(json.dumps([asdict(r) for r in self.requests + self.done], ensure_ascii=False))
        tmp.replace(self.path)
