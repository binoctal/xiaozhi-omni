"""Mouse/keyboard actions on the isolated display, shaped to look like a person.

Every command is pinned to the bot's DISPLAY, so nothing here can touch the user's desktop.
"""
from __future__ import annotations

import io
import logging
import random
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import ocr
from .config import BOT_HOME, Settings
from .layout import EXPECTED_H, EXPECTED_W, Layout
from .screen import grab, main_window, run, xenv

log = logging.getLogger("actuator")


class ActuatorError(RuntimeError):
    pass


class OpenChatError(ActuatorError):
    """open_chat could not reach the target conversation. The window may be
    left showing the search panel or (worst case) an opened search result —
    callers must NOT blindly click to 'clean up': in an article view the
    input-box coordinates hit comment/like controls. The next open_chat run
    recovers the view through the search box, which never moves.

    `hopeless` is set when trying again would repeat the very same miss (a
    search row opened a web page): the caller spends no more tries on it."""
    hopeless: bool = False

    def __init__(self, message: str, hopeless: bool = False) -> None:
        super().__init__(message)
        self.hopeless = hopeless


def record_quote_point(lines: list[ocr.Line]) -> tuple[int, int] | None:
    """The newest on-screen line that opens the quoted record. A reply's quote
    block reads '[Chat History]群聊的聊天记录' and the record card itself
    reads the same (live 2026-12-16) — clicking either opens the record
    viewer, so the bottom-most such line (the freshest ask's) is the one to
    click. A line of plain chat text that merely mentions 聊天记录 is safe to
    click too: a click on text does nothing."""
    hits = [l for l in lines if "聊天记录" in ocr.norm(l.text)]
    if not hits:
        return None
    best = max(hits, key=lambda l: l.cy)
    return int(best.cx), int(best.cy)


def record_row_point(name: str, lines: list[ocr.Line]) -> tuple[int, int] | None:
    """Where the record viewer shows `name`, as an offset into the region the
    lines were read from. The row carries the plain file name; containment
    beats ratio (OCR merges icon noise into rows and drops glyphs of long
    CJK+latin mixes), and only a strong match may be clicked — a weak one
    would download some other file."""
    best = (0.0, None)
    target = ocr.norm(name)
    for l in lines:
        text = ocr.norm(l.text)
        s = ocr.similarity(name, l.text)
        if target and (target in text or text in target):
            s = max(s, 0.9)
        if s > best[0]:
            best = (s, (int(l.cx), int(l.cy)))
    return best[1] if best[0] >= 0.6 else None


class Actuator:
    def __init__(self, settings: Settings, rng: random.Random | None = None) -> None:
        self.display = settings.display
        self.rng = rng or random.Random()
        self._layout: Layout | None = None

    # ---- window / layout ------------------------------------------------
    def layout(self, refresh: bool = False) -> Layout:
        if self._layout is None or refresh:
            found = main_window(self.display)
            if not found:
                raise ActuatorError("WeChat main window not found on the bot display")
            wid, rect = found
            if (rect.w, rect.h) != (EXPECTED_W, EXPECTED_H):
                run(self.display, "xdotool", "windowsize", wid, str(EXPECTED_W), str(EXPECTED_H))
                time.sleep(0.8)
                found = main_window(self.display)
                if not found or (found[1].w, found[1].h) != (EXPECTED_W, EXPECTED_H):
                    raise ActuatorError(f"unexpected window size {found[1] if found else None}")
                rect = found[1]
            self._layout = Layout(rect)
        return self._layout

    def snap(self) -> Image.Image:
        return grab(self.display)

    DEBUG_DIR = str(BOT_HOME / "logs" / "debug")

    def keep(self, tag: str, frame: Image.Image) -> None:
        """Keep one frame under `tag`: the latest, and a numbered copy. Four
        numbered slots turn over by being written over, so the frames before
        the last four misses of a kind survive (2026-12-13 18:22: the only
        frame of a miss was written over by its own retry 70 seconds later)."""
        import os
        os.makedirs(self.DEBUG_DIR, exist_ok=True)
        frame.save(f"{self.DEBUG_DIR}/{tag}.png")
        slots = [f"{self.DEBUG_DIR}/{tag}-{i}.png" for i in range(1, 5)]
        frame.save(min(slots, key=lambda f: os.path.getmtime(f) if os.path.exists(f) else 0.0))

    def snap_debug(self, tag: str) -> None:
        """Keep a debugging frame of right now around key actions (tiny cost)."""
        self.keep(tag, self.snap())

    # ---- in-app browser -------------------------------------------------
    def browser_windows(self) -> list[tuple[str, int, int, int, int]]:
        """The in-app browser's windows: (id, x, y, w, h). It is a window of
        its own laid over the main one (live 2026-12-13: 922x702+179+49), not
        a view inside it, so it is told by the window tree and never by OCR.
        The small helper windows of the same class are not it."""
        try:
            ids = run(self.display, "xdotool", "search", "--onlyvisible", "--class", "WeChatAppEx").split()
        except subprocess.CalledProcessError:
            return []  # xdotool exits 1 when nothing matches
        found = []
        for wid in ids:
            g = dict(line.strip().split(":", 1) for line in run(self.display, "xwininfo", "-id", wid).splitlines()
                     if ":" in line)
            w, h = int(g["Width"]), int(g["Height"])
            if w >= 600 and h >= 400:
                found.append((wid, int(g["Absolute upper-left X"]), int(g["Absolute upper-left Y"]), w, h))
        return found

    # The × sits in the title bar but not at one fixed distance from the right
    # edge: a link-card page measured 56px (live 2026-12-13), the ad page a
    # fresh login pushes measured 21px (live 2026-12-16 — the old single spot
    # missed it four times and the startup gave up). Every candidate stays
    # inside the title-bar band, so a miss can never land in the page.
    CLOSE_OFFSETS = (56, 21, 38)

    def close_browser(self) -> bool:
        """Close an in-app browser window by its own close button (top right,
        measured from a live frame). True when one was there. One that will
        not close raises: nothing else may be clicked while it covers the
        main window — every main-window coordinate lands inside the page."""
        wins = self.browser_windows()
        if not wins:
            return False
        self.snap_debug("browser-open")
        for _ in range(2):
            _wid, x, y, w, h = wins[0]
            for off in self.CLOSE_OFFSETS:
                self.click(x + w - off, y + 22, jitter=0)
                for _ in range(16):  # it takes a few seconds to go (live: 6s)
                    time.sleep(0.5)
                    wins = self.browser_windows()
                    if not wins:
                        return True
        raise OpenChatError("a browser window is in front and would not close")

    # ---- picture viewer --------------------------------------------------
    # live 2026-12-15: the chat picture viewer has no window class (empty
    # string) and is told by its name alone; its title-bar buttons are wider
    # than the in-app browser's (X at 29px from the right edge, 20px down).
    VIEWER_NAME = "Photos and Videos"
    PICTURE_MATCH_MIN = 0.72  # live: the right bubble scores 0.85, wrong ones 0.35-0.69
    PICTURE_SCALES = (1.0, 1.15, 1.35, 1.6, 1.9, 2.3, 2.8)  # bubble renders up to ~2.8x the stored thumb

    def viewer_windows(self) -> list[tuple[int, int, int, int, int]]:
        """The picture viewer's window: (id, x, y, w, h), like browser_windows."""
        try:
            ids = run(self.display, "xdotool", "search", "--onlyvisible", "--name", self.VIEWER_NAME).split()
        except subprocess.CalledProcessError:
            return []  # xdotool exits 1 when nothing matches
        found = []
        for wid in ids:
            g = dict(line.strip().split(":", 1) for line in run(self.display, "xwininfo", "-id", wid).splitlines()
                     if ":" in line)
            w, h = int(g["Width"]), int(g["Height"])
            if w >= 400 and h >= 300:
                found.append((wid, int(g["Absolute upper-left X"]), int(g["Absolute upper-left Y"]), w, h))
        return found

    def close_picture(self) -> bool:
        """Close a picture viewer window by its own close button. True when one
        was there; one that will not close raises, like close_browser: it
        covers the main window, so every later coordinate would land in it."""
        wins = self.viewer_windows()
        if not wins:
            return False
        self.snap_debug("viewer-open")
        for _ in range(2):
            _wid, x, y, w, h = wins[0]
            self.click(x + w - 29, y + 20, jitter=0)
            for _ in range(16):
                time.sleep(0.5)
                wins = self.viewer_windows()
                if not wins:
                    return True
        raise ActuatorError("a picture viewer is in front and would not close")

    def _picture_bubble(self, tpl0: np.ndarray, region: tuple[int, int, int, int]) -> tuple[int, int] | None:
        """Where the bubble showing `tpl0` (grayscale template) sits, by template
        matching over `region` at several scales. Only a strong match counts:
        below PICTURE_MATCH_MIN the bubble is simply not on screen, and clicking
        a weak match would open some other picture."""
        frame = np.asarray(self.snap().crop(region).convert("L"), dtype=np.float32)
        th, tw = tpl0.shape
        best = (0.0, None)
        for s in self.PICTURE_SCALES:
            w, h = int(tw * s), int(th * s)
            if w < 12 or h < 12 or w > frame.shape[1] or h > frame.shape[0]:
                continue
            tpl = cv2.resize(tpl0, (w, h), interpolation=cv2.INTER_AREA)
            _, score, _, loc = cv2.minMaxLoc(cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED))
            if score > best[0]:
                best = (score, (loc[0] + w // 2, loc[1] + h // 2))
        if best[0] < self.PICTURE_MATCH_MIN:
            return None
        return region[0] + best[1][0], region[1] + best[1][1]

    def fetch_picture(self, thumb_jpeg: bytes, ready, timeout: float = 20.0) -> bool:
        """Make WeChat download a picture's original by clicking its bubble.

        The original `<md5>.dat` is lazy: it lands only when the picture is
        opened (live 2026-12-15: 60s of waiting never delivered it; the dat and
        its HD variant appeared the second the bubble was clicked). The chat is
        climbed with the wheel looking for the bubble — the wheel needs no
        focus and cannot open anything — the bubble is clicked, the download is
        confirmed by `ready()` (a plain predicate on the message store), and
        whatever happens the viewer is closed and the chat scrolled back to the
        bottom. False when the bubble was not found or the original never
        landed; the caller falls back to answering from the thumbnail.

        The caller must have opened the target chat first: only the bubble
        match keeps the click on the right picture."""
        try:
            tpl0 = np.asarray(Image.open(io.BytesIO(thumb_jpeg)).convert("L"), dtype=np.float32)
        except Exception:
            return False
        if min(tpl0.shape) < 12:
            return False
        region = self.layout().messages
        cx, cy = (region[0] + region[2]) // 2, (region[1] + region[3]) // 2
        try:
            hit = None
            for _ in range(24):  # 3 notches a round: ~72 notches reached a 2h-old picture live
                hit = self._picture_bubble(tpl0, region)
                if hit:
                    break
                self.move(cx, cy)
                for _ in range(3):
                    run(self.display, "xdotool", "click", "4")  # wheel up
                    time.sleep(self.rng.uniform(0.06, 0.16))
                time.sleep(0.3)
            if hit is None:
                self.snap_debug("picture-bubble-miss")
                return False
            self._assert_safe_point(hit[0], hit[1], expect=region)
            self.click(*hit)
            for _ in range(12):  # the viewer shows within a second when the click landed
                time.sleep(0.5)
                if self.viewer_windows():
                    break
            else:
                self.snap_debug("picture-viewer-miss")
                return False
            deadline = time.time() + timeout
            while time.time() < deadline:
                if ready():
                    return True
                time.sleep(0.5)
            return False
        finally:
            self.close_picture()
            self.scroll_to_bottom()

    # ---- quoted-record files ---------------------------------------------
    # live 2026-12-16: a record's files are lazy like pictures — WeChat
    # downloads one only when its row in the record viewer is clicked (a
    # 10-day-old file still came down), landing as plain text under
    # msg/attach/<hash>/<month>/Rec/<hex>/F/0_0/<name>, NOT under msg/file.
    # Clicking the quote block (or the card) opens the record in a window of
    # its own titled 群聊的聊天记录; a record forwarded inside it opens another
    # one, stacked with a 21,21 offset; and handing a fetched file to the
    # desktop's file manager raises a window of ours to close behind us.
    RECORD_VIEWER_NAME = "群聊的聊天记录"

    def record_viewer_windows(self) -> list[tuple[int, int, int, int, int]]:
        """The forwarded-record viewer's windows: (id, x, y, w, h), like
        viewer_windows. Nested opens share the title, so this is a list."""
        try:
            ids = run(self.display, "xdotool", "search", "--onlyvisible", "--name", self.RECORD_VIEWER_NAME).split()
        except subprocess.CalledProcessError:
            return []  # xdotool exits 1 when nothing matches
        found = []
        for wid in ids:
            g = dict(line.strip().split(":", 1) for line in run(self.display, "xwininfo", "-id", wid).splitlines()
                     if ":" in line)
            w, h = int(g["Width"]), int(g["Height"])
            if w >= 400 and h >= 300:
                found.append((int(wid), int(g["Absolute upper-left X"]), int(g["Absolute upper-left Y"]), w, h))
        return found

    def close_record_viewers(self) -> None:
        """Close the record viewer's windows, top one first. WM_DELETE is the
        whole story when it works; a window that ignores it gets its close
        button clicked (the same X spot as the picture viewer's: 29px from the
        right edge, 20 down — measured live on both). Raises when one stays:
        it covers the main window, so every later coordinate would land in it."""
        for _ in range(3):
            wins = self.record_viewer_windows()
            if not wins:
                return
            for wid, *_ in wins:
                run(self.display, "xdotool", "windowclose", str(wid), check=False)
            for _ in range(16):
                time.sleep(0.5)
                if not self.record_viewer_windows():
                    return
            self.snap_debug("record-viewer-open")
            _wid, x, y, w, h = wins[-1]
            self.click(x + w - 29, y + 20, jitter=0)
            for _ in range(10):
                time.sleep(0.5)
                if not self.record_viewer_windows():
                    break
            else:
                raise ActuatorError("a record viewer is in front and would not close")

    def _all_window_ids(self) -> set[int]:
        try:
            return {int(w) for w in run(self.display, "xdotool", "search", "--onlyvisible", ".").split()}
        except subprocess.CalledProcessError:
            return set()

    def _close_new_windows(self, known: set[int]) -> None:
        """Close windows that appeared since `known` — the file manager WeChat
        raises when it hands a fetched file over (live 2026-12-16: it opened
        over the main window). A plain WM_DELETE; no keyboard is involved."""
        for wid in self._all_window_ids() - set(known):
            run(self.display, "xdotool", "windowclose", str(wid), check=False)

    def _click_record_row(self, name: str, landed, timeout: float) -> bool:
        """Click `name`'s row inside the record viewer, stepping into one
        nested forward when the record carries that instead of the files.
        True when the file landed."""
        for depth in range(2):
            wins = self.record_viewer_windows()
            if not wins:
                return False
            _wid, x, y, w, h = wins[-1]  # the topmost: the last opened
            body = (x + 8, y + 44, x + w - 8, y + h - 8)  # under the title bar
            lines = ocr.read(self.snap().crop(body))
            row = record_row_point(name, lines)
            if row:
                px, py = body[0] + row[0], body[1] + row[1]
                if not (body[0] <= px <= body[2] and body[1] <= py <= body[3]):
                    return False  # OCR drift; never click outside the viewer
                known = self._all_window_ids()
                self.click(px, py)
                deadline = time.time() + timeout
                try:
                    while time.time() < deadline:
                        if landed(name):
                            return True
                        time.sleep(0.5)
                    return False
                finally:
                    self._close_new_windows(known)
            if depth == 0:
                nested = record_quote_point(lines)  # a forward inside the record
                if nested:
                    nx, ny = body[0] + nested[0], body[1] + nested[1]
                    if not (body[0] <= nx <= body[2] and body[1] <= ny <= body[3]):
                        return False
                    self.click(nx, ny)
                    for _ in range(12):
                        time.sleep(0.5)
                        if len(self.record_viewer_windows()) > 1:
                            break
                    continue
            return False
        return False

    def fetch_file(self, names: list[str], landed, timeout: float = 20.0) -> list[str]:
        """Make WeChat fetch the files a quoted record carries, by opening the
        record and clicking the files' rows.

        The quote block (or the record card) is found by OCR over the scrolled
        chat — the wheel needs no focus and cannot open anything — and clicked;
        the record opens in a window of its own and each wanted file's row is
        clicked and confirmed by `landed(name)` (a predicate on disk). Whatever
        happens the windows are closed and the chat scrolled back to the
        bottom. Returns the names that landed.

        The caller must have opened the target chat first: the quote is found
        in the chat the ask was made in, and only the row match keeps the
        clicks on the wanted files."""
        got: list[str] = []
        try:
            region = self.layout().messages
            cx, cy = (region[0] + region[2]) // 2, (region[1] + region[3]) // 2
            opened = False
            for _ in range(8):  # the quote of a fresh ask is a few screens up at most
                point = record_quote_point(ocr.read(self.snap().crop(region)))
                if point:
                    # OCR speaks in cropped-image coordinates; clicks and the
                    # safety check speak in screen ones (fetch_picture adds the
                    # same offset). Getting this wrong once, the safety band
                    # caught it — a (203,76) that was really (203,191).
                    px, py = region[0] + point[0], region[1] + point[1]
                    try:
                        self._assert_safe_point(px, py, expect=region)
                    except ActuatorError:
                        # the line sits in the edge band: nudge the chat down a
                        # notch and find the line again where clicking is safe
                        self.move(cx, cy)
                        run(self.display, "xdotool", "click", "5")  # wheel down
                        time.sleep(0.4)
                        continue
                    self.click(px, py)
                    for _ in range(12):
                        time.sleep(0.5)
                        if self.record_viewer_windows():
                            opened = True
                            break
                    if opened:
                        break
                    # the line was plain text mentioning 聊天记录 — keep climbing
                self.move(cx, cy)
                for _ in range(3):
                    run(self.display, "xdotool", "click", "4")  # wheel up
                    time.sleep(self.rng.uniform(0.06, 0.16))
                time.sleep(0.3)
            if not opened:
                self.snap_debug("record-quote-miss")
                return []
            for name in names:
                if self._click_record_row(name, landed, timeout):
                    got.append(name)
            return got
        finally:
            self.close_record_viewers()
            self.scroll_to_bottom()

    def _cancel_logout_dialog(self) -> bool:
        """If a logout/system confirm dialog is on screen, click its Cancel button.
        Returns True when a dialog was found (caller should treat the action as failed).
        Matches on the joined screen text too: OCR splits 'logging out. Log out?' across
        lines and misreads 'out?' so single-line matching alone missed it."""
        frame = self.snap()
        lines = ocr.read(frame)
        joined = " ".join(l.text for l in lines).lower()
        logout_words = ("log out", "logging out", "退出微信", "登出", "退出账号")
        if not any(w in joined for w in logout_words):
            return False
        self.snap_debug("logout-dialog")
        cancel = max(
            (l for l in lines if "cancel" in l.text.lower() or l.text.strip() == "取消"),
            key=lambda l: l.cy, default=None,
        )
        if cancel:
            self.click(int(cancel.cx), int(cancel.cy), jitter=4)
            time.sleep(0.8)
        return True

    # ---- low level -------------------------------------------------------
    def _pointer(self) -> tuple[int, int]:
        out = run(self.display, "xdotool", "getmouselocation", "--shell")
        v = dict(l.split("=") for l in out.splitlines() if "=" in l)
        return int(v["X"]), int(v["Y"])

    def move(self, x: int, y: int) -> None:
        """Cubic-bezier path with a little overshoot and uneven pacing."""
        sx, sy = self._pointer()
        dx, dy = x - sx, y - sy
        dist = max(1.0, (dx * dx + dy * dy) ** 0.5)
        steps = int(min(28, max(8, dist / 18)))
        c1 = (sx + dx * 0.25 + self.rng.uniform(-40, 40), sy + dy * 0.1 + self.rng.uniform(-40, 40))
        c2 = (sx + dx * 0.75 + self.rng.uniform(-30, 30), sy + dy * 0.9 + self.rng.uniform(-30, 30))
        cmd: list[str] = ["xdotool"]
        for i in range(1, steps + 1):
            t = i / steps
            bx = (1 - t) ** 3 * sx + 3 * (1 - t) ** 2 * t * c1[0] + 3 * (1 - t) * t**2 * c2[0] + t**3 * x
            by = (1 - t) ** 3 * sy + 3 * (1 - t) ** 2 * t * c1[1] + 3 * (1 - t) * t**2 * c2[1] + t**3 * y
            cmd += ["mousemove", str(int(bx)), str(int(by)), "sleep", f"{self.rng.uniform(0.006, 0.022):.3f}"]
        run(self.display, *cmd)

    def click(self, x: int, y: int, jitter: int = 3) -> None:
        self.move(x + self.rng.randint(-jitter, jitter), y + self.rng.randint(-jitter, jitter))
        time.sleep(self.rng.uniform(0.08, 0.28))
        run(self.display, "xdotool", "click", "1")
        time.sleep(self.rng.uniform(0.15, 0.4))

    def press(self, x: int, y: int, jitter: int = 3) -> None:
        """Move like a person and hold button 1 down (for hold-to-talk).
        release() must follow — also on failure paths."""
        self.move(x + self.rng.randint(-jitter, jitter), y + self.rng.randint(-jitter, jitter))
        time.sleep(self.rng.uniform(0.15, 0.35))
        run(self.display, "xdotool", "mousedown", "1")

    def release(self) -> None:
        run(self.display, "xdotool", "mouseup", "1")
        time.sleep(self.rng.uniform(0.1, 0.25))

    def key(self, *keys: str) -> None:
        run(self.display, "xdotool", "key", *keys)
        time.sleep(self.rng.uniform(0.08, 0.2))

    def set_clipboard(self, text: str) -> None:
        # xclip forks and keeps its stdio open to serve the selection; never capture it.
        proc = subprocess.Popen(
            ["xclip", "-selection", "clipboard"], env=xenv(self.display),
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        proc.stdin.write(text.encode("utf-8"))
        proc.stdin.close()
        time.sleep(0.15)

    def get_clipboard(self) -> str:
        out = subprocess.run(
            ["xclip", "-selection", "clipboard", "-o"], env=xenv(self.display),
            capture_output=True, timeout=5,
        )
        return out.stdout.decode("utf-8", "ignore")

    def paste(self, text: str) -> None:
        self.set_clipboard(text)
        self.key("ctrl+v")

    def copy_bubble(self, box: tuple[int, int, int, int]) -> str | None:
        """Right-click a message bubble (box is relative to the history region) and use
        the context menu's Copy to get its exact text. None if anything looks off."""
        lay = self.layout()
        reg = lay.messages
        x = reg[0] + (box[0] + box[2]) // 2
        y = reg[1] + (box[1] + box[3]) // 2
        sentinel = f"\u2063xiaozhi-sentinel-{self.rng.random()}"
        self.set_clipboard(sentinel)
        self.move(x, y)
        time.sleep(self.rng.uniform(0.15, 0.4))
        run(self.display, "xdotool", "click", "3")
        time.sleep(0.9)
        win = lay.win
        region = (max(win.x, x - 120), max(win.y, y - 380), min(win.x1, x + 330), min(win.y1, y + 380))
        lines = ocr.read(self.snap().crop(region))
        hit = next((ln for ln in lines if "".join(ln.text.split()).lower() in ("copy", "复制")), None)
        if hit is None:
            # No menu (right-click missed the bubble) or OCR could not read it. Keep the
            # frame for post-mortem, then leave a clean window state behind.
            self.snap_debug("no-copy-menu")
            self.click(*lay.input_box)  # close stray menu; NEVER Escape (it raises the logout dialog)
            time.sleep(0.5)
            return None
        x, y = region[0] + int(hit.cx), region[1] + int(hit.cy)
        self._assert_safe_point(x, y, expect=region)
        self.click(x, y, jitter=2)
        time.sleep(0.5)
        text = self.get_clipboard()
        return None if text == sentinel or not text.strip() else text

    def revoke_bubble(self, box: tuple[int, int, int, int]) -> bool:
        """Right-click one of OUR message bubbles and pick 撤回 from the
        context menu — the post-send safety net (user directive 2026-12-14
        evening: a line that should not have gone out is recalled within a
        minute, well inside WeChat's two-minute window). The caller has
        matched the bubble to text it knows it sent; a bubble without the
        revoke item (someone else's) or a menu OCR miss is a clean False."""
        lay = self.layout()
        reg = lay.messages
        x = reg[0] + (box[0] + box[2]) // 2
        y = reg[1] + (box[1] + box[3]) // 2
        self.move(x, y)
        time.sleep(self.rng.uniform(0.15, 0.4))
        run(self.display, "xdotool", "click", "3")
        time.sleep(0.9)
        # The context menu is a popup that may hang past the window's own
        # frame (seen live: Recall sat ~46px below win.y1), so the search band
        # clamps to the screen (snap bounds), not the window.
        shot = self.snap()
        region = (max(0, x - 160), max(0, y - 400),
                  min(shot.width, x + 360), min(shot.height, y + 420))
        hit = next((ln for ln in ocr.read(shot.crop(region))
                    if "".join(ln.text.split()).lower() in ("撤回", "revoke", "recall")), None)
        if hit is None:
            # Not our bubble (no revoke item on it), the menu missed, or OCR
            # could not read it. Keep the frame for post-mortem, then leave a
            # clean window state behind.
            self.snap_debug("no-revoke-menu")
            self.click(*lay.input_box)  # close stray menu; NEVER Escape (logout dialog)
            time.sleep(0.5)
            return False
        mx, my = region[0] + int(hit.cx), region[1] + int(hit.cy)
        self._assert_safe_point(mx, my, expect=region, popup=True)
        self.click(mx, my, jitter=2)
        time.sleep(1.0)
        # "你撤回了一条消息" (en UI: "You recalled a message.") in the history
        # is the receipt; OCR can miss it on a busy chat, so an unconfirmed
        # click is logged, not retried blind.
        got = ocr.read(self.snap().crop(lay.messages))
        ok = any("撤回" in ln.text or "recall" in ln.text.lower() for ln in got)
        if not ok:
            self.snap_debug("revoke-unconfirmed")
        return ok

    def pat_member(self, who: str, max_pages: int = 10) -> bool:
        """Pat `who` (a member's display name) in the OPEN chat: right-click
        their newest avatar and pick 拍一拍/Tickle from the context menu — the
        verified 4.x desktop path (live 2026-12-16 17:5x in '测试': a double-
        click on the avatar does nothing; the menu carries the item, two
        entries only). A member who has not spoken in the current view is
        hunted by wheeling up through history, half a screen a page, capped —
        the roster panel, the profile card, its '…' menu and the avatar big
        view were all tried live 2026-12-16 and carry NO pat entry on 4.x
        desktop, so old messages are the only other place the avatar lives.
        Whatever happens the chat is wheeled back to the bottom. Returns
        False on any miss; the caller says so plainly instead of pretending."""
        lay = self.layout()
        reg = lay.messages
        cx, cy = (reg[0] + reg[2]) // 2, (reg[1] + reg[3]) // 2
        # The member's small grey nick sits right of the avatar column on
        # their rows; their newest one is the lowest. The nick column band
        # (just past the avatars) plus dropping pat tip lines keep two
        # impostors from winning: a bubble that mentions the same name, and
        # "我拍了拍 "X"" — the tip quotes the very name we look for, sits
        # lower still, and cost the first live try a right-click into it.
        # lines are in-region coordinates (the crop starts at reg): the nick
        # column sits 55-130px into the region, ruling out centred tip rows
        band = lambda l: 55 <= l.x0 <= 130

        def scan() -> tuple[ocr.Line | None, list[ocr.Line], frozenset]:
            """One page read: the member's lowest nick row, the tip lines,
            and every text on the page (for the top-of-history check)."""
            lines = ocr.read(self.snap().crop(reg))
            tips = [l for l in lines if "拍了拍" in l.text]
            plain = [l for l in lines if "拍了拍" not in l.text]
            # OCR misreads a glyph now and then (live: 溯 read as 潮, sinking
            # the whole hunt), so compare the stripped texts and accept a
            # one-glyph slip: ~0.75 for a 4-char name, while an unrelated
            # member sits ≤0.5 and a 3-char name's slip stays below the bar.
            # The nick is short — a length cap keeps bubble text that merely
            # quotes the name ("你能不能拍一拍老王" also starts in the band)
            # from outranking the nick row itself.
            want = ocr.norm(who)

            def hit(l: ocr.Line) -> bool:
                got = ocr.norm(l.text)
                return len(got) <= len(want) + 4 and (
                    want in got or ocr.similarity(want, got) >= 0.75)

            row = max((l for l in plain if band(l) and hit(l)),
                      key=lambda l: l.y0, default=None)
            return row, tips, frozenset(l.text for l in lines)

        # the caller arrives with the chat at the bottom (open_chat lands
        # there): today's tip lines and their lowest seat tell a fresh pat
        # from an old one at the receipt
        row, tips, seen = scan()
        tip_texts = {l.text for l in tips}
        tip_bottom = max((l.y0 for l in tips), default=-1)
        try:
            for page in range(max_pages):
                if row is not None:
                    break
                # climb half a screen — the overlap keeps short rows from
                # slipping past between pages; the wheel needs no focus and
                # cannot open anything (the same climb fetch_file uses)
                self.move(cx, cy)
                for _ in range(3):
                    run(self.display, "xdotool", "click", "4")  # wheel up
                    time.sleep(self.rng.uniform(0.06, 0.16))
                time.sleep(0.35)
                row, _, now = scan()
                if row is not None:
                    break
                if now == seen:  # the page did not move: top of the history
                    break
                seen = now
            if row is None:
                self.snap_debug("pat-target-not-found")
                return False
            x = reg[0] + 36  # the avatar column's centre (514-552 live)
            y = reg[1] + int(row.cy)
            # Narrow band, avatar column only, inside the messages region: a pat
            # click must never land anywhere but that avatar.
            if not (reg[0] + 18 <= x <= reg[0] + 55 and reg[1] + 10 <= y <= reg[3] - 10):
                raise ActuatorError(f"unsafe pat click refused at ({x},{y})")
            self.move(x, y)
            time.sleep(self.rng.uniform(0.15, 0.4))
            run(self.display, "xdotool", "click", "3")
            time.sleep(0.9)
            shot = self.snap()
            region = (max(0, x - 60), max(0, y - 40),
                      min(shot.width, x + 260), min(shot.height, y + 200))
            hit = next((ln for ln in ocr.read(shot.crop(region))
                        if "".join(ln.text.split()).lower() in ("tickle", "拍一拍", "拍拍")), None)
            if hit is None:
                # Menu did not open (the avatar moved?), or OCR could not read it.
                # Keep the frame for post-mortem, then leave a clean window state.
                self.snap_debug("no-tickle-menu")
                self.click(*lay.input_box)  # close stray menu; NEVER Escape (logout dialog)
                time.sleep(0.5)
                return False
            mx, my = region[0] + int(hit.cx), region[1] + int(hit.cy)
            self._assert_safe_point(mx, my, expect=region, popup=True)
            self.click(mx, my, jitter=2)
            time.sleep(1.2)
            # "…拍了拍 …" in the history is the receipt; an unconfirmed click is
            # logged, not retried blind. Mid-history the tip lands at the
            # bottom, out of sight — wheel down before reading. A tip counts
            # as fresh only when its text is new or it sits lower than every
            # entry-time tip: an old tip must not answer for a missed click.
            self.scroll_to_bottom()
            _, tips2, _ = scan()
            ok = any(t.text not in tip_texts or t.y0 > tip_bottom for t in tips2)
            if not ok:
                self.snap_debug("pat-unconfirmed")
            return ok
        finally:
            # never leave the chat parked mid-history: the next OCR pass
            # would read the wrong rows (the scrolled-OCR dirty-data lesson)
            self.scroll_to_bottom()

    # ---- chat level --------------------------------------------------------
    def header_text(self) -> str:
        box = self.layout().header
        return " ".join(l.text for l in ocr.read(self.snap().crop(box)))

    def open_chat(self, name: str) -> None:
        # Fast path first: the target group is almost always a recent chat —
        # click its row in the sidebar list directly (user-directed 2026-12-12:
        # "是群卡片啊，为什么非的search呢"). No search panel involved, so there
        # is nothing to misread and no official-account rows anywhere near.
        # A browser window covers the main window after a miss (live
        # 2026-12-13 18:22): every click meant for a chat landed inside the
        # page. It goes first, before anything is read or clicked.
        self.close_browser()
        if ocr.similarity(name, self.header_text()) < 0.6 and self._click_list_row(name):
            return
        for attempt in range(2):
            lay = self.layout()
            if ocr.similarity(name, self.header_text()) >= 0.6:
                return
            self.click(*lay.search_box)
            self.key("ctrl+a")
            self.paste(name)
            time.sleep(1.6)
            box = lay.search_results
            lines = ocr.read(self.snap().crop(box))
            lines = self._real_hits(lines, name)

            def hit_score(l: ocr.Line) -> float:
                # a row that fully contains the searched name (OCR may merge
                # the avatar/icon text into it) is the target, period.
                return 1.0 if ocr.norm(name) in ocr.norm(l.text) else ocr.similarity(name, l.text)

            # Two-tier pick: prefer the group CARD (exact hit directly under
            # the search box — _real_hits returns those first), fall back to a
            # strong row inside the chats/contacts sections. The 0.8 floor
            # everywhere is the article guard: a loose 0.5 let an
            # official-account article row win when the chats section had not
            # rendered yet (live 2026-12-12 20:39 — WeChat kept opening
            # articles). A miss is safe: the reply job retries next round.
            exact = [l for l in lines if hit_score(l) >= 0.85]
            pool = exact or [l for l in lines if hit_score(l) >= 0.8]
            best = max(pool, key=hit_score, default=None)
            if not best:
                self.snap_debug("search-miss")  # post-mortem: what the OCR actually saw
                self.click(*lay.input_box)  # close the search panel; Escape would raise the logout dialog
                raise OpenChatError(f"chat {name!r} not found in search results")
            self.click(box[0] + int(best.cx), box[1] + int(best.cy))
            time.sleep(1.2)
            if self.browser_windows():
                # The row was a web suggestion, not a chat: it opened the
                # in-app browser. No click follows inside the page (the
                # input-box coordinates hit a result there, live 18:22:23),
                # and a retry would pick the same row again.
                self.snap_debug("search-opened-browser")
                self.close_browser()
                raise OpenChatError(f"search result for {name!r} opened a web page, not a chat",
                                    hopeless=True)
            # Clicking a result can leave search mode open with the chat only
            # PREVIEWED in the right pane (observed live 13:38: header kept the
            # preview title and the check failed although the right row was
            # clicked). Clicking the input box commits the navigation and closes
            # the overlay; a plain click there can never open anything.
            self.click(*lay.input_box)
            time.sleep(0.6)
            if ocr.similarity(name, self.header_text()) >= 0.5:
                return
            if attempt == 0:
                self.snap_debug("search-open-miss")
            if attempt:
                raise OpenChatError(f"opened chat does not look like {name!r}")
            self.click(*lay.input_box)  # reset before the retry

    def _click_list_row(self, name: str) -> bool:
        """Click the group's row straight in the sidebar chat list. Only a
        high-confidence name row qualifies (>=0.85 or containing the name):
        timestamp and last-message rows never reach that against a group
        name. Returns True when the header confirms the right chat opened."""
        box = self.layout().chat_list
        frame = self.snap()
        lines = ocr.read(frame.crop(box))

        def score(l: ocr.Line) -> float:
            return 1.0 if ocr.norm(name) in ocr.norm(l.text) else ocr.similarity(name, l.text)

        cands = [l for l in lines if score(l) >= 0.85]
        best = max(cands, key=score, default=None)
        if best is None:
            self.keep("list-row-none", frame)  # what the list looked like before any click
            return False
        self.click(box[0] + int(best.cx), box[1] + int(best.cy))
        time.sleep(1.0)
        # commit the navigation (same preview quirk as search results)
        self.click(*self.layout().input_box)
        time.sleep(0.6)
        ok = ocr.similarity(name, self.header_text()) >= 0.5
        if not ok:
            self.snap_debug("list-row-miss")
            self.keep("list-row-clicked", frame)  # the row that was clicked
        return ok

    # Conversation sections ONLY. chat-history rows are link-share messages whose
    # titles contain the query — clicking them opened articles outside the chat
    # (live 2026-12-12 20:39 and 2026-12-13 11:38: "search以后总是去点非对话列表").
    # "functions" holds 朋友圈/article entries with the same failure mode.
    _REAL = ("groupchats", "chats", "contacts", "群聊", "聊天", "联系人")
    _OTHER_EXACT = ("more", "更多", "搜一搜", "网络搜索", "officialaccounts", "公众号",
                    "公众号文章", "miniprograms", "小程序", "朋友圈", "视频号", "直播",
                    # demoted from _REAL: their rows must switch mode OFF explicitly,
                    # otherwise they inherit the previous section's mode and leak in
                    "chathistory", "聊天记录", "functions", "功能")
    _OTHER_PREFIX = ("internetsearch", "searchweixin", "搜索网络", "网络搜索", "article",
                     "officialaccount")

    @classmethod
    def _real_hits(cls, lines: list[ocr.Line], name: str = "") -> list[ocr.Line]:
        """Keep only rows under a real section header, plus an exact local match
        before any header; web-search/ID-search sections are skipped because
        their rows merely echo the query and open a browser window.

        The pre-header block holds the best local match (chat/contact) first,
        then web suggestions. Suggestions are excluded by requiring >= 0.85
        similarity to the searched name: icon glyphs OCR'd into the text
        ('Q测试') and longer suggestion strings both fall below it. Without
        this, non-group chats (File Transfer) that never get a section header
        are unfindable."""
        kept: list[ocr.Line] = []
        pre: list[ocr.Line] = []  # exact matches above every header = group cards
        mode = None  # None until the first header
        for ln in sorted(lines, key=lambda l: l.cy):
            t = "".join(ln.text.split()).lower()
            if t in cls._REAL:
                mode = True
                continue
            if t in cls._OTHER_EXACT or t.startswith(cls._OTHER_PREFIX):
                mode = False
                continue
            if mode:
                kept.append(ln)
            elif mode is None and name and not pre and (ocr.norm(name) in ocr.norm(ln.text)
                                                        or ocr.similarity(name, ln.text) >= 0.85):
                # exact local match: the row directly under the search box is
                # the group CARD — the user-confirmed click target. It is safe
                # because web suggestions never equal the searched name.
                # Substring counts too: OCR often merges the row with the
                # avatar text ('原创Ai树屋考拉的Ai树屋2025年1月22' for the
                # group 考拉的Ai树屋 — live 2026-12-12), which drags overall
                # similarity far below 0.85 although the name is fully there.
                # Only the one row above every header, and only the topmost
                # match: rows under another header (Internet search results,
                # Chat History) contain the name too, and the first of them —
                # the suggestion 'Q测试' — was clicked and opened the web
                # search in the in-app browser (live 2026-12-13 18:22).
                pre.append(ln)
        # cards first so downstream pickers prefer them over list rows
        return pre + kept

    def _input_changed(self, before: Image.Image) -> bool:
        """True when the input box changed substantially since `before` — i.e. the pasted
        text actually landed there and was not swallowed by a dialog that stole focus.
        Compared against a frame taken *after* the clearing keys, so cursor blink and
        focus highlight do not count; real text is thousands of pixels."""
        box = self.layout().input_region
        a = np.asarray(before.crop(box), dtype=np.int16)
        b = np.asarray(self.snap().crop(box), dtype=np.int16)
        changed = np.abs(a - b).sum(axis=2) > 36
        return int(changed.sum()) > 800

    def _assert_safe_point(self, x: int, y: int, expect: tuple[int, int, int, int] | None = None,
                          popup: bool = False) -> None:
        """Refuse clicks that would land near window chrome (close button, edges) or outside
        the region the caller expects. Raises instead of clicking somewhere unknown.
        `popup=True` is for context-menu items: those are separate surfaces that may
        legitimately hang past the window frame (seen live 2026-12-14: WeChat's
        Recall sat below win.y1), so the edge margin is waived — the caller's
        `expect` band (where the menu was OCR-read) is still enforced."""
        if not popup:
            win = self.layout().win
            margin = 24
            if x < win.x + margin or x > win.x1 - margin or y < win.y + margin or y > win.y + win.h - margin:
                raise ActuatorError(f"unsafe click refused at ({x},{y}): near window edge")
        if expect and not (expect[0] <= x <= expect[2] and expect[1] <= y <= expect[3]):
            raise ActuatorError(f"unsafe click refused at ({x},{y}): outside expected area {expect}")

    def _insert_real_mention(self, mention: str) -> bool:
        """Build a REAL @mention (blue, notifies the person): type '@', let the
        member popup open, filter by the name, click the matching row — all
        point-and-paste, no keyboard navigation in menus. Verified live
        2026-12-12: input shows the '@nick' with WeChat-blue pixels. Returns False
        (with the draft cleared) on any hiccup; caller falls back to plain
        text, which still reads fine — it just doesn't notify."""
        lay = self.layout()
        self.paste("@")
        time.sleep(1.0)  # member popup
        self.paste(mention)
        time.sleep(1.2)  # filter
        win = lay.win
        region = (win.x + 316, win.y + 300, win.x1 - 10, win.y + 525)
        lines = ocr.read(self.snap().crop(region))
        cands = [l for l in lines if ocr.norm(mention) in ocr.norm(l.text)
                 or ocr.similarity(mention, l.text) >= 0.85]
        best = max(cands, key=lambda l: ocr.similarity(mention, l.text), default=None)
        if best is None:
            self.snap_debug("mention-popup-miss")
            # The popup keeps focus while open (keystrokes go to its filter,
            # not the input box) and would swallow the fallback paste — seen
            # live 2026-12-12 as 3x3 "paste did not land" for one reply.
            # Clicking the input box closes it and refocuses; never Escape
            # (bare Escape triggers the logout dialog).
            self.click(*lay.input_box, jitter=6)
            time.sleep(0.4)
            self.key("ctrl+a", "BackSpace")
            return False
        x, y = region[0] + int(best.cx), region[1] + int(best.cy)
        self._assert_safe_point(x, y, expect=region)
        self.click(x, y)
        time.sleep(0.8)
        # The click must actually dismiss the popup: the popup owns focus and
        # swallows every later paste (3x3 "did not land" live 2026-12-13 11:42 —
        # new members had shifted the popup, the row click missed silently and
        # `return True` here doomed all nine paste attempts). Verify, else fall
        # back to plain text.
        still = ocr.read(self.snap().crop(region))
        if any(ocr.norm(mention) in ocr.norm(l.text) for l in still):
            self.snap_debug("mention-popup-stuck")
            self.click(*lay.input_box, jitter=6)
            time.sleep(0.4)
            self.key("ctrl+a", "BackSpace")
            return False
        return True

    def send_text(self, text: str, mention: str | None = None) -> bool:
        """Send `text` into the open chat. A mention is inserted as a REAL
        @-mention via the member popup (blue highlight, notifies the person);
        if the popup path hiccups, fall back to pasting plain text. Verifies
        the paste landed in the input box before pressing Return, and refuses
        to key Escape while a logout dialog is up (Escape may trigger its
        default OK button)."""
        lay = self.layout()
        body = text
        if mention:
            # The LLM sometimes prefixes its own '@name ' (it imitates the
            # chat history) and pasting both rendered a double '@name @name'
            # live 2026-12-12. Strip a leading self-mention, keep ours.
            stripped = text.lstrip()
            self_tag = f"@{mention}"
            if stripped.startswith(self_tag):
                body = stripped[len(self_tag):].lstrip(" ,，、!！")
            plain = f"@{mention} {body}"
        else:
            plain = text
        if self._cancel_logout_dialog():
            raise ActuatorError("logout dialog before send; cancelled it")
        # Two pastes, not three: when the first lands nowhere (focus held by a
        # popup, wrong view) the second one almost always does the same, and a
        # third is pure churn — with the caller's own retry that was nine
        # failed pastes for one reply (live 2026-12-13 11:41).
        for attempt in range(2):
            if attempt:
                time.sleep(1.0)  # let a stale window state settle before retrying
            self.click(*lay.input_box, jitter=20)
            time.sleep(self.rng.uniform(0.2, 0.5))  # let the focus land before keying
            self.key("ctrl+a", "BackSpace")  # drop any leftover draft so it can never leak into a reply
            before = self.snap()
            payload = plain
            if mention and self._insert_real_mention(mention):
                payload = body  # the highlighted @mention is already in the box
            else:
                mention = None  # popup missed once: fall back to plain text
                # for every remaining attempt instead of reopening the popup
            self.paste(payload)
            time.sleep(self.rng.uniform(0.4, 1.1))
            if self._input_changed(before):
                break
            log.warning("paste attempt %d did not land in the input box", attempt + 1)
            if self._cancel_logout_dialog():
                raise ActuatorError("logout dialog during paste; cancelled it")
        else:
            self.snap_debug("paste-failed")
            raise ActuatorError("input box stayed empty after paste (focus lost?)")
        self.snap_debug("before-send")
        self.key("Return")
        time.sleep(1.0)
        if self._cancel_logout_dialog():
            raise ActuatorError("logout dialog appeared after send; cancelled it")
        return True

    def send_picture(self, path: str) -> None:
        """Send one of the bot's own pictures into the open chat. The path is
        gated to the bot's own work area (BOT_HOME/tmp,
        where watch stills and cover artifacts land): the send limb must
        never become a way to push an arbitrary disk file into a group
        (user call 2026-12-17: 发图可以，权限不能大). A name outside the gate,
        or a file that is not there, is refused before anything is clicked."""
        from .config import BOT_HOME
        try:
            p = Path(path).resolve()
        except OSError as e:
            raise ActuatorError(f"bad picture path: {path}") from e
        gate = str((BOT_HOME / "tmp").resolve()) + "/"
        if not str(p).startswith(gate):
            raise ActuatorError("refusing to send a file outside the bot's own work area")
        if not p.is_file():
            raise ActuatorError("picture does not exist")
        self.send_file(str(p))

    def send_file(self, path: str, confirm_enter: bool = True) -> None:
        lay = self.layout()
        before = self.snap()
        self.click(*lay.file_button)
        deadline = time.time() + 6
        while time.time() < deadline:
            time.sleep(0.4)
            now = np.asarray(self.snap(), dtype=np.int16)
            if (np.abs(np.asarray(before, dtype=np.int16) - now).sum(axis=2) > 36).mean() > 0.03:
                break
        else:
            raise ActuatorError("file dialog did not open")
        time.sleep(0.6)
        self.paste(path)
        time.sleep(0.4)
        self.key("Return")
        time.sleep(1.5)
        if confirm_enter:
            self.click(*lay.input_box, jitter=20)
            self.key("Return")
            time.sleep(1.0)

    def scroll_to_bottom(self, notches: int = 6) -> None:
        """Wheel-scroll the chat to the bottom. The wheel needs no focus and no click,
        so unlike pill-clicking it can never open a name card or a menu, and it does
        not care what text the unread pill shows (which varies between WeChat builds).
        When the view is already at the bottom the extra notches are no-ops."""
        lay = self.layout()
        cx = (lay.messages[0] + lay.messages[2]) // 2
        cy = (lay.messages[1] + lay.messages[3]) // 2
        self.move(cx, cy)
        time.sleep(self.rng.uniform(0.1, 0.25))
        for _ in range(notches):
            run(self.display, "xdotool", "click", "5")
            time.sleep(self.rng.uniform(0.06, 0.16))

    def dismiss(self) -> None:
        """Close stray overlays by focusing the input box. We never send Escape:
        on this tray-less display WeChat treats an unconsumed Escape as an exit
        request and raises the logout confirm dialog (verified, 100% repro)."""
        self.click(*self.layout().input_box)
