"""open_chat against the in-app browser: a window of its own (class
WeChatAppEx) laid over the main window. It appeared when a search row was a
web suggestion and not a chat (live 2026-12-13 18:22); every click meant for
the chat then landed inside the page."""

import random
import types

import pytest
from PIL import Image

from xiaozhi import actuator as actmod
from xiaozhi import ocr
from xiaozhi.actuator import Actuator, OpenChatError
from xiaozhi.layout import Layout
from xiaozhi.screen import Rect

BROWSER = ("0x800020", 179, 49, 922, 702)  # as the window tree had it live
SUGGESTION = ocr.Line(0, 43, 100, 59, "Q测试", 0.9)  # relative to the search box
GROUP = ocr.Line(0, 268, 100, 284, "测试", 0.9)


def _act(monkeypatch, tmp_path, *, hits, browser_at_start=False, close_off=56):
    """An actuator on a fake main window: the search panel shows `hits`; the
    row the old code clicked ('Q测试') opens the browser, the group row opens
    the chat. The browser's × sits `close_off` px from its right edge (the
    layouts seen live differ: 56 and 21). Returns (actuator, state, clicks)."""
    act = Actuator.__new__(Actuator)
    act.display = ":99"
    act.rng = random.Random(0)
    act.DEBUG_DIR = str(tmp_path)
    act.layout = lambda refresh=False: Layout(Rect(181, 67, 917, 667))
    state = types.SimpleNamespace(chat="AI茶话会(186)", panel=False, browser=browser_at_start)
    clicks = []

    def click(x, y, jitter=3):
        clicks.append((x, y, state.browser))
        if state.browser:
            _wid, bx, by, bw, bh = BROWSER
            # title-bar band only: a click anywhere else would be inside the page
            assert by + 10 <= y <= by + 30 and bx + bw - 70 <= x <= bx + bw - 5, "a click inside the page"
            if (x, y) == (bx + bw - close_off, by + 22):
                state.browser = False
            return
        box = act.layout().search_results
        if state.panel and box[1] < y < box[3] and box[0] < x < box[2]:
            for line in hits:
                if abs(box[1] + line.cy - y) <= 10:
                    if "Q" in line.text:
                        state.browser = True
                    else:
                        state.panel, state.chat = False, "测试(5)"
        elif state.panel and (x, y) == act.layout().input_box:
            state.panel = False  # closes the panel, as a click there does live

    act.click = click
    act.key = lambda *keys: None
    act.paste = lambda text: None
    act.snap = lambda: Image.new("RGB", (8, 8))
    act.header_text = lambda: state.chat
    act._click_list_row = lambda name: False
    act.browser_windows = lambda: [BROWSER] if state.browser else []
    monkeypatch.setattr(actmod.ocr, "read",
                        lambda frame: list(hits) if state.panel else [])

    def search_box():
        state.panel = True
        return Layout(Rect(181, 67, 917, 667)).search_box
    act.layout = lambda refresh=False: types.SimpleNamespace(
        search_box=search_box(), search_results=Layout(Rect(181, 67, 917, 667)).search_results,
        input_box=Layout(Rect(181, 67, 917, 667)).input_box)
    monkeypatch.setattr(actmod.time, "sleep", lambda s: None)
    return act, state, clicks


def test_a_search_row_that_opens_the_browser_is_closed_and_the_try_ends_there(monkeypatch, tmp_path):
    act, state, clicks = _act(monkeypatch, tmp_path, hits=[SUGGESTION, GROUP])
    with pytest.raises(OpenChatError, match="opened a web page") as caught:
        act.open_chat("测试")
    assert caught.value.hopeless and not state.browser
    # the row, then the browser's own close button and nothing else
    assert [(x, y) for x, y, _ in clicks[1:]] == [
        (act.layout().search_results[0] + int(SUGGESTION.cx), act.layout().search_results[1] + int(SUGGESTION.cy)),
        (BROWSER[1] + BROWSER[3] - 56, BROWSER[2] + 22)]
    # both moments are kept: what the page showed, and the panel that led there
    assert {p.name for p in tmp_path.iterdir()} >= {"search-opened-browser.png", "browser-open.png"}


def test_a_browser_left_in_front_is_closed_before_anything_is_read_or_clicked(monkeypatch, tmp_path):
    act, state, clicks = _act(monkeypatch, tmp_path, hits=[GROUP], browser_at_start=True)
    act.open_chat("测试")
    assert state.chat == "测试(5)" and not state.browser
    assert clicks[0][:2] == (BROWSER[1] + BROWSER[3] - 56, BROWSER[2] + 22) and clicks[0][2]  # while it was there
    assert (tmp_path / "browser-open.png").exists()


def test_a_browser_that_will_not_close_stops_the_open_before_any_other_click(monkeypatch, tmp_path):
    act, state, clicks = _act(monkeypatch, tmp_path, hits=[GROUP], browser_at_start=True)
    real_click = act.click
    act.click = lambda x, y, jitter=3: clicks.append((x, y, True))  # it just stays
    with pytest.raises(OpenChatError, match="would not close"):
        act.open_chat("测试")
    # every known × spot pressed, twice over, then given up — and nothing else
    assert len(clicks) == 2 * len(Actuator.CLOSE_OFFSETS) and state.browser and real_click


def test_the_ad_pages_x_further_right_is_found_after_the_first_spot_misses(monkeypatch, tmp_path):
    # live 2026-12-16: a pushed ad page has its × 21px from the right edge;
    # the 2026-12-13 spot (56px) missed it and the startup gave up
    act, state, clicks = _act(monkeypatch, tmp_path, hits=[GROUP], browser_at_start=True, close_off=21)
    act.open_chat("测试")
    assert state.chat == "测试(5)" and not state.browser
    x_spots = [x for x, _y, _b in clicks[:2]]
    assert x_spots == [BROWSER[1] + BROWSER[3] - 56, BROWSER[1] + BROWSER[3] - 21]


def test_debug_frames_turn_over_in_four_numbered_slots(tmp_path):
    act = Actuator.__new__(Actuator)
    act.DEBUG_DIR = str(tmp_path)
    frame = Image.new("RGB", (4, 4))
    for _ in range(6):
        act.keep("list-row-miss", frame)
    assert {p.name for p in tmp_path.iterdir()} == {"list-row-miss.png"} | {f"list-row-miss-{i}.png" for i in range(1, 5)}
