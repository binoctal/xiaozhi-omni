"""No test reaches NetEase: a catalog is only ever a stand-in. A test of the
NetEase lookup itself replaces `cover.netease_lookup` with its own."""
import pytest

from xiaozhi import cover


@pytest.fixture(autouse=True)
def _no_netease(monkeypatch):
    def miss(query, timeout=10):
        raise cover.CoverError("no such song on QQ or NetEase (nothing clean and "
                               "studio-recorded matches the name)")
    monkeypatch.setattr(cover, "netease_lookup", miss)


@pytest.fixture(autouse=True)
def _no_wait_between_tries(monkeypatch):
    """A cover that failed for the machine's sake is asked again after a pause;
    a test must not sit that pause out."""
    from xiaozhi import coverqueue

    monkeypatch.setattr(coverqueue, "AGAIN_WAIT", 0.0)
