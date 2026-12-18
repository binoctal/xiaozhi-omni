"""The supervisor (ADR 0002 S4/Q15): a crashing step must not kill the loop,
and a step that keeps crashing must trip the breaker and say so."""
from __future__ import annotations

from xiaozhi.core.supervisor import FAILED, Supervisor


def _sup(trips, alerts):
    return Supervisor(lambda step, n: trips.append((step, n)),
                      lambda title, body: alerts.append((title, body)))


def test_a_passing_step_returns_its_value_and_clears_the_count():
    trips, alerts = [], []
    sup = _sup(trips, alerts)
    sup.watch("x", lambda: 7) == 7
    sup._fails["x"] = 2  # as if it had failed twice before
    assert sup.watch("x", lambda: 7) == 7
    assert "x" not in sup.failing
    assert not trips and not alerts


def test_a_crashing_step_yields_FAILED_not_None_and_counts():
    trips, alerts = [], []
    sup = _sup(trips, alerts)

    def boom():
        raise RuntimeError("nope")

    out = sup.watch("x", boom)
    assert out is FAILED
    assert out is not None
    assert sup.failing == {"x": 1}
    assert not trips and not alerts  # one failure is not a verdict


def test_three_in_a_row_trip_the_breaker_and_alert():
    trips, alerts = [], []
    sup = _sup(trips, alerts)

    def boom():
        raise RuntimeError("nope")

    for _ in range(3):
        sup.watch("x", boom)
    assert trips == [("x", 3)]
    assert len(alerts) == 1 and "x" in alerts[0][1]


def test_a_recovery_resets_the_streak_before_the_limit():
    trips, alerts = [], []
    sup = _sup(trips, alerts)
    outcomes = [RuntimeError("nope"), RuntimeError("nope"), "back"]

    def flaky():
        out = outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out

    for _ in range(3):
        sup.watch("x", flaky)
    # two failures, then a pass: no trip, count cleared
    assert not trips and not alerts
    assert "x" not in sup.failing


def test_two_steps_count_independently():
    trips, alerts = [], []
    sup = _sup(trips, alerts)

    def boom():
        raise RuntimeError("nope")

    sup.watch("a", boom)
    sup.watch("a", boom)
    sup.watch("b", boom)
    assert sup.failing == {"a": 2, "b": 1}
    assert not trips
