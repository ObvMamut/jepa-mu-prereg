"""Stopping rules (02 §1.6, §2.2, §2.3; prereg §10.7). Pure python, no torch."""

import json
import math

import pytest

from jepa_mu.train.stopping import (
    REL,
    PlateauStopper,
    compute_cap_stop,
    hard_ceiling_epochs,
    patience_for,
    s_stop_reason,
)


@pytest.mark.parametrize(
    ("cap", "want"), [(300, 30), (100, 10), (80, 8), (200, 20), (50, 8), (81, 9)]
)
def test_patience_for(cap, want):
    assert patience_for(cap) == want


def test_patience_for_is_integer_ceil():
    for cap in range(1, 1000):
        assert patience_for(cap) == max(8, math.ceil(cap / 10))
    assert isinstance(patience_for(300), int)


def test_hard_ceiling():
    assert hard_ceiling_epochs(300) == 900
    assert hard_ceiling_epochs(80) == 240


def test_plateau_strict():
    s = PlateauStopper(mode="min", patience=5, warmup_epochs=0)
    assert s.update(1, 1.0) is True  # best initialised at epoch 1
    assert (s.best, s.best_epoch) == (1.0, 1)
    assert s.update(2, 1.0 * (1 - REL)) is False  # exactly the threshold: not an improvement
    assert s.update(3, 0.99899) is True
    assert (s.best, s.best_epoch) == (0.99899, 3)


def test_subthreshold_does_not_reset():
    p = 6
    s = PlateauStopper(mode="min", patience=p, warmup_epochs=0)
    s.update(1, 1.0)
    # Each epoch gains 0.00005 more (cumulative <= 0.0005 here): always sub-threshold versus
    # best = 1.0, although the metric keeps creeping down.
    stops = []
    for e in range(2, 12):
        assert s.update(e, 1.0 - 5e-5 * (e - 1)) is False
        stops.append(s.should_stop(e))
    assert (s.best, s.best_epoch) == (1.0, 1)
    first = 2 + stops.index(True)
    assert first == 1 + p
    assert not any(stops[: first - 2])


def test_warmup_floor():
    s = PlateauStopper(mode="min", patience=30, warmup_epochs=15)
    s.update(1, 1.0)
    first = None
    for e in range(2, 80):
        s.update(e, 1.0)
        if s.should_stop(e):
            first = e
            break
    assert first == 45  # warmup_epochs + patience, not best_epoch + patience = 31


def test_stop_needs_patience_after_best_even_past_floor():
    s = PlateauStopper(mode="min", patience=3, warmup_epochs=2)
    s.update(1, 1.0)
    s.update(2, 0.5)
    s.update(3, 0.25)
    s.update(4, 0.125)
    assert s.should_stop(4) is False  # floor 5 not reached, and e - best_epoch = 0
    s.update(5, 0.2)
    s.update(6, 0.2)
    assert s.should_stop(6) is False  # 6 - 4 = 2 < 3
    s.update(7, 0.2)
    assert s.should_stop(7) is True


def test_should_stop_before_any_update_is_false():
    assert PlateauStopper(mode="min", patience=1, warmup_epochs=0).should_stop(100) is False


def test_max_mode():
    s = PlateauStopper(mode="max", patience=5, warmup_epochs=0)
    assert s.update(1, 0.5) is True
    assert s.update(2, 0.5 * (1 + REL)) is False  # exactly the threshold
    assert s.update(3, 0.5006) is True
    assert (s.best, s.best_epoch) == (0.5006, 3)
    assert s.update(4, 0.5006) is False


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_raises(bad):
    s = PlateauStopper(mode="min", patience=5, warmup_epochs=0)
    with pytest.raises(ValueError):
        s.update(1, bad)
    s.update(1, 1.0)
    with pytest.raises(ValueError):
        s.update(2, bad)
    assert (s.best, s.best_epoch) == (1.0, 1)  # state untouched by the failed update


def test_state_roundtrip():
    seq = [1.0, 0.9, 0.9, 0.8995, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
    a = PlateauStopper(mode="min", patience=4, warmup_epochs=3)
    for e, v in enumerate(seq[:5], start=1):
        a.update(e, v)
    b = PlateauStopper(mode="min", patience=99, warmup_epochs=99)
    b.load_state_dict(a.state_dict())
    assert b == a
    for e, v in enumerate(seq[5:], start=6):
        assert a.update(e, v) == b.update(e, v)
        assert a.should_stop(e) == b.should_stop(e)
    assert a.should_stop(10) is True


def test_state_dict_is_json_plain():
    s = PlateauStopper(mode="max", patience=8, warmup_epochs=2)
    s.update(1, 0.4)
    assert json.loads(json.dumps(s.state_dict())) == s.state_dict()


def test_compute_cap_nearest():
    def first_stop(cap):
        for e in range(1, 100):
            if compute_cap_stop(10.0 * e, e, cap):
                return e
        raise AssertionError

    assert first_stop(95.0) == 9  # 90 + 5 >= 95
    assert first_stop(94.0) == 9
    assert first_stop(96.0) == 10
    assert compute_cap_stop(0.0, 0, 10.0) is False  # no epoch done: no prediction


def test_s_stop_priority():
    assert s_stop_reason(plateau=True, compute_cap=True, at_ceiling=True) == "plateau"
    assert s_stop_reason(plateau=True, compute_cap=False, at_ceiling=False) == "plateau"
    assert s_stop_reason(plateau=False, compute_cap=True, at_ceiling=True) == "compute_cap"
    assert s_stop_reason(plateau=False, compute_cap=False, at_ceiling=True) == "hard_ceiling"
    assert s_stop_reason(plateau=False, compute_cap=False, at_ceiling=False) is None
