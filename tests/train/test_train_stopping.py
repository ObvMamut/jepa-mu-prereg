"""Stopping rules (02 §1.6, §2.2, §2.3; prereg §10.7) and the grid horizon helpers (digest C
G-8, §6 items 1, 5, 9, 10; plan R3; D T-3). Pure python, no torch."""

import json
import math

import pytest

from jepa_mu.train.stopping import (
    REL,
    PlateauStopper,
    cap_s,
    compute_cap_stop,
    hard_ceiling_epochs,
    p_sweep_epochs,
    patience_for,
    plateau_decision_epoch,
    s_stop_reason,
    s_sweep_truncated,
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


# --------------------------------------------------------------------------- grid horizons


@pytest.mark.parametrize(
    ("cap", "want"), [(300, 75), (100, 25), (80, 20), (163, 41), (53, 14), (50, 13)]
)
def test_p_sweep_epochs(cap, want):
    # D T-3 (TS 75, AudioMNIST 25, SC 20, tabular 163 -> 41) and C §6 item 1 (53 -> 14, 50 -> 13)
    assert p_sweep_epochs(cap) == want


def test_p_sweep_epochs_is_integer_ceil():
    for cap in range(1, 1000):
        assert p_sweep_epochs(cap) == math.ceil(cap / 4)
    assert type(p_sweep_epochs(300)) is int


def test_s_sweep_truncated():
    # R3: the first boundary at or past a quarter of cap_S (C G-8 item 4); the equality counts
    assert s_sweep_truncated(250.0, 1000.0) is True
    assert s_sweep_truncated(249.99, 1000.0) is False
    # C §6 item 9 at 30 GPU-s per epoch: cap 1000 stops at epoch 9 (270), cap 960 at 8 (240)
    first = {
        c: next(e for e in range(1, 99) if s_sweep_truncated(30.0 * e, c)) for c in (1000.0, 960.0)
    }
    assert first == {1000.0: 9, 960.0: 8}


@pytest.mark.parametrize(
    ("best", "w_ep", "p", "want"),
    [(3, 15, 30, 45), (50, 15, 30, 80), (271, 15, 30, 301), (2, 4, 8, 12), (40, 10, 20, 60)],
)
def test_plateau_decision_epoch(best, w_ep, p, want):
    assert plateau_decision_epoch(best, w_ep, p) == want


def test_plateau_decision_epoch_matches_the_stopper():
    # The frozen rule itself: a run whose last improvement is at `best` fires at this epoch.
    for best in range(1, 41, 3):
        for w_ep in range(0, 17, 4):
            for p in (8, 10, 20, 30):
                s = PlateauStopper(mode="min", patience=p, warmup_epochs=w_ep)
                first = None
                for e in range(1, best + w_ep + 2 * p + 2):
                    s.update(e, 0.5 ** min(e, best))  # halves until `best`, then flat
                    if s.should_stop(e):
                        first = e
                        break
                assert first == plateau_decision_epoch(best, w_ep, p), (best, w_ep, p)


def test_cap_s():
    # C §6 item 10, exact
    assert cap_s([1200.0, 1100.0, 1300.0]) == 1200.0
    assert cap_s([1200.5, 1100.25, 1300.125]) == 1200.2916666666667
    assert type(cap_s((1, 2, 3))) is float


@pytest.mark.parametrize(
    "xs",
    [
        [1200.0, 1100.0],  # two seeds
        [1200.0, 1100.0, 1300.0, 1000.0],
        [],
        [1200.0, float("nan"), 1300.0],
        [1200.0, float("inf"), 1300.0],
    ],
)
def test_cap_s_refuses(xs):
    with pytest.raises(ValueError):
        cap_s(xs)


def test_compute_cap_stop_pins():
    # C §6 item 9: 900 + 100/2 = 950 >= 950; 899 + 99.9/2 < 950
    assert compute_cap_stop(900.0, 9, 950.0) is True
    assert compute_cap_stop(899.0, 9, 950.0) is False
