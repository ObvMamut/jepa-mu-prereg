"""Budget ledger and the two P1 sizing helpers (plan Task 13)."""

import pytest

from jepa_mu.runner import budget
from jepa_mu.utils.store import DuplicateKeyError


def _charge(path, run_id, attempt=1, category="row1/timing", wall_s=1800.0, **kw):
    args = {
        "run_id": run_id,
        "attempt": attempt,
        "category": category,
        "wall_s": wall_s,
        "cuda_gpu_s": wall_s * 0.9,
        "start_utc": "2026-11-20T00:00:00.000Z",
        "end_utc": "2026-11-20T00:30:00.000Z",
        "outcome": "done",
        "code_commit": "abc1234",
        **kw,
    }
    budget.charge(path, **args)


def test_charge_and_spent(tmp_path):
    p = tmp_path / "budget.csv"
    assert budget.spent_h(p) == 0.0  # no file yet
    _charge(p, "a")
    _charge(p, "b")
    _charge(p, "c", category="row2/smoke-pair", wall_s=3600.0)
    assert budget.spent_h(p, "row1") == 1.0
    assert budget.spent_h(p, "row1/timing") == 1.0
    assert budget.spent_h(p, "row2") == 1.0
    assert budget.spent_h(p) == 2.0
    with pytest.raises(ValueError, match="category"):
        _charge(p, "d", category="row9/nope")
    with pytest.raises(ValueError, match="outcome"):
        _charge(p, "d", outcome="weird")
    assert budget.spent_h(p) == 2.0  # failed calls wrote nothing


def test_charge_is_idempotent_but_conflicts_raise(tmp_path):
    p = tmp_path / "budget.csv"
    _charge(p, "a")
    _charge(p, "a", end_utc="2026-11-20T00:30:07.000Z")  # retry: fresh timestamp only -> skipped
    assert budget.spent_h(p) == 0.5
    with pytest.raises(DuplicateKeyError):
        _charge(p, "a", wall_s=99.0)
    _charge(p, "a", attempt=2)  # another attempt of the same run is its own row
    assert budget.spent_h(p) == 1.0


def test_categories_pinned():
    assert budget.CATEGORIES == {
        "row1/timing",
        "row1/shape",
        "row1/s-pilot",
        "row1/alt-timing",
        "row1/eval",
        "row2/smoke-pair",
        "row2/g2-debug",
        "row3/rebench",
        "reserve/phase-smoke",
        "reserve/lost",
        "reserve/reexec",
    }


def test_g2_escalation(tmp_path):
    p = tmp_path / "budget.csv"
    assert budget.g2_escalation_due(p) is False
    _charge(p, "a", category="row2/g2-debug", wall_s=9.99 * 3600)
    assert budget.g2_escalation_due(p) is False
    _charge(p, "b", category="row2/g2-debug", wall_s=0.01 * 3600)
    assert budget.g2_escalation_due(p) is True
    assert budget.G2_ESCALATION_GPU_H == 10.0


def test_thermal_discount():
    t = [float(x) for x in range(0, 3600, 10)]
    assert budget.thermal_discount(t, [1000.0] * len(t)) == 1.0
    early_late = [1000.0 if x < 300 else 800.0 if x >= 2400 else 5.0 for x in t]
    assert budget.thermal_discount(t, early_late) == pytest.approx(0.8)
    faster_late = [1000.0 if x < 300 else 1100.0 for x in t]
    assert budget.thermal_discount(t, faster_late) == 1.0
    with pytest.raises(ValueError, match="window"):
        budget.thermal_discount([0.0, 10.0], [1.0, 1.0])  # no minutes-40-60 samples


def test_tabular_time_cap():
    assert budget.tabular_time_cap({"a": 60.0, "b": 90.0, "c": 120.0}, 0.9) == 57
    assert budget.tabular_time_cap({"a": 120.0, "b": 120.0, "c": 120.0}, 1.0) is None
    with pytest.raises(ValueError):
        budget.tabular_time_cap({"a": 60.0}, 0.0)
    with pytest.raises(ValueError):
        budget.tabular_time_cap({}, 1.0)


def test_thermal_discount_explicit_windows():
    t = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    img = [100.0, 100.0, 50.0, 50.0, 80.0, 80.0]
    assert budget.thermal_discount(t, img, (0.0, 2.0), (4.0, 6.0)) == pytest.approx(0.8)
    with pytest.raises(ValueError, match="window"):
        budget.thermal_discount(t, img)  # the frozen 3600 s windows hold no such samples
