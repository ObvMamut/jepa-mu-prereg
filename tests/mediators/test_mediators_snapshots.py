"""Mediator snapshot tests (prereg §10.5; digest 02 §1.9, 04 §1.6): the snapshot cadence, RankMe,
the realized unstable count, the OLS slopes and the per-run trajectory summary.

G2 is decided by ``early_rank_slope`` and the realized count at epoch 5 (prereg:1356-1359), so
these tests pin exact values, not just shapes. All CPU.
"""

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_mu.data.tokenizers import TOKENIZER_SPECS
from jepa_mu.mediators.snapshots import (
    ROLES,
    Snapshot,
    ols_slope,
    rankme,
    realized_unstable_count,
    singular_values,
    snapshot_steps,
    take_snapshot,
    trajectory_summary,
)
from jepa_mu.models.encoders import build_encoder
from jepa_mu.models.recipes import load_recipe
from jepa_mu.utils.hashing import canonical_json

BACKBONES = Path(__file__).resolve().parents[2] / "configs" / "backbones"
CPU = torch.device("cpu")


# ------------------------------------------------------------------ cadence


def test_snapshot_steps_table():
    # spe 12: step 0, the 20 quarter steps 3k, then every 5 epochs (5j·spe, j >= 2).
    s12 = snapshot_steps(12, 10_000)
    assert s12[:21] == list(range(0, 61, 3))
    assert s12[21:23] == [120, 180]
    # spe 31 does not divide by 4: round_half_up(k·31/4), ties up (15.5 -> 16, 46.5 -> 47).
    assert snapshot_steps(31, 10_000)[:9] == [0, 8, 16, 23, 31, 39, 47, 54, 62]
    assert snapshot_steps(31, 10_000)[20] == 155
    # spe 175 (cifar100): k = 1 is round_half_up(43.75) = 44, k = 20 is 875 = 5·spe.
    s175 = snapshot_steps(175, 10_000)
    assert s175[1] == 44 and s175[20] == 875 and s175[21] == 1750
    # spe 3 (< 4): 1, 2, 2, 3, 4, 5, 5, ... collapse to the distinct steps 1..15.
    s3 = snapshot_steps(3, 10_000)
    assert [s for s in s3 if 0 < s <= 15] == list(range(1, 16))
    assert [s for s in s3 if s <= 3] == [0, 1, 2, 3]  # the [0, 1] epoch window: 4 points
    assert s3[16:18] == [30, 45]
    # last_step truncates, inclusively.
    assert snapshot_steps(12, 30) == list(range(0, 31, 3))
    assert snapshot_steps(12, 29) == list(range(0, 28, 3))
    assert snapshot_steps(12, 0) == [0]
    assert snapshot_steps(12, 180)[-1] == 180
    for s in (s12, s175, s3):
        assert s == sorted(set(s)) and all(type(x) is int for x in s)


def test_snapshot_steps_rejects_bad_args():
    with pytest.raises(ValueError):
        snapshot_steps(0, 10)
    with pytest.raises(ValueError):
        snapshot_steps(12, -1)


# ------------------------------------------------------------------ spectra and RankMe


def test_rankme_reference():
    assert rankme(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0, rel=1e-12)
    assert rankme(np.array([1.0, 0.0, 0.0])) == 1.0  # 0·log 0 = 0, no ε
    assert math.isnan(rankme(np.array([0.0, 0.0])))  # Σs = 0 -> NaN (digest 04 G7)
    # Not normalized by d: r equal values give r, whatever the vector length.
    assert rankme(np.array([2.0, 2.0, 0.0, 0.0, 0.0])) == pytest.approx(2.0, rel=1e-12)
    # A hand value: p = (3/4, 1/4) -> exp(-(3/4 log 3/4 + 1/4 log 1/4)).
    want = math.exp(-(0.75 * math.log(0.75) + 0.25 * math.log(0.25)))
    assert rankme(np.array([3.0, 1.0])) == pytest.approx(want, rel=1e-15)
    assert math.isnan(rankme(np.array([1.0, np.nan])))


def test_singular_values_float64_descending():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((50, 8)).astype(np.float32)
    for centred in (False, True):
        s = singular_values(z, centred)
        assert s.dtype == np.float64 and s.shape == (8,)
        assert np.all(np.diff(s) <= 0)
    x = z.astype(np.float64)
    np.testing.assert_array_equal(singular_values(z, False), np.linalg.svd(x, compute_uv=False))
    np.testing.assert_array_equal(
        singular_values(z, True), np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    )
    assert singular_values(z[:5], True).shape == (5,)  # min(n, d) values
    # A non-finite embedding has no spectrum: NaN everywhere, length min(n, d).
    z[3, 2] = np.inf
    s = singular_values(z, False)
    assert s.shape == (8,) and np.all(np.isnan(s))


def test_centred_differs():
    # A large common offset dominates the uncentred spectrum (one big value), so the uncentred
    # RankMe is near 1 while the centred one sees the isotropic noise.
    rng = np.random.default_rng(1)
    z = rng.standard_normal((256, 16)) + 50.0
    s, s_c = singular_values(z, False), singular_values(z, True)
    assert not np.allclose(s, s_c)
    assert rankme(s) < 2.0
    assert rankme(s_c) > 10.0


def test_realized_count():
    s0 = np.array([3.0, 2.0, 1.0])
    st = np.array([3.1, 2.0, 0.5])
    assert realized_unstable_count(st, s0, kappa=1.0) == 1  # strict: 2.0 > 2.0 is False
    assert realized_unstable_count(st, s0, kappa=2.0) == 0
    assert realized_unstable_count(s0, s0) == 0
    assert realized_unstable_count(2 * s0 + 1e-9, s0, kappa=2.0) == 3
    assert type(realized_unstable_count(st, s0)) is int
    with pytest.raises(ValueError):
        realized_unstable_count(st[:2], s0)
    with pytest.raises(ValueError):
        realized_unstable_count(np.array([np.nan, 1.0, 1.0]), s0)


def test_realized_count_requires_descending():
    # Ascending input (e.g. eigenvalues read back from a log) would pair the wrong modes.
    s0 = np.array([3.0, 2.0, 1.0])
    assert realized_unstable_count(np.array([2.0, 2.0, 1.0]), s0) == 0  # ties are sorted
    with pytest.raises(ValueError, match="sorted descending"):
        realized_unstable_count(s0[::-1].copy(), s0)
    with pytest.raises(ValueError, match="sorted descending"):
        realized_unstable_count(s0, s0[::-1].copy())


def test_ols_slope():
    x = [i / 4 for i in range(21)]
    assert ols_slope(x, [3.0 * v + 2.0 for v in x]) == 3.0  # dyadic grid: exact
    assert ols_slope([0.0, 1.0], [1.0, -1.0]) == -2.0
    assert math.isnan(ols_slope([1.0], [2.0]))
    assert math.isnan(ols_slope([], []))
    # Non-finite points are skipped; fewer than 2 finite points left -> NaN.
    assert ols_slope([0.0, 0.5, 1.0], [0.0, math.nan, 2.0]) == 2.0
    assert math.isnan(ols_slope([0.0, 1.0], [0.0, math.inf]))
    # A hand OLS value: x = 0, 1, 2, y = 1, 3, 2 -> Sxy / Sxx = 1 / 2.
    assert ols_slope([0.0, 1.0, 2.0], [1.0, 3.0, 2.0]) == 0.5


# ------------------------------------------------------------------ trajectory summary


def _snap(step: int, spe: int, sv_c: np.ndarray, roles: tuple[str, ...], y: float) -> Snapshot:
    return Snapshot(
        step=step,
        epoch_frac=step / spe,
        roles=roles,
        sv=tuple(float(v) for v in sv_c + 1.0),
        sv_c=tuple(float(v) for v in sv_c),
        rankme=y + 1.0,
        rankme_c=y,
        n_rows=8,
        probe_set_hash="0" * 64,
    )


def _synthetic_run(spe: int, last_step: int) -> list[Snapshot]:
    """Centred RankMe = 2 + 3·epoch; the centred spectrum's top value grows 0.1 per epoch."""
    snaps = []
    for step in snapshot_steps(spe, last_step):
        x = step / spe
        sv_c = np.array([1.0 + 0.1 * x, 0.5, 0.25 - 0.01 * x])
        roles = ("init",) if step == 0 else ("quarter",) if step <= 5 * spe else ("every5",)
        snaps.append(_snap(step, spe, sv_c, roles, 2.0 + 3.0 * x))
    return snaps


def test_trajectory_summary_points():
    spe = 175
    snaps = _synthetic_run(spe, 20 * spe)
    out = trajectory_summary(snaps, spe)
    assert out["early_rank_n_points"] == 21 and out["one_epoch_n_points"] == 5
    assert out["early_rank_slope"] == pytest.approx(3.0, rel=1e-12)
    assert out["one_epoch_slope"] == pytest.approx(3.0, rel=1e-12)
    # A primary snapshot at a quarter step (e* = 3 -> step 525 = k 12) and a final snapshot on an
    # every-5 step are the same points as the cadence snapshots there: no 22nd point.
    extra = [
        _snap(3 * spe, spe, np.array([9.0, 9.0, 9.0]), ("primary",), 99.0),
        _snap(20 * spe, spe, np.array([9.0, 9.0, 9.0]), ("final",), 99.0),
    ]
    out2 = trajectory_summary(snaps + extra, spe)
    assert out2 == out
    # Input order does not matter for distinct steps.
    assert trajectory_summary(list(reversed(snaps)), spe) == out


def test_trajectory_summary_counts():
    spe = 12
    out = trajectory_summary(_synthetic_run(spe, 10 * spe), spe)
    # s_c(0) = (1, .5, .25); s_c(5) = (1.5, .5, .2); s_c(2) = (1.2, .5, .23).
    assert out["realized_unstable_count"] == 1  # κ = 1, t = 5 (primary, prereg:1835-1839)
    assert out["realized_unstable_count_k2_t5"] == 0
    assert out["realized_unstable_count_k1_t2"] == 1
    assert out["realized_unstable_count_k2_t2"] == 0
    # A run that stops before epoch 5 has no t = 5 snapshot: those counts are None.
    early = trajectory_summary(_synthetic_run(spe, 4 * spe + 7), spe)
    assert early["realized_unstable_count"] is None
    assert early["realized_unstable_count_k2_t5"] is None
    assert early["realized_unstable_count_k1_t2"] == 1
    assert early["early_rank_n_points"] == 19  # 0 and k = 1..18 (step 54 <= 55 < 57)
    # No step-0 snapshot -> no reference spectrum -> every count is None.
    no_init = trajectory_summary(_synthetic_run(spe, 10 * spe)[1:], spe)
    assert all(no_init[k] is None for k in no_init if k.startswith("realized_unstable_count"))


def test_trajectory_summary_spe_below_4():
    spe = 3
    out = trajectory_summary(_synthetic_run(spe, 30 * spe), spe)
    assert out["early_rank_n_points"] == 16  # distinct steps 0..15
    assert out["one_epoch_n_points"] == 4  # 0, 1, 2, 3
    assert out["early_rank_slope"] == pytest.approx(3.0, rel=1e-12)


def test_trajectory_summary_nan_points_skipped():
    spe = 12
    snaps = _synthetic_run(spe, 10 * spe)
    snaps[4] = _snap(snaps[4].step, spe, np.array([np.nan] * 3), ("quarter",), math.nan)
    out = trajectory_summary(snaps, spe)
    assert out["early_rank_n_points"] == 20 and out["one_epoch_n_points"] == 4
    assert out["early_rank_slope"] == pytest.approx(3.0, rel=1e-12)
    # A non-finite spectrum at t = 5 makes that count undefined, not 0.
    i5 = next(i for i, s in enumerate(snaps) if s.step == 5 * spe)
    snaps[i5] = _snap(5 * spe, spe, np.array([np.nan] * 3), ("quarter",), math.nan)
    assert trajectory_summary(snaps, spe)["realized_unstable_count"] is None


# ------------------------------------------------------------------ take_snapshot


def _forda_encoder(name: str = "b1") -> torch.nn.Module:
    torch.manual_seed(0)
    return build_encoder(load_recipe(name, root=BACKBONES), TOKENIZER_SPECS["forda"])


def _probe_values(n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.randn(n, 31, 16, generator=g)  # forda: T = 31 tokens of width 16


def test_take_snapshot_fields(tf32_off):
    enc = _forda_encoder("b1")
    values = _probe_values(40)
    snap = take_snapshot(
        enc, values, step=44, spe=175, roles=("quarter",), probe_set_hash="ab" * 32, device=CPU
    )
    assert snap.step == 44 and snap.epoch_frac == 44 / 175 and snap.roles == ("quarter",)
    assert snap.n_rows == 40 and snap.probe_set_hash == "ab" * 32
    assert len(snap.sv) == len(snap.sv_c) == 40  # min(n_rows, d_fam = 192)
    assert all(type(v) is float for v in snap.sv + snap.sv_c)
    with torch.no_grad():
        enc.eval()
        z = enc(values).mean(dim=1).numpy()
    np.testing.assert_array_equal(np.array(snap.sv), singular_values(z, False))
    np.testing.assert_array_equal(np.array(snap.sv_c), singular_values(z, True))
    assert snap.rankme == rankme(np.array(snap.sv))
    assert snap.rankme_c == rankme(np.array(snap.sv_c))
    # The mediators.jsonl row (Task 9 writes it) is canonical-JSON serializable.
    row = asdict(snap) | {"encoder": "online"}
    assert canonical_json(row).startswith('{"encoder":"online","epoch_frac":')


def _snapshot_at_0(enc: torch.nn.Module, roles: tuple[str, ...]) -> Snapshot:
    return take_snapshot(
        enc, _probe_values(8), step=0, spe=12, roles=roles, probe_set_hash="", device=CPU
    )


def test_take_snapshot_restores_train_mode(tf32_off):
    enc = _forda_encoder("b2")
    enc.train()
    _snapshot_at_0(enc, ("init",))
    assert all(m.training for m in enc.modules())


@pytest.mark.parametrize("flag", ["matmul", "cudnn"])
def test_take_snapshot_requires_tf32_off(tf32_off, flag):
    enc = _forda_encoder("b1")
    if flag == "matmul":
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        torch.backends.cudnn.allow_tf32 = True
    with pytest.raises(RuntimeError, match="allow_tf32"):
        _snapshot_at_0(enc, ("init",))


def test_take_snapshot_rejects_bad_roles(tf32_off):
    enc = _forda_encoder("b1")
    for roles in ((), ("cadence",)):
        with pytest.raises(ValueError):
            _snapshot_at_0(enc, roles)


def test_role_hfix_snapshot(tf32_off):
    """C G-7: seed 0's continuation adds role ``hfix`` (the cap's weights; ``final`` then marks
    the primary's stop decision). ``take_snapshot`` accepts it, and ``trajectory_summary`` takes
    an hfix record like any stop record: on a cadence step it is the same point (first logged
    wins), so it changes no summary."""
    assert ROLES == ("init", "quarter", "every5", "primary", "final", "hfix")
    snap = _snapshot_at_0(_forda_encoder("b1"), ("hfix",))
    assert snap.roles == ("hfix",)
    spe = 12
    snaps = _synthetic_run(spe, 20 * spe)
    hfix = _snap(20 * spe, spe, np.array([9.0, 9.0, 9.0]), ("hfix",), 99.0)
    assert trajectory_summary(snaps + [hfix], spe) == trajectory_summary(snaps, spe)
