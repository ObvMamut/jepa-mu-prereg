"""Statistics primitives (plan Task 6; digest B R10-R12, G1-G3, G10, G17, §6 T1-T5, T8, T9, T13, T14).

Every pinned number below is quoted from digest B §6 (computed there on the CPU with numpy 2.3.5,
scipy 1.17.1, PCG64) or from the prereg, never re-derived here; each test recomputes it through
``jepa_mu.analysis.stats`` and states its tolerance. The draw-order tests pin RD-B1-RD-B3: a
reading changes only through a code change plus its test (rulings X0.2). The Task X10 tests
(RD-B9's ties, X10b's exact zeros, X10c's one cell d) quote the Task 29 review's evidence.
"""

import ast
import itertools
import math
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

from jepa_mu.analysis import frozen, stats
from jepa_mu.eval import protocol
from jepa_mu.utils import seeding

# Digest B T4: a cell's test top-1 accuracies in points, (runs, probe seeds).
ACC_P = np.array([[71.20, 71.45, 71.05], [72.80, 72.60, 72.95], [70.10, 70.35, 70.00]])
ACC_S = np.array(
    [
        [69.00, 69.30, 68.90],
        [70.40, 70.10, 70.55],
        [68.20, 68.45, 68.05],
        [69.90, 70.05, 69.70],
        [67.60, 67.80, 67.55],
    ]
)


def _key_rng(*key: int) -> np.random.Generator:
    """A generator on an explicit key, independent of ``analysis_rng``'s checks."""
    return np.random.default_rng(np.random.SeedSequence(list(key)))


# --------------------------------------------------------------------------- ranks (T1, T2, T14)


def test_spearman_ties():
    mu = [1, 2, 2, 3, 4, 4, 4, 5, 6]
    d = [0.1, 0.5, 0.3, 0.2, 0.9, 0.4, 0.8, 0.7, 0.6]
    np.testing.assert_array_equal(stats.rank_avg(mu), [1, 2.5, 2.5, 4, 6, 6, 6, 8, 9])
    rho = stats.spearman(mu, d)
    assert abs(rho - 0.681005224607) < 1e-12
    assert abs(rho - sps.spearmanr(mu, d).statistic) < 1e-12
    # The 1 - 6 Σd² shortcut gives 0.6875 under these ties; it is never used.
    assert abs(rho - 0.6875) > 1e-3


def test_spearman_dataset_level():
    c = [3.5] * 3 + [4.2] * 3 + [2.9] * 3
    d = [0.2, 0.6, 0.4, 1.1, 0.9, 1.3, -0.1, 0.3, 0.0]
    assert abs(stats.spearman(c, d) - 0.895978670381) < 1e-12
    # A constant input (audio's C4 is 1024 in every cell) is undefined: NaN, and no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(stats.spearman([1024.0] * 6, np.arange(6.0)))
        assert math.isnan(stats.spearman(np.arange(6.0), [7] * 6))
        assert math.isnan(stats.spearman([1.0], [2.0]))


def test_spearman_refuses_bad_input():
    with pytest.raises(ValueError, match="NaN"):
        stats.spearman([1.0, math.nan, 3.0], [1, 2, 3])
    with pytest.raises(ValueError, match="length"):
        stats.spearman([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="1-D"):
        stats.rank_avg([[1, 2], [3, 4]])
    # ±inf is a legitimate d (G10) and ranks as the extreme.
    np.testing.assert_array_equal(stats.rank_avg([math.inf, 0.0, -math.inf]), [3, 2, 1])


def test_float_thresholds_exact():
    """B T14, enumerated in full: ρ lands exactly on 0.5 and 0, and BA on 3/4, in float64."""
    base = np.arange(9)
    perms = np.array(list(itertools.permutations(range(9))), dtype=np.int64)
    ssd = ((perms - base) ** 2).sum(axis=1)
    half, zero = perms[ssd == 60], perms[ssd == 120]
    assert len(half) == 2878 and len(zero) == 6688
    assert all(stats.spearman(base, p) == 0.5 for p in half)
    assert all(stats.spearman(base, p) == 0.0 for p in zero)
    # Every (n_pos, n_neg, TP, TN) with n <= 9 whose exact BA is 3/4 computes to 0.75, not below.
    cases = 0
    for n_pos in range(1, 9):
        for n_neg in range(1, 10 - n_pos):
            for tp in range(n_pos + 1):
                for tn in range(n_neg + 1):
                    if Fraction(tp, n_pos) + Fraction(tn, n_neg) != Fraction(3, 2):
                        continue
                    truth = [True] * n_pos + [False] * n_neg
                    pred = [True] * tp + [False] * (n_pos - tp) + [False] * tn
                    pred += [True] * (n_neg - tn)
                    assert stats.balanced_accuracy(pred, truth) == 0.75, (n_pos, tp, n_neg, tn)
                    cases += 1
    assert cases > 0


def test_pooled_renormalizes():
    w = frozen.DOMAIN_WEIGHTS
    full = stats.pooled({"ts": 0.6, "audio": 0.2, "tab": 0.3}, w)
    assert abs(full - (9 * 0.6 + 6 * 0.2 + 9 * 0.3) / 24) < 1e-15
    # G17 / pr:764-780: an undefined domain is dropped and the weights renormalized.
    part = stats.pooled({"ts": 0.6, "audio": math.nan, "tab": 0.3}, w)
    assert abs(part - (9 * 0.6 + 9 * 0.3) / 18) < 1e-15
    # RD-B4 weights count the cells used: the caller passes TS 8 after an incomplete drop.
    eight = stats.pooled({"ts": 0.6, "audio": 0.2, "tab": 0.3}, {**w, "ts": 8})
    assert abs(eight - (8 * 0.6 + 6 * 0.2 + 9 * 0.3) / 23) < 1e-15
    assert math.isnan(stats.pooled({"ts": math.nan, "audio": math.nan}, w))
    with pytest.raises(KeyError):
        stats.pooled({"ts": 0.6, "speech": 0.1}, w)
    with pytest.raises(KeyError):  # a mistyped domain fails even when its ρ is undefined
        stats.pooled({"ts": 0.6, "speech": math.nan}, w)
    # An undefined domain is dropped before its weight is looked at: a domain left with no usable
    # cell (weight 0) and ρ undefined does not stop the pooled value of the rest.
    zero_w = stats.pooled({"ts": 0.6, "audio": math.nan, "tab": 0.3}, {**w, "audio": 0})
    assert abs(zero_w - (9 * 0.6 + 9 * 0.3) / 18) < 1e-15
    # A defined ρ still needs a positive weight.
    with pytest.raises(ValueError, match="weight of audio"):
        stats.pooled({"ts": 0.6, "audio": 0.2}, {**w, "audio": 0})


# --------------------------------------------------------------------------- percentiles


def test_pctl_linear():
    assert stats.pctl([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    x = _key_rng(1).normal(size=101)
    assert stats.pctl(x, 2.5) == float(np.percentile(x, 2.5, method="linear"))


def test_pctl_bit_identical_to_numpy():
    """R-T11b: on finite data the equal-neighbour rule changes nothing, bit for bit."""
    x = _key_rng(7).normal(size=10_000)
    for q in (2.5, 50, 97.5):
        assert stats.pctl(x, q) == float(np.percentile(x, q, method="linear")), q
    # Ties at the neighbours (equal finite values) are numpy's a + 0 t == a, the same rule.
    t = np.repeat([1.0, 2.0, 3.0], 4000)
    for q in (2.5, 50, 97.5):
        assert stats.pctl(t, q) == float(np.percentile(t, q, method="linear")), q


INF = math.inf


def _numpy_nan(x, q):
    """numpy's own value is NaN here, so the case reaches R-T11d's extended-real rule."""
    with np.errstate(invalid="ignore"):
        return math.isnan(np.percentile(x, q, method="linear"))


def test_pctl_ext_t0_is_the_order_statistic():
    """R-T11d row 1: t == 0 returns a exactly, whatever b is (numpy: a + inf * 0 = NaN)."""
    # n = 3, q = 50: h = 1.0, a = 2.0, b = +inf.
    assert _numpy_nan([1.0, 2.0, INF], 50) and stats.pctl([1.0, 2.0, INF], 50) == 2.0
    # n = 9, q = 50: h = 4.0, a = -inf and b = +inf, yet t == 0, so no inf - inf: -inf.
    x = [-INF] * 5 + [INF] * 4
    assert _numpy_nan(x, 50) and stats.pctl(x, 50) == -INF
    assert stats.pctl([-INF, INF], 0) == -INF and stats.pctl([-INF, INF], 100) == INF


def test_pctl_ext_equal_neighbours():
    """R-T11d row 2: a == b, both +inf or both -inf included, returns a (numpy: inf - inf)."""
    assert _numpy_nan([INF] * 10_000, 50)
    for q in (2.5, 50, 97.5):
        assert stats.pctl([INF] * 10_000, q) == INF
        assert stats.pctl([-INF] * 7, q) == -INF
    assert _numpy_nan([0.0, INF, INF], 75) and stats.pctl([0.0, INF, INF], 75) == INF
    assert _numpy_nan([-INF, -INF, 0.0], 25) and stats.pctl([-INF, -INF, 0.0], 25) == -INF


def test_pctl_ext_finite_then_pos_inf():
    """R-T11d row 3: a finite, b = +inf, t > 0 gives +inf, on both sides of numpy's t = 0.5."""
    assert _numpy_nan([0.0, INF], 75) and stats.pctl([0.0, INF], 75) == INF  # b - inf (1 - t)
    assert stats.pctl([0.0, INF], 25) == INF  # numpy's own a + inf t, unchanged
    assert stats.pctl([0.0, INF], 1e-10) == INF  # any t > 0


def test_pctl_ext_neg_inf_then_finite():
    """R-T11d row 4: a = -inf, b finite gives -inf for every t < 1."""
    assert _numpy_nan([-INF, 0.0], 25) and stats.pctl([-INF, 0.0], 25) == -INF  # -inf + inf t
    assert stats.pctl([-INF, 0.0], 75) == -INF  # numpy's own b - inf (1 - t), unchanged
    assert stats.pctl([-INF, 0.0], 99.9999) == -INF
    assert stats.pctl([-INF, 0.0], 100) == 0.0  # h = n - 1: the last value itself


def test_pctl_ext_neg_inf_pos_inf_raises():
    """R-T11d row 5: neighbours (-inf, +inf) with t > 0 are the one true inf - inf (G10)."""
    for q in (25, 50, 75):
        with pytest.raises(ValueError, match="inf - inf"):
            stats.pctl([-INF, INF], q)
    with pytest.raises(ValueError, match="inf - inf"):
        stats.pctl([-INF] * 5 + [INF] * 5, 50)  # n = 10: h = 4.5


def test_pctl_nan_input_raises():
    """R-T11d row 6: any NaN input raises, unchanged."""
    for x in ([0.1, math.nan, 0.3], [math.nan], [INF, math.nan]):
        with pytest.raises(ValueError, match="NaN"):
            stats.pctl(x, 50)


def test_pctl_dstar_ci_with_pos_inf_top():
    """R-T11d: a d* CI where more than 2.5% of replicates are +inf (s* = 0, G10) at the top is
    (finite, +inf), and does not raise."""
    # 1 of 21 (4.8%) at the top: h = 19.5, neighbours (1.0, +inf) at t = 0.5, numpy's NaN case.
    x = np.append(np.linspace(0.0, 1.0, 20), INF)
    assert _numpy_nan(x, 97.5)
    assert (stats.pctl(x, 2.5), stats.pctl(x, 97.5)) == (float(np.percentile(x, 2.5)), INF)
    # 10% at the top: both 97.5% neighbours +inf; the lower bound is numpy's, bit for bit.
    x = np.concatenate([np.linspace(0.0, 1.0, 9000), np.full(1000, INF)])
    assert stats.pctl(x, 97.5) == INF
    assert stats.pctl(x, 2.5) == float(np.percentile(x, 2.5, method="linear"))


def test_pooled_sd_sums_of_squares():
    """M2: one sums-of-squares s_pooled, bit-identical to the formula half_d and benefit used."""
    rng = _key_rng(11)
    p, s = rng.normal(70.0, 1.0, 3), rng.normal(69.0, 1.0, 5)
    ss = float(((p - p.mean()) ** 2).sum() + ((s - s.mean()) ** 2).sum())
    assert stats.pooled_sd(p, s) == math.sqrt(ss / 6)
    # The ddof=1 form of pr:1786, to rounding.
    ddof1 = math.sqrt((2 * p.var(ddof=1) + 4 * s.var(ddof=1)) / 6)
    assert abs(stats.pooled_sd(p, s) - ddof1) < 1e-12
    # Stacked replicates, runs on the last axis: the vectorized form benefit used, bitwise.
    bp, bs = rng.normal(70.0, 1.0, (50, 3)), rng.normal(69.0, 1.0, (50, 5))
    got = stats.pooled_sd(bp, bs)
    ssv = ((bp - bp.mean(axis=1)[:, None]) ** 2).sum(axis=1) + (
        (bs - bs.mean(axis=1)[:, None]) ** 2
    ).sum(axis=1)
    np.testing.assert_array_equal(got, np.sqrt(ssv / 6))
    assert all(got[i] == stats.pooled_sd(bp[i], bs[i]) for i in range(50))
    # half_d on every split of T4's run means equals its old inline formula, bit for bit.
    rp, rs = ACC_P.mean(axis=1), ACC_S.mean(axis=1)
    for a_p, a_s, b_p, b_s in stats.SPLITS:
        for hp, hs in ((rp[list(a_p)], rs[list(a_s)]), (rp[list(b_p)], rs[list(b_s)])):
            ss = float(((hp - hp.mean()) ** 2).sum() + ((hs - hs.mean()) ** 2).sum())
            old = stats.cohen_d(
                float(hp.mean() - hs.mean()), math.sqrt(ss / (hp.size + hs.size - 2))
            )
            assert stats.half_d(hp, hs) == old
    # G10: a one-run arm contributes SS = 0, so the 1P+3S half gets sqrt(SS_S / 2).
    s3 = np.array([69.0, 70.4, 68.2])
    assert stats.pooled_sd([72.0], s3) == math.sqrt(float(((s3 - s3.mean()) ** 2).sum()) / 2)
    with pytest.raises(ValueError, match=">= 3"):
        stats.pooled_sd([72.0], [69.0])
    with pytest.raises(ValueError, match="last"):
        stats.pooled_sd(np.ones((2, 3)), np.ones((3, 5)))


# --------------------------------------------------------------------------- streams (R10)


def test_analysis_rng_key():
    assert stats.ANALYSIS_ROOT == seeding.ROOT == 20261118
    got = stats.analysis_rng(1, 9).integers(0, 2**31, 8)
    want = _key_rng(20261118, protocol.ANALYSIS_NS, 1, 9).integers(0, 2**31, 8)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(
        stats.analysis_rng(3).random(4), _key_rng(20261118, 900, 3).random(4)
    )
    np.testing.assert_array_equal(
        stats.analysis_rng(8, 11, 2).random(4), _key_rng(20261118, 900, 8, 11, 2).random(4)
    )
    # The id is frozen (pr:1857-1878): no unknown id, and each id's suffix has its pinned length.
    with pytest.raises(ValueError, match="analysis_id"):
        stats.analysis_rng(10)
    with pytest.raises(ValueError, match="takes 1"):
        stats.analysis_rng(1)
    with pytest.raises(ValueError, match="takes 0"):
        stats.analysis_rng(2, 5)
    with pytest.raises(ValueError, match="takes 2"):
        stats.analysis_rng(8, 11)
    with pytest.raises(ValueError, match="non-negative"):
        stats.analysis_rng(9, -1)


# --------------------------------------------------------------------------- cells (RD-B2-B4)


def test_cell_runs_shapes():
    cell = stats.CellRuns(ACC_P, ACC_S)
    assert cell.complete
    assert not cell.acc_p.flags.writeable and not cell.acc_s.flags.writeable
    # Plan ruling: n_P <= 3 and n_S <= 5 are accepted, and such a cell is not complete.
    assert not stats.CellRuns(ACC_P[:2], ACC_S).complete
    assert not stats.CellRuns(ACC_P, ACC_S[:4]).complete
    with pytest.raises(ValueError, match="acc_p"):
        stats.CellRuns(np.vstack([ACC_P, ACC_P[:1]]), ACC_S)
    with pytest.raises(ValueError, match="acc_s"):
        stats.CellRuns(ACC_P, ACC_S[:, :2])
    with pytest.raises(ValueError, match="acc_p"):
        stats.CellRuns(ACC_P[:0], ACC_S)
    with pytest.raises(ValueError, match="finite"):
        stats.CellRuns(np.where(ACC_P > 72, math.nan, ACC_P), ACC_S)


def test_rd_b2_resample_cell_order():
    """B T4 replicate 0 at key [20261118, 900, 1, 9], and the two RNG equivalences."""
    ip = [0, 0, 0]
    jp = [[2, 2, 1], [1, 2, 2], [0, 0, 0]]
    i_s = [2, 1, 4, 1, 4]
    j_s = [[2, 1, 0], [2, 1, 0], [1, 2, 2], [1, 0, 2], [0, 2, 1]]
    # The pinned stream itself, consumed by hand in RD-B2's order.
    g = stats.analysis_rng(1, 9)
    assert g.integers(0, 3, 3).tolist() == ip
    assert g.integers(0, 3, (3, 3)).tolist() == jp
    assert g.integers(0, 5, 5).tolist() == i_s
    assert g.integers(0, 3, (5, 3)).tolist() == j_s
    # resample_cell consumes exactly those four draws, and indexes run, then probe.
    rng = stats.analysis_rng(1, 9)
    boot, draw = stats.resample_cell_draw(rng, stats.CellRuns(ACC_P, ACC_S))
    assert rng.bit_generator.state == g.bit_generator.state
    assert [draw.ip.tolist(), draw.jp.tolist(), draw.i_s.tolist(), draw.j_s.tolist()] == [
        ip,
        jp,
        i_s,
        j_s,
    ]
    want_p = np.array([[ACC_P[ip[k], jp[k][m]] for m in range(3)] for k in range(3)])
    want_s = np.array([[ACC_S[i_s[k], j_s[k][m]] for m in range(3)] for k in range(5)])
    np.testing.assert_array_equal(boot.acc_p, want_p)
    np.testing.assert_array_equal(boot.acc_s, want_s)
    assert boot.complete
    again = stats.resample_cell(stats.analysis_rng(1, 9), stats.CellRuns(ACC_P, ACC_S))
    np.testing.assert_array_equal(again.acc_p, want_p)
    np.testing.assert_array_equal(again.acc_s, want_s)
    # choice(n, n) draws the same as integers(0, n, n), and one (3, 3) draw as three size-3 draws.
    for n in (3, 5):
        a = _key_rng(20261118, 900, 1, 9).choice(n, n)
        b = _key_rng(20261118, 900, 1, 9).integers(0, n, n)
        np.testing.assert_array_equal(a, b)
    one = _key_rng(20261118, 900, 1, 9).integers(0, 3, (3, 3))
    g3 = _key_rng(20261118, 900, 1, 9)
    np.testing.assert_array_equal(one, np.stack([g3.integers(0, 3, 3) for _ in range(3)]))


def test_rd_b3_two_stage():
    """Probe seeds are resampled within each resampled run (nested), so run means move."""
    acc_p = 10.0 * np.arange(3)[:, None] + np.arange(3)[None, :]  # value -> (run, probe)
    acc_s = 10.0 * np.arange(5)[:, None] + np.arange(3)[None, :]
    cell = stats.CellRuns(acc_p, acc_s)
    rng = _key_rng(7)
    moved_p = moved_s = 0
    for _ in range(200):
        boot, draw = stats.resample_cell_draw(rng, cell)
        for got, src, runs in ((boot.acc_p, acc_p, draw.ip), (boot.acc_s, acc_s, draw.i_s)):
            # Nested: every probe value of resampled slot k comes from that slot's own run.
            np.testing.assert_array_equal(got // 10, np.broadcast_to(runs[:, None], got.shape))
        moved_p += int(np.any(boot.acc_p.mean(1) != acc_p[draw.ip].mean(1)))
        moved_s += int(np.any(boot.acc_s.mean(1) != acc_s[draw.i_s].mean(1)))
    # Run means are never held fixed: the probe draw changes them in most replicates.
    assert moved_p > 100 and moved_s > 100


def test_incomplete_cell_draws_nothing():
    """I14 / RD-B4: an incomplete cell raises before its first draw, in any replicate."""
    rng = stats.analysis_rng(1, 9)
    before = rng.bit_generator.state
    for cell in (stats.CellRuns(ACC_P[:2], ACC_S), stats.CellRuns(ACC_P, ACC_S[:4])):
        with pytest.raises(ValueError, match="incomplete"):
            stats.resample_cell(rng, cell)
        with pytest.raises(ValueError, match="incomplete"):
            stats.resample_cell_draw(rng, cell)
    assert rng.bit_generator.state == before


# --------------------------------------------------------------------------- Hedges, Welch (T5)


def test_hedges_welch():
    assert stats.hedges_j(6) == 0.8686266878274125
    assert stats.hedges_j(6) != 0.8695652173913043  # 1 - 3/(4m - 1), never used
    df = stats.welch_df(1.5**2, 3, 1.0**2, 5)
    assert abs(df - 3.098712) < 1e-6
    assert abs(sps.t.ppf(0.975, df) - 3.125855) < 1e-6
    with pytest.raises(ValueError):
        stats.hedges_j(1)
    with pytest.raises(ValueError):
        stats.welch_df(1.0, 1, 1.0, 5)


# --------------------------------------------------------------------------- BA (RD-B1, T3, T8, T9)


def test_rd_b1_true_class_strata():
    pred, truth = [0, 0, 1, 1, 0, 0], [1, 0, 1, 1, 0, 1]
    assert stats.balanced_accuracy(pred, truth) == 0.75
    # Strata are the TRUE classes; each replicate draws the positives, then the negatives.
    got = stats.stratified_ba(stats.analysis_rng(3), pred, truth, 2)
    hand = stats.analysis_rng(3)
    hit_pos = np.array([0, 1, 1, 0])  # predictions of the true positives, in input order
    hit_neg = np.array([1, 1])  # correct (predicted 0) for both true negatives
    want = []
    for _ in range(2):
        tpr = hit_pos[hand.integers(0, 4, 4)].mean()
        tnr = hit_neg[hand.integers(0, 2, 2)].mean()
        want.append(0.5 * (tpr + tnr))
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-15)
    # The lower bound is 0.5 under every stream: P*(no true positive drawn) = 1/16 > 0.025.
    streams = [stats.analysis_rng(3)] + [_key_rng(20261118, 900, 3, k) for k in range(9)]
    for rng in streams:
        ba = stats.stratified_ba(rng, pred, truth, frozen.B_MAIN)
        assert stats.pctl(ba, 2.5) == 0.5
        assert abs(np.mean(ba == 0.5) - 0.0625) < 0.01
    # B T9: three more cases whose true-class lower bound is 0.5.
    for pred, truth, ba_full in (
        ([1, 0, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0, 1], 5 / 6),
        ([1, 0, 1, 1, 0, 1, 1], [1, 0, 0, 0, 0, 1, 1], 0.75),
        ([1, 0, 1, 1, 1, 0], [1, 0, 1, 0, 1, 0], 5 / 6),
    ):
        assert abs(stats.balanced_accuracy(pred, truth) - ba_full) < 1e-15
        ba = stats.stratified_ba(stats.analysis_rng(3), pred, truth, frozen.B_MAIN)
        assert stats.pctl(ba, 2.5) == 0.5


def test_stratified_ba_t3_ts_only():
    """B T3 on a TS-only input: the filed TS predictions, elecdev__b3 unresolvable and left out.

    Only a single-domain input reproduces the pinned CI: with more domains, each replicate also
    draws for them (RD-B2), which changes TS's stream. That interleaving is Task 13's.
    """
    filed = {r["cell_id"]: r["h2_predicted_positive"] for r in frozen.load_predictions()}
    benefit_positive = {
        "elecdev__b1": True,
        "elecdev__b2": True,
        "forda__b1": False,
        "forda__b2": True,
        "forda__b3": True,
        "pendigits__b1": False,
        "pendigits__b2": False,
        "pendigits__b3": False,
    }
    cells = sorted(benefit_positive)  # cell_id byte order
    pred = [filed[c] == "true" for c in cells]
    truth = [benefit_positive[c] for c in cells]
    assert stats.balanced_accuracy(pred, truth) == 0.75  # TP = 3 of 4, TN = 3 of 4
    ba = stats.stratified_ba(stats.analysis_rng(3), pred, truth, frozen.B_MAIN)
    lo, hi = stats.pctl(ba, 2.5), stats.pctl(ba, 97.5)
    assert abs(lo - 0.375) < 1e-12 and abs(hi - 1.0) < 1e-12
    # The exact P*(BA* <= 0.5) = P(Binomial(8, 3/4) <= 4) = 0.11382; the MC fraction is near it.
    exact = sum(math.comb(8, j) * 0.75**j * 0.25 ** (8 - j) for j in range(5))
    assert abs(exact - 0.11382) < 1e-5
    assert abs(np.mean(ba <= 0.5) - exact) < 0.015


def test_ba_refuses_an_empty_stratum():
    rng = stats.analysis_rng(3)
    before = rng.bit_generator.state
    with pytest.raises(ValueError, match="both"):
        stats.balanced_accuracy([1, 0, 1], [1, 1, 1])
    with pytest.raises(ValueError, match="both"):
        stats.stratified_ba(rng, [1, 0, 1], [0, 0, 0], 10)
    assert rng.bit_generator.state == before  # an undefined domain draws nothing (RD-B2)
    with pytest.raises(ValueError, match="0 or 1"):
        stats.balanced_accuracy([2, 0], [1, 0])


# --------------------------------------------------------------------------- H3 mean squares


# Digest B s5_h3.py's synthetic 3 x 8 d grid (backbones x datasets), printed with repr.
H3_GRID = [
    [
        1.6694099276646066,
        -0.015390175223740659,
        4.024228344531403,
        -0.18710945167029785,
        2.6682643532310224,
        0.605543505195081,
        0.3733304189728808,
        0.9136259831741091,
    ],
    [
        1.8288857663363627,
        0.8759845685499221,
        -0.08924846369733017,
        1.8394473776764242,
        2.235412405891341,
        -0.5404717170430238,
        2.262310968421969,
        1.0275050980169447,
    ],
    [
        0.4023546595678568,
        0.593006244008803,
        0.7889048949614755,
        -0.21116713443629115,
        0.3434962514366815,
        1.072124126456158,
        2.897669058250552,
        0.6242500719009103,
    ],
]


def test_ems_decomposition_t18():
    """B T18's mean squares, and the zeroing of negative components (reported, not hidden)."""
    d = np.array(H3_GRID)
    out = stats.ems_decomposition(d, 3.089428)  # RD-B5's rejected R1 v̄: every component <= 0
    assert abs(out["ms_b"] - 0.447819) < 1e-6
    assert abs(out["ms_d"] - 1.106164) < 1e-6
    assert abs(out["ms_bc"] - 1.490517) < 1e-6
    assert (out["n_b"], out["n_d"]) == (3, 8)
    assert out["zeroed"] == ("sigma2_b", "sigma2_d", "sigma2_bc")
    assert out["sigma2_b"] == out["sigma2_d"] == out["sigma2_bc"] == 0.0
    assert out["raw"]["sigma2_b"] == pytest.approx((out["ms_b"] - out["ms_bc"]) / 8, abs=1e-15)
    assert out["raw"]["sigma2_d"] == pytest.approx((out["ms_d"] - out["ms_bc"]) / 3, abs=1e-15)
    assert out["raw"]["sigma2_bc"] < 0
    out = stats.ems_decomposition(d, 0.359567)  # RD-B5's v̄
    assert abs(out["sigma2_bc"] - 1.13095) < 1e-5
    assert out["zeroed"] == ("sigma2_b", "sigma2_d")


def test_h3_components_t18():
    """B T18 from its mean squares alone: the shared component-and-zeroing path. On the full
    3 x 8 grid the EMS coefficients are coef_b = n_D = 8 and coef_d = n_B = 3."""
    out = stats.h3_components(0.447819, 1.106164, 1.490517, 3.089428, 8, 3)
    assert out["zeroed"] == ("sigma2_b", "sigma2_d", "sigma2_bc")
    assert out["sigma2_b"] == out["sigma2_d"] == out["sigma2_bc"] == 0.0
    assert out["raw"]["sigma2_b"] == pytest.approx((0.447819 - 1.490517) / 8, abs=1e-15)
    assert out["raw"]["sigma2_d"] == pytest.approx((1.106164 - 1.490517) / 3, abs=1e-15)
    assert out["raw"]["sigma2_bc"] == pytest.approx(1.490517 - 3.089428, abs=1e-15)
    out = stats.h3_components(0.447819, 1.106164, 1.490517, 0.359567, 8, 3)
    assert abs(out["sigma2_bc"] - 1.13095) < 1e-12
    assert out["zeroed"] == ("sigma2_b", "sigma2_d")
    for bad in (
        (-0.1, 1.0, 1.0, 0.0, 8, 3),
        (1.0, 1.0, 1.0, -0.1, 8, 3),
        (1.0, 1.0, 1.0, 0.0, 0.5, 3),
        (1.0, 1.0, 1.0, 0.0, 8, math.nan),
        (1.0, 1.0, 1.0, 0.0, math.inf, 3),
        (1.0, 1.0, 1.0, 0.0, True, 3),
    ):
        with pytest.raises(ValueError):
            stats.h3_components(*bad)


def test_h3_components_real_coefficients():
    """RD-B4 (R-T14b): an unbalanced layout's EMS coefficients are reals, not counts. One cell
    missing from 3 x 8 gives k_B = (23 - 8)/2 = 7.5 and k_D = (23 - 3)/7 = 20/7; the components
    divide by exactly those."""
    out = stats.h3_components(1.0, 0.5, 0.25, 0.05, 7.5, 20 / 7)
    assert out["raw"]["sigma2_b"] == pytest.approx(0.75 / 7.5, abs=1e-15)
    assert out["raw"]["sigma2_d"] == pytest.approx(0.25 * 7 / 20, abs=1e-15)
    assert out["raw"]["sigma2_bc"] == pytest.approx(0.2, abs=1e-15)
    assert out["zeroed"] == ()
    with pytest.raises(TypeError):
        stats.h3_components(1.0, 0.5, 0.25, 0.05)  # no default coefficients


def test_ems_decomposition_uses_h3_components(monkeypatch):
    """One H3 arithmetic path: the grid estimator hands its mean squares to h3_components."""
    calls = []
    real = stats.h3_components

    def spy(*args):
        calls.append(args)
        return real(*args)

    monkeypatch.setattr(stats, "h3_components", spy)
    out = stats.ems_decomposition(np.array(H3_GRID), 0.359567)
    # The balanced coefficients: coef_b = n_D, coef_d = n_B (RD-B4's k_B, k_D on a full grid).
    assert calls == [(out["ms_b"], out["ms_d"], out["ms_bc"], 0.359567, 8, 3)]


def test_ems_decomposition_hand():
    # Additive grid: m + α_b + β_c with no interaction, so MS_BC = 0 and every component is exact.
    alpha, beta = np.array([-1.0, 0.0, 1.0]), np.array([0.0, 2.0, 4.0, 6.0])
    out = stats.ems_decomposition(5.0 + alpha[:, None] + beta[None, :], 0.0)
    assert out["ms_b"] == pytest.approx(4 * 2.0 / 2)  # n_D Σ(α_b)² / (n_B - 1)
    assert out["ms_d"] == pytest.approx(3 * 20.0 / 3)  # n_B Σ(β_c - β̄)² / (n_D - 1)
    assert out["ms_bc"] == pytest.approx(0.0, abs=1e-12)
    assert out["sigma2_b"] == pytest.approx(1.0) and out["sigma2_d"] == pytest.approx(20 / 3)
    with pytest.raises(ValueError):
        stats.ems_decomposition(np.ones((1, 4)), 0.0)


# --------------------------------------------------------------------------- global gate (T13)


def test_disattenuation():
    assert len(stats.SPLITS) == 30
    assert stats.SPLITS[0] == ((0,), (0, 1, 2), (1, 2), (3, 4))
    assert len(set(stats.SPLITS)) == 30
    for a_p, a_s, b_p, b_s in stats.SPLITS:
        # 1P+3S | 2P+2S, disjoint and exhaustive (pr:1902-1908).
        assert (len(a_p), len(a_s), len(b_p), len(b_s)) == (1, 3, 2, 2)
        assert sorted(a_p + b_p) == [0, 1, 2] and sorted(a_s + b_s) == [0, 1, 2, 3, 4]
    assert abs(stats.half_d([72.0], [69.0, 70.4, 68.2]) - 2.514474) < 1e-6
    r_hat = stats.spearman_brown(0.55)
    assert abs(r_hat - 0.709677) < 1e-6
    assert abs(0.5 / math.sqrt(r_hat) - 0.593526) < 1e-6
    assert stats.spearman_brown(0.0) == 0.0
    assert stats.spearman_brown(-1.0) == -math.inf  # R̂ <= 0: "not estimable" (caller's rule)


def test_order_band():
    assert stats.order_band(10_000, 0.025) == (219, 281)
    assert stats.order_band(10_000, 0.10) == (941, 1059)
    with pytest.raises(ValueError):
        stats.order_band(10_000, 2.5)  # a fraction, not a percent


# --------------------------------------------------------------------------- G10


def test_degenerate_denominators():
    # s* = 0: d* = copysign(inf, Δ*), or 0.0 when Δ* = 0 (ranks handle ±inf).
    assert stats.cohen_d(2.0, 0.0) == math.inf
    assert stats.cohen_d(-0.5, 0.0) == -math.inf
    assert stats.cohen_d(0.0, 0.0) == 0.0
    assert stats.cohen_d(-0.0, 0.0) == 0.0
    assert stats.cohen_d(3.0, 1.5) == 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = stats.cohen_d(np.array([1.0, -1.0, 0.0, 3.0]), np.array([0.0, 0.0, 0.0, 2.0]))
    np.testing.assert_array_equal(got, [math.inf, -math.inf, 0.0, 1.5])
    # The split halves go through the same rule; a one-run half needs no ddof=1 variance.
    assert stats.half_d([72.0], [69.0, 69.0, 69.0]) == math.inf
    assert stats.half_d([69.0], [69.0, 69.0, 69.0]) == 0.0
    assert stats.half_d([68.0, 68.0], [69.0, 69.0]) == -math.inf
    # Zero variance in both arms: the Welch df is undefined (the cell is then unresolvable).
    assert math.isnan(stats.welch_df(0.0, 3, 0.0, 5))
    # pctl raises on NaN rather than propagating it, in the input or from inf - inf. R-T11d: it
    # interpolates in the extended reals, so (0, +inf) at q = 75 is +inf (it raised before R-T11d);
    # only neighbours (-inf, +inf) are a true inf - inf, and raise.
    with pytest.raises(ValueError, match="NaN"):
        stats.pctl([0.1, math.nan, 0.3], 50)
    with pytest.raises(ValueError, match="NaN"):
        stats.pctl([-math.inf, math.inf], 75)
    assert stats.pctl([0.0, math.inf], 75) == math.inf
    assert stats.pctl([0.0, math.inf], 25) == math.inf


# --------------------------------------------------------------------------- RD-B9 (Task X10a)

HELPERS = ("at_least", "above", "at_most", "below")  # stats' four tie-aware comparisons
# Untied permutations of range(n) with an exact Spearman of -0.6 against the identity: n = 6 with
# Σd² = 56 (1 - 56/35) and n = 9 with Σd² = 192 (1 - 192/120).
AUDIO_M06 = (2, 4, 5, 3, 1, 0)
TAB_M06 = (2, 6, 8, 7, 5, 4, 3, 1, 0)


def _h1_exact_zero_pools():
    """The Task 29 review's census (its h1zero.py), in integers: every (S_TS, S_AU, S_TAB) on the
    untied Spearman lattices, ρ = 1 - S/120 for n = 9 and 1 - S/35 for n = 6 (S = Σd², even), whose
    exact pooled ρ (9 ρ_TS + 6 ρ_AU + 9 ρ_TAB)/24 is 0, i.e. 63 S_TAB = 63 (240 - S_TS) +
    144 (35 - S_AU). Yields the per-domain ρ as ``stats.spearman`` returns them: an untied ρ is
    one correctly rounded division, ``(120 - S)/120`` in float64."""
    for s_ts in range(0, 241, 2):
        for s_au in range(0, 71, 2):
            num = 63 * (240 - s_ts) + 144 * (35 - s_au)
            if num % 63 == 0 and 0 <= num // 63 <= 240:
                s_tab = num // 63
                yield {
                    "ts": (120 - s_ts) / 120,
                    "audio": (35 - s_au) / 35,
                    "tab": (120 - s_tab) / 120,
                }


def test_rd_b9_ties():
    """RD-B9: |x - θ| <= TIE_EPS counts as x = θ, and the prereg's inequality settles the tie.

    The Task 29 review's H1 knife edge, through the code: ρ_TS = 1, ρ_AU = ρ_TAB = -0.6 pool to
    exactly 0, computed one rounding above it (+3.7e-17), so the raw ``lower <= 0`` of H1's
    falsification clause was False. In its census, 396 of the 582 exact-zero pools compute != 0;
    every one is a tie under the helpers."""
    assert frozen.TIE_EPS == 1e-9
    rho = {
        "ts": stats.spearman(range(9), range(9)),
        "audio": stats.spearman(range(6), AUDIO_M06),
        "tab": stats.spearman(range(9), TAB_M06),
    }
    assert rho == {"ts": 1.0, "audio": -0.6, "tab": -0.6}
    pooled = stats.pooled(rho, frozen.DOMAIN_WEIGHTS)
    assert 0.0 < pooled < 1e-15  # exact 0
    assert not pooled <= 0  # the raw comparison: the hazard RD-B9 closes
    assert stats.at_most(pooled, 0) and stats.at_least(pooled, 0)
    assert not stats.above(pooled, 0) and not stats.below(pooled, 0)

    cases = list(_h1_exact_zero_pools())
    vals = [stats.pooled(r, frozen.DOMAIN_WEIGHTS) for r in cases]
    assert len(cases) == 582
    assert sum(v != 0.0 for v in vals) == 396 and any(v > 0 for v in vals)
    assert max(abs(v) for v in vals) < 1e-15  # float error, far inside the 1e-9 band
    assert all(stats.at_most(v, 0) and stats.at_least(v, 0) for v in vals)
    assert not any(stats.above(v, 0) or stats.below(v, 0) for v in vals)

    # H5's knife edge: an exact Δρ of 0.10 computes as 0.09999999999999998.
    assert 0.6 - 0.5 < 0.10
    assert stats.at_least(0.6 - 0.5, 0.10) and not stats.below(0.6 - 0.5, 0.10)

    # The band: within TIE_EPS is a tie (>= and <= include it, > and < exclude it); past it, not.
    assert stats.at_least(-1e-9, 0) and not stats.at_least(-2e-9, 0)
    assert not stats.above(1e-9, 0) and stats.above(2e-9, 0)
    assert stats.at_most(1e-9, 0) and not stats.at_most(2e-9, 0)
    assert not stats.below(-1e-9, 0) and stats.below(-2e-9, 0)
    assert stats.at_least(0.75, 0.75) and stats.at_most(0.5, 0.5)
    assert not stats.above(0.5, 0.5) and not stats.below(0.5, 0.5)

    # NaN meets no inequality; ±inf compares as itself.
    helpers = [getattr(stats, name) for name in HELPERS]
    for f in helpers:
        assert f(math.nan, 0) is False and f(np.float64(math.nan), 0.5) is False
    assert stats.above(math.inf, 0) and stats.at_least(math.inf, 0)
    assert not stats.at_most(math.inf, 0) and not stats.below(math.inf, 0)
    assert stats.at_most(-math.inf, 0) and stats.below(-math.inf, 0)
    assert not stats.above(-math.inf, 0) and not stats.at_least(-math.inf, 0)

    # Plain, scalar and real: an int or a numpy float is a real; bool, complex, arrays are not.
    assert stats.at_least(np.float64(0.5), 0.5) is True and stats.above(1, 0) is True
    for bad in (True, np.bool_(False), 1j, np.array(0.5), np.array([0.5]), "0.5", None):
        for f in helpers:
            with pytest.raises(TypeError):
                f(bad, 0.5)
            with pytest.raises(TypeError):
                f(0.5, bad)


# --------------------------------------------------------------------------- X10b (exact zeros)


def test_x10b_constant_arm_exact():
    """X10b: a constant vector's mean, SS and variance are exact (ptp == 0 is tested first).

    The mean of n identical floats need not equal them, so the plain forms leave SS ~ 1e-34 on
    identical runs (the Task 29 review: 15% of 3-value and 9% of 5-value cases). Then the d of two
    constant arms was a huge finite number, not ±inf, and Δ = 0 gave an O(1) d instead of 0."""
    rng = _key_rng(20261119)
    n_test = rng.integers(100, 20_001, 10_000)
    a = 100.0 * (rng.integers(0, n_test + 1) / n_test)  # the accuracy lattice k/n_test, in points
    for v in a:
        assert stats.sum_sq([v, v, v]) == 0.0
    for n in (3, 5):
        x = np.repeat(a[:, None], n, axis=1)
        raw = ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        assert (raw != 0.0).sum() > 0  # the hazard: the plain form leaves a residue
        assert (stats.sum_sq(x) == 0.0).all() and (stats.var1(x) == 0.0).all()
        np.testing.assert_array_equal(stats.arm_mean(x), a)
    # A value whose plain 3-mean is off by an ulp, through every primitive.
    v = next(float(u) for u in a if np.full(3, u).mean() != u)
    assert stats.arm_mean([v, v, v]) == v and stats.var1([v, v, v]) == 0.0
    w = 100.0 * (1027 / 2000)  # 51.349999999999994, another lattice point
    assert stats.pooled_sd([v] * 3, [w] * 5) == 0.0 and stats.pooled_sd([v] * 3, [v] * 5) == 0.0
    assert stats.cell_d([v] * 3, [v] * 5) == 0.0
    assert stats.cell_d([v] * 3, [w] * 5) == math.copysign(math.inf, v - w)
    assert stats.cell_d([w] * 3, [v] * 5) == math.copysign(math.inf, w - v)
    # Stacked replicates (runs on the last axis): the same rule, row by row.
    p = np.array([[v] * 3, [v] * 3, [v, v, w]])
    s = np.array([[v] * 5, [w] * 5, [w] * 5])
    got = stats.cell_d(p, s)
    assert got[0] == 0.0 and got[1] == math.copysign(math.inf, v - w) and math.isfinite(got[2])
    assert stats.pooled_sd(p, s)[2] == math.sqrt(stats.sum_sq([v, v, w]) / 6)
    with pytest.raises(ValueError):
        stats.var1([v])
    with pytest.raises(ValueError):
        stats.arm_mean([])
    with pytest.raises(ValueError):
        stats.sum_sq(np.float64(v))


def test_x10b_non_constant_bit_identical():
    """X10b's bit-identity guarantee: on a non-constant row, arm_mean, sum_sq and var1 are exactly
    the plain ``x.mean(axis=-1)``, ``((x - mean)**2).sum(axis=-1)`` and ``np.var(ddof=1)`` that
    benefit and confirm used before, so no pinned bootstrap moves; only constant rows change."""
    rng = _key_rng(7)
    for shape in ((10_000,), (3,), (5,), (2_000, 3), (2_000, 5), (7, 4, 3)):
        x = 100.0 * (rng.integers(1_000, 1_900, shape) / 2000)
        x[..., 0] = x[..., 1] + 0.05  # no row is constant
        np.testing.assert_array_equal(stats.arm_mean(x), x.mean(axis=-1))
        np.testing.assert_array_equal(
            stats.sum_sq(x), ((x - x.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1)
        )
        np.testing.assert_array_equal(stats.var1(x), np.var(x, axis=-1, ddof=1))
        if x.ndim == 1:  # benefit's old 1-D calls: np.var / np.std over the whole vector
            assert stats.var1(x) == float(np.var(x, ddof=1))
            assert math.sqrt(stats.var1(x)) == float(np.std(x, ddof=1))
            assert stats.arm_mean(x) == float(x.mean())
    # A stack mixing constant and non-constant rows changes the constant rows only.
    x = np.array([[71.2, 71.2, 71.2], [71.2, 71.45, 71.05], [51.349999999999994] * 3])
    np.testing.assert_array_equal(stats.arm_mean(x), [71.2, x[1].mean(), 51.349999999999994])
    assert stats.sum_sq(x)[1] == ((x[1] - x[1].mean()) ** 2).sum()
    assert stats.sum_sq(x)[0] == stats.sum_sq(x)[2] == 0.0


# --------------------------------------------------------------------------- X10c (one cell d)

ANALYSIS_DIR = Path(stats.__file__).parent
_D_PRIMITIVES = ("pooled_sd", "cohen_d")


def _references_by_function(source: str, names: tuple[str, ...]) -> set[tuple[str, str]]:
    """``{(innermost enclosing def, name)}`` for every reference to one of ``names`` in
    ``source``: a bare name, an attribute (``stats.cohen_d``), an import of it (``from ..stats
    import pooled_sd as psd``: the alias, so a renamed binding is still seen) or a ``getattr``
    whose name is a constant (``getattr(stats, "cohen_d")``). A ``def`` of the name is not a
    reference; neither is any other string or a docstring."""
    found: set[tuple[str, str]] = set()

    def visit(node: ast.AST, fn: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, child.name)
                continue
            if isinstance(child, ast.Name) and child.id in names:
                found.add((fn, child.id))
            elif isinstance(child, ast.Attribute) and child.attr in names:
                found.add((fn, child.attr))
            elif isinstance(child, ast.alias) and child.name in names:
                found.add((fn, child.name))
            elif (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "getattr"
            ):
                for arg in child.args[1:2]:
                    if isinstance(arg, ast.Constant) and arg.value in names:
                        found.add((fn, arg.value))
            visit(child, fn)

    visit(ast.parse(source), "<module>")
    return found


def test_x10c_reference_detector():
    src = (
        "def cohen_d(x):\n"
        "    '''cohen_d and pooled_sd, in a docstring'''\n"
        "    return x\n"
        "\n"
        "def f():\n"
        "    def g():\n"
        "        return pooled_sd()\n"
        "    return stats.cohen_d(1)\n"
        "\n"
        "def h():\n"
        "    from jepa_mu.analysis.stats import pooled_sd as psd\n"
        "    return psd()\n"
        "\n"
        "def k(name):\n"
        "    return getattr(stats, 'cohen_d', None)(1) + getattr(stats, name)(2)\n"
        "\n"
        "from jepa_mu.analysis.stats import cohen_d as cd\n"
        "from jepa_mu.analysis import stats as pooled\n"
        "y = 'pooled_sd'\n"
    )
    assert _references_by_function(src, _D_PRIMITIVES) == {
        ("f", "cohen_d"),
        ("g", "pooled_sd"),
        ("h", "pooled_sd"),  # an import alias (``as psd``) names the primitive it binds
        ("k", "cohen_d"),  # getattr with the name as a constant
        ("<module>", "cohen_d"),
    }


def test_x10c_cell_d_single_home():
    """X10c / R-X10d (X0.2): a (resampled) cell's Δ, s_pooled and d have one implementation,
    ``stats.cell_parts``.

    Across every analysis module (a glob, so the H3-H5 modules are covered the day they land),
    ``pooled_sd`` and ``cohen_d`` are used only inside ``stats.cell_parts``. ``cell_d`` (its d)
    is used by ``half_d`` and confirm's H1 replicates, and ``benefit`` takes the point estimate
    and its bootstrap replicates from ``cell_parts``."""
    files = sorted(ANALYSIS_DIR.glob("*.py"))
    assert {"stats.py", "benefit.py", "confirm.py"} <= {p.name for p in files}
    uses = {p.name: _references_by_function(p.read_text("utf-8"), _D_PRIMITIVES) for p in files}
    assert uses.pop("stats.py") == {("cell_parts", "pooled_sd"), ("cell_parts", "cohen_d")}
    assert {name: refs for name, refs in uses.items() if refs} == {}
    src = {p.name: p.read_text("utf-8") for p in files}
    assert _references_by_function(src["stats.py"], ("cell_parts", "cell_d")) == {
        ("cell_d", "cell_parts"),
        ("half_d", "cell_d"),
    }
    assert _references_by_function(src["confirm.py"], ("cell_d",)) == {("_replicate_rho", "cell_d")}
    assert _references_by_function(src["benefit.py"], ("cell_parts", "cell_d")) == {
        ("_point", "cell_parts"),
        ("cell_benefit", "cell_parts"),
    }


def test_r_x10d_cell_parts():
    """R-X10d: ``cell_parts`` is (Δ, s_pooled, d), scalar floats for 1-D runs and (B,) arrays for
    a (B, n) stack, and its s_pooled tells s* = 0 from s* > 0 where d alone cannot (Δ* = 0)."""
    assert " ".join(stats.cell_parts.__doc__.split()).startswith(
        "The one Δ, s_pooled and d of a (resampled) cell: H1 (via cell_d), H3/H4 (secondary), H5"
        " (robustness) and benefit all call this."
    )
    p, s = np.array([71.2, 71.45, 71.05]), np.array([70.9, 71.3, 70.6])
    delta, sd, d = stats.cell_parts(p, s)
    assert all(type(v) is float for v in (delta, sd, d))
    assert delta == p.mean() - s.mean()
    assert sd == math.sqrt((((p - p.mean()) ** 2).sum() + ((s - s.mean()) ** 2).sum()) / 4)
    assert d == delta / sd == stats.cell_d(p, s)
    # Δ* = 0 twice: equal constant arms (s* = 0), and equal non-constant arms (s* > 0).
    reps = np.array([[71.2] * 3, [71.0, 71.2, 71.4]])
    delta, sd, d = stats.cell_parts(reps, reps)
    assert delta.shape == sd.shape == d.shape == (2,)
    np.testing.assert_array_equal(delta, [0.0, 0.0])
    np.testing.assert_array_equal(d, [0.0, 0.0])  # d cannot tell the two apart ...
    assert sd[0] == 0.0 < sd[1]  # ... s_pooled can, so H3 can discard the s* = 0 replicate
    np.testing.assert_array_equal(stats.cell_d(reps, reps), d)
    with pytest.raises(ValueError, match="run axes must be last"):
        stats.cell_parts(reps, reps[0])
