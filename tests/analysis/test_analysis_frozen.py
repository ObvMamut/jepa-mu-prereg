"""Frozen thresholds, θ*, T_b, the predictions loader and the readings registry (plan Task 1).

``test_thresholds_parse_from_prereg`` follows ``tests/test_prereg.py``: it parses the numbers out
of ``prereg/preregistration.md`` at run time and never holds the prereg text itself, so an edit
to either side fails it. Every pattern is anchored on the surrounding words, so a sentence
that moves or changes does not match a stray number.
"""

import csv
import io
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from jepa_mu.analysis import confirm, frozen, secondary
from jepa_mu.eval import protocol

REPO = Path(__file__).resolve().parents[2]
PREREG = REPO / "prereg" / "preregistration.md"
PREDICTIONS = REPO / "prereg" / "predictions-v1.csv"
HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", HTML_COMMENT.sub("", text))


def _between(text: str, start: str, end: str) -> str:
    """The text from the one line starting ``start`` to the next line starting ``end``."""
    lines = HTML_COMMENT.sub("", text).splitlines(keepends=True)
    first = [i for i, line in enumerate(lines) if line.startswith(start)]
    assert len(first) == 1, f"expected one {start!r} heading, found {len(first)}"
    body = lines[first[0] + 1 :]
    stop = [i for i, line in enumerate(body) if line.startswith(end)]
    assert stop, f"no {end!r} heading after {start!r}"
    return "".join(body[: stop[0]])


def _one(pattern: str, text: str) -> str:
    found = re.findall(pattern, text)
    assert len(found) == 1, f"{pattern!r}: expected one match, found {found}"
    return found[0]


def _predictions() -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(PREDICTIONS.read_text(encoding="utf-8"))))


# --------------------------------------------------------------------------- thresholds


def test_thresholds_parse_from_prereg():
    text = PREREG.read_text(encoding="utf-8")
    s5_raw = _between(text, "## 5. Thresholds", "## 6. ")
    h = {n: _norm(_between(s5_raw + "\n### H9\n", f"### H{n}", "### H")) for n in (1, 2, 3, 4, 5)}
    s5 = _norm(s5_raw)

    # H1 (§5): rho_dom >= +0.5 in >= 2 of 3 domains; the global gate's ">= 0.7".
    assert frozen.H1_RHO_DOM == float(_one(r"≥ \+(\d\.\d+) in ≥ 2 of 3 domains", h[1]))
    assert frozen.GLOBAL_RHO == float(
        _one(r"global cross-domain Spearman and its ≥ (\d\.\d+) gate", h[1])
    )

    # H2 (§5): balanced accuracy >= 0.75; the CI "includes 0.5"; >= 6 resolvable cells per
    # domain; "< 12 of 24 cells are sign-resolvable" is underpowered.
    assert frozen.H2_BA == float(_one(r"balanced\*\* sign accuracy ≥ (\d\.\d+)", h[2]))
    assert frozen.H2_FALSIFY_LB == float(
        _one(r"alanced accuracy's 95% CI includes (\d\.\d+) in ≥ 2 domains", h[2])
    )
    assert frozen.H2_MIN_SCORED == int(_one(r"in each domain with ≥ (\d+) resolvable cells", h[2]))
    assert frozen.H2_MIN_RESOLVABLE == int(_one(r"< (\d+) of 24 cells are sign-resolvable", h[2]))

    # H3 (§5): main effects >= 60% of non-seed variance (also "passes at >= 0.60").
    assert (
        frozen.H3_SHARE
        == int(_one(r"jointly account for ≥ (\d+)% of non-seed variance", h[3])) / 100
    )
    assert frozen.H3_SHARE == float(_one(r"it passes at ≥ (\d\.\d+), and the falsifying", s5))

    # H4 (§5): L1 holds at rho >= +0.7, fails below 0.4; mediation margin 0.1.
    assert frozen.H4_HOLD == float(_one(r"early-rank slope\) ≥ \+(\d\.\d+) in all 3 domains", h[4]))
    assert frozen.H4_FAIL == float(_one(r"L1 fails in a domain \(ρ < (\d\.\d+) or CI", h[4]))
    assert frozen.H4_MED_MARGIN == float(_one(r"≥ \|ρ\(μ, d\)\| − (\d\.\d+) \(μ should", h[4]))

    # H5 (§5): beats each control by >= 0.10.
    assert frozen.H5_MARGIN == float(_one(r"by ≥ (\d\.\d+) \(paired bootstrap", h[5]))

    # The domain counts the captions also print (review M1.1 of 88fc3ff). confirm.MIN_DOMAINS
    # is H1's pass and falsification count, H2's falsification count and H2's scored-domain
    # minimum; secondary.H3_MIN_ORDER_DOMAINS is H3(b)'s match and mismatch count.
    assert confirm.MIN_DOMAINS == int(_one(r"≥ \+\d\.\d+ in ≥ (\d) of 3 domains", h[1]))
    assert confirm.MIN_DOMAINS == int(_one(r"ρ_dom ≤ 0 in at least (\d) of the 3", h[1]))
    assert confirm.MIN_DOMAINS == int(
        _one(r"alanced accuracy's 95% CI includes \d\.\d+ in ≥ (\d) domains", h[2])
    )
    assert confirm.MIN_DOMAINS == int(_one(r"H2 needs at least (\d) scored domains", h[2]))
    assert secondary.H3_MIN_ORDER_DOMAINS == int(_one(r"chance 1/6\) in ≥ (\d) of 3 domains", h[3]))
    assert secondary.H3_MIN_ORDER_DOMAINS == int(
        _one(r"mismatch in ≥ (\d) domains while H1 holds", h[3])
    )

    # θ* (§6.1), in table order (which is DOMAIN_ORDER).
    s61 = _norm(_between(text, "### 6.1 ", "### 6.2 "))
    rows = re.findall(r"\| `(ts|audio|tab)` \| \*\*(\d\.\d+)\*\* \|", s61)
    assert [d for d, _ in rows] == list(frozen.DOMAIN_ORDER)
    assert {d: float(v) for d, v in rows} == frozen.THETA_STAR

    # §10.6: B, the H3 B, the pooling weights, the analysis namespace and ids.
    s106 = _norm(_between(text, "### 10.6 ", "### 10.7 "))
    b_main, b_h3 = re.findall(r"B = ([\d,]+), except B = ([\d,]+) for H3", s106)[0]
    assert frozen.B_MAIN == int(b_main.replace(",", ""))
    assert frozen.B_H3 == int(b_h3.replace(",", ""))
    w = re.findall(r"ρ_pooled = \((\d+)·ρ_TS \+ (\d+)·ρ_AU \+ (\d+)·ρ_TAB\)/(\d+),", s106)
    assert [tuple(map(int, x)) for x in w] == [(9, 6, 9, 24)]
    assert [frozen.DOMAIN_WEIGHTS[d] for d in frozen.DOMAIN_ORDER] == [9, 6, 9]
    assert protocol.ANALYSIS_NS == int(
        _one(r"SeedSequence\(\[20261118, (\d+), analysis_id\]\)", s106)
    )
    assert set(frozen.AID) == {"cell", "h1", "h2", "h3", "h4", "h5", "frac_eq", "audit", "anchor"}
    assert sorted(frozen.AID.values()) == list(range(1, 10))
    table = dict(re.findall(r"\| (\d) \| ([^|]+) \|", s106))
    said = {
        "cell": "per-cell two-stage bootstrap",
        "h1": "H1's nested cluster bootstrap",
        "h2": "H2's stratified bootstrap",
        "h3": "H3's full-pipeline bootstrap",
        "h4": "H4's links",
        "h5": "H5's paired bootstrap",
        "frac_eq": "frac_unstable_eq",
        "audit": "retrieval audit's permutation null",
        "anchor": "anchor-OK CI",
    }
    assert {k: v for k, v in frozen.AID.items()} == {
        k: int(i) for k, words in said.items() for i, row in table.items() if words in row
    }

    # T_b (§7, predictions-v1.csv): pred_factor_scalar per backbone, one value each.
    tb: dict[str, set[str]] = {}
    for row in _predictions():
        tb.setdefault(row["backbone"], set()).add(row["pred_factor_scalar"])
    assert {b: {float(v) for v in vs} for b, vs in tb.items()} == {
        b: {v} for b, v in frozen.T_B.items()
    }


def test_protocol_constants_are_frozen_values():
    # The values the plan fixes (A1, G-A17); a change is an amendment, not a refactor.
    assert protocol.KNN_KS == (10, 20, 200)
    assert (protocol.KNN_TAU, protocol.KNN_CHUNK) == (0.07, 1024)
    assert protocol.AUDIT_MASK_SEEDS == (1001, 1002)
    assert (protocol.AUDIT_N_PERM, protocol.AUDIT_PCTL, protocol.AUDIT_BATCH) == (1000, 99.9, 256)
    assert (protocol.ATT_QUERIES, protocol.ATT_HEADS) == (4, 4)
    assert (protocol.ATT_QUERY_STD, protocol.ATT_LN_EPS) == (0.02, 1e-5)
    assert protocol.EXTRACT_BATCH == 512
    assert protocol.CPU_PROBE_THREADS == 4
    assert protocol.ANALYSIS_NS == 900


# --------------------------------------------------------------------------- predictions


def test_load_predictions_sha_checked(tmp_path):
    rows = frozen.load_predictions()
    assert len(rows) == 77
    assert Counter(r["role"] for r in rows) == {
        "primary": 24,
        "alternate": 33,
        "anchor": 3,
        "smoke": 17,
    }
    assert rows == _predictions()

    raw = bytearray(PREDICTIONS.read_bytes())
    raw[-3] ^= 0x01  # one byte, inside the last row
    bad = tmp_path / "predictions-v1.csv"
    bad.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sha256"):
        frozen.load_predictions(bad)

    good = tmp_path / "copy.csv"
    good.write_bytes(PREDICTIONS.read_bytes())
    assert frozen.load_predictions(good) == rows  # the check is on the bytes, not the path


def test_load_predictions_refuses_a_manifest_without_the_entry(tmp_path, monkeypatch):
    manifest = tmp_path / "MANIFEST-v1.sha256"
    manifest.write_text("0" * 64 + "  prereg/other.csv\n", encoding="utf-8")
    monkeypatch.setattr(frozen, "MANIFEST", manifest)
    with pytest.raises(ValueError, match="predictions-v1.csv"):
        frozen.load_predictions()


# --------------------------------------------------------------------------- theta*


def test_theta_star_reproduces_filed():
    rows = frozen.load_predictions()
    primary = [r for r in rows if r["role"] == "primary"]
    for dom in frozen.DOMAIN_ORDER:
        fracs = np.asarray([float(r["frac_unstable"]) for r in primary if r["domain"] == dom])
        assert len(fracs) == frozen.DOMAIN_WEIGHTS[dom]
        median = float(np.median(fracs))
        if dom == "audio":
            # The mean of the 3rd and 4th values: 0.9992267688115 in float64; the filed value is
            # its 12-dp print. Equal to within one print digit, and the same classes (below).
            assert median == pytest.approx(0.9992267688115, abs=1e-15)
            assert abs(median - frozen.THETA_STAR[dom]) < 1e-12
        else:
            assert median == frozen.THETA_STAR[dom]

    # No row, alternates and smoke included, disagrees with its filed class, under either theta.
    mismatches = 0
    medians = {
        d: float(np.median([float(r["frac_unstable"]) for r in primary if r["domain"] == d]))
        for d in frozen.DOMAIN_ORDER
    }
    for r in rows:
        if r["domain"] not in frozen.THETA_STAR:
            assert r["theta_star_domain"] == "" and r["h2_predicted_positive"] == "", r["cell_id"]
            continue
        filed = r["h2_predicted_positive"] == "true"
        f = float(r["frac_unstable"])
        mismatches += (f >= frozen.THETA_STAR[r["domain"]]) != filed
        mismatches += (f >= medians[r["domain"]]) != filed
    assert mismatches == 0
    assert sum(r["domain"] in frozen.THETA_STAR for r in rows) == 57  # 24 primary + 33 alternate

    anchors = [r for r in rows if r["domain"] == "anchor"]
    assert len(anchors) == 20  # 3 anchor + 17 smoke
    assert all(r["theta_star_domain"] == "" and r["h2_predicted_positive"] == "" for r in anchors)

    positives = {
        d: sum(r["h2_predicted_positive"] == "true" for r in primary if r["domain"] == d)
        for d in frozen.DOMAIN_ORDER
    }
    assert positives == {"ts": 5, "audio": 3, "tab": 5}


# --------------------------------------------------------------------------- readings

EXPECTED_READINGS = {
    # rid: (owners under src/jepa_mu/, stakes)
    "RD-A2": (("eval/retrieval_audit.py",), "interpretation"),
    "RD-A3": (("eval/rows.py", "analysis/benefit.py", "analysis/results_io.py"), "interpretation"),
    "RD-A4": (("eval/retrieval_audit.py",), "interpretation"),
    "RD-A7": (("eval/attentive.py",), "interpretation"),
    "RD-A8": (("eval/stage.py", "eval/rows.py", "analysis/results_io.py"), "values"),
    "RD-A9": (("eval/retrieval_audit.py",), "interpretation"),
    "RD-B1": (("analysis/stats.py", "analysis/confirm.py"), "verdict"),
    "RD-B2": (
        (
            "analysis/stats.py",
            "analysis/confirm.py",
            "analysis/secondary.py",
            "analysis/robustness.py",
        ),
        "verdict",
    ),
    "RD-B3": (("analysis/stats.py",), "verdict"),
    "RD-B4": (
        (
            "analysis/benefit.py",
            "analysis/confirm.py",
            "analysis/secondary.py",
            "analysis/robustness.py",
        ),
        "verdict",
    ),
    "RD-B5": (("analysis/benefit.py", "analysis/secondary.py"), "secondary"),
    "RD-B6": (("analysis/secondary.py",), "secondary"),
    "RD-B7": (("analysis/secondary.py", "analysis/scorecard.py"), "secondary"),
    "RD-B8": (("analysis/robustness.py",), "secondary"),
    # Task X10a (controller ruling, from the Task 29 review): the tie rule at every threshold.
    "RD-B9": (
        (
            "analysis/stats.py",
            "analysis/confirm.py",
            "analysis/benefit.py",
            "analysis/secondary.py",
            "analysis/robustness.py",
        ),
        "verdict",
    ),
    # Task 20 fix round 1 (R-T20b): the decision tree's rows, read once in the scorecard.
    "RD-B10": (("analysis/scorecard.py",), "interpretation"),
    "RD-C1": ((), "seed"),
    "RD-C2": (
        (
            "train/loop.py",
            "analysis/results_io.py",
            "eval/rows.py",
            "analysis/benefit.py",
        ),
        "bookkeeping",
    ),
    "RD-C3": (("runner/sweep.py",), "bookkeeping"),
    "RD-C4": (("runner/sweep.py", "runner/grid.py"), "bookkeeping"),
    "RD-C5": (("runner/grid.py",), "bookkeeping"),
    # Task X12 (controller cross-task): the executors of ladder items 1 and 2.
    "RD-C6": (("analysis/results_io.py", "runner/grid.py", "runner/resolve.py"), "bookkeeping"),
    "RD-D1": (("analysis/g3_cost.py",), "g3"),
    "RD-D2": (("analysis/g3_cost.py",), "g3"),
    "RD-D3": (("analysis/g3_cost.py",), "g3"),
    "RD-D4": (("analysis/g3_cost.py",), "g3"),
    "RD-D5": (("runner/plan.py", "runner/grid.py"), "seed"),
    "RD-D6": (("analysis/p1.py",), "g3"),
    "RD-D7": (("runner/p1.py",), "g3"),
    "RD-D8": (("runner/budget.py",), "g3"),
}


# The digest gap each reading comes from (the tags repeat across digests, so the letter leads).
GAPS = {
    **{f"RD-A{n}": f"A G-A{n}" for n in (2, 3, 4, 7, 8, 9)},
    **{f"RD-B{n}": f"B G{n}" for n in range(1, 9)},
    # RD-B9 has no digest gap of its own: it amends B §6 T14 ("floating point at the thresholds"),
    # whose exact-landing guarantee the Task 29 review showed fails for pooled and tied values.
    "RD-B9": "B T14",
    # RD-B10 has no digest gap either: it reads B R28's tree rows (05:1320-1327) field by field.
    "RD-B10": "B R28",
    **{f"RD-C{n}": f"C G-{n}" for n in range(1, 6)},
    # RD-C6 executes C G-15's ladder (05 section 5.6) items 1 and 2, as drop_continuation item 3.
    "RD-C6": "C G-15",
    **{f"RD-D{n}": f"D G-{n}" for n in range(1, 9)},
}


def test_readings_registry_complete():
    # The 27 readings of the plan, plus RD-B9 (Task X10a, filed after the Task 29 review),
    # RD-B10 (Task 20 fix round 1, the tree rows) and RD-C6 (Task X12, ladder items 1 and 2).
    assert len(EXPECTED_READINGS) == len(GAPS) == 30
    assert list(frozen.READINGS) == sorted(EXPECTED_READINGS)
    for rid, r in frozen.READINGS.items():
        owners, stakes = EXPECTED_READINGS[rid]
        assert r.rid == rid
        assert r.owners == owners, rid
        assert r.stakes == stakes, rid
        assert r.gap == GAPS[rid], rid
        assert r.question.strip() and r.reading.strip(), rid
        assert "?" in r.question, rid
        assert (r.superseded_by is not None) == (rid == "RD-C1"), rid
    assert frozen.READINGS["RD-C1"].superseded_by == "RD-D5"


def test_readings_keep_their_pinned_detail():
    """Condensing a filed reading once dropped pinned numbers; each phrase below is one the
    digest's ruling fixes (digest B G2, D G-1, B G7, B G3), so losing it fails here."""
    pinned = {
        # B G2: the draw order, its scope and the report-only band.
        "RD-B2": [
            "integers(0,3,3)",
            "integers(0,3,(3,3))",
            "integers(0,5,5)",
            "integers(0,3,(5,3))",
            "Ids 2, 5, 6 and 7",
            "integers(0,n_ds,n_ds)",
            "Id 4 (H3)",
            "Id 3 (H2)",
            "integers(0,n,n)",
            "Id 9",
            "same `ip`",
            "[219, 281]",
            "[941, 1059]",
        ],
        # D G-1: the wall conversion with the thermal discount, and the censored case.
        "RD-D1": [
            "S_epoch_wall(dataset, family)/D",
            "cap_S_proj_wall",
            "shape pass",
            "0.25 x",
            # R-T18b: the SC-B/C wall ratio is rescaled to the variant (ASCII, as every reading).
            (
                "ratio_v = ratio_pilot x (epoch_wall(v, b1, sup) / epoch_wall(sc35, b1, sup)) / "
                "(spe_v / spe_sc35)"
            ),
            # R-T18c/R-T18e: every S child pays one launch, the measured mean.
            "Every S final and every S sweep point also pays one per-child `launch_s`",
            "the mean, as measured",
        ],
        "RD-B3": ["ids 2 to 7"],
        # B G4 with R-T13a: the replicate's weights are its own resampled cell counts.
        "RD-B4": [
            "The weights count the cells used",
            (
                "In a bootstrap replicate each domain's weight is the number of complete cells "
                "that replicate resampled for it."
            ),
            # R-T14b: unbalanced H3 by Henderson's method III, with its exact EMS coefficients.
            "Henderson's method III, 'fitting constants'",
            "k_B = (N − n_D)/(n_B − 1) and k_D = (N − n_B)/(n_D − 1)",
            "On a full grid, k_B = n_D and k_D = n_B, which is the filed formula.",
            "With one cell missing from 3 × 8, k_B = 7.5 and k_D = 20/7.",
        ],
        # X0.3: the unfiled edge cases, now in the reading text.
        "RD-B6": [
            (
                "H3b is undefined (meets neither clause) when a backbone has no usable cell in a "
                "domain."
            ),
        ],
        "RD-B7": [
            "per domain",
            "consistently beats",
            "at least 2 informative domains",
            (
                "An L1/L2 link with ρ ≥ 0.4 but no defined replicate is undefined (meets neither "
                "hold nor fail)."
            ),
            "Mediation is undefined when ρ(μ, d) is NaN.",
            "Mediation is also undefined when ρ(slope, d) is NaN.",  # Task 14 fix round 2
            (
                "else scoping_null if L1 fails in any domain, else mechanism_null, else "
                "not_supported; `localizing` is reported in every case, including under pass."
            ),
        ],
        # Task X10a: the tolerance, the tie sides, the exact counts and the disclosure.
        "RD-B9": [
            "treats |x − θ| ≤ 1e-9 as x = θ",
            "(≥ and ≤ include it; > and < exclude it)",
            "The tolerance moves no threshold",
            "Integer counts compare exactly.",
            "Engineering pin; disclosed in the scorecard header.",
        ],
        # R-T20b: every row's condition, H5's two non-pass verdicts in row 4, and the disclosure.
        "RD-B10": [
            "row 1 iff some domain's L1 fails and anchor OK is true",
            "row 2 iff some domain's H4 localizing call is mechanism_null",
            "row 3 iff H1 and H2 pass and H5 passes",
            "row 4 iff H1 and H2 pass and H5 does not pass (falsified or not supported)",
            "naming the control(s) that decided it",
            "row 5 iff not both H1 and H2 pass (pr:1944)",
            "row 6 iff H3 is interaction-dominated",
            "Rows are not exclusive and are listed in the table's order.",
            "Engineering reading; disclosed in the scorecard.",
            # Fix round 2 (N1, N2): the anchor rule.
            "the b3 anchor with no rows counts as dropped (ladder item 1, 05:1330)",
            (
                "an anchor with rows but missing its 3 slopes makes anchor OK not evaluable, so "
                "row 1 does not hold"
            ),
            "a final scorecard without b1 rows is refused",
        ],
        # Task X12: the two executors' rules, as the brief states them.
        "RD-C6": [
            "Item 1 is refused once any b3-anchor run has started",
            "Item 2 re-emits only the Arm P seed-0 finals not yet started",
            "`eval.attentive: false` is legal only on an Arm P seed-0 final, at amendment >= 2",
            "absent means true",
            "never a flag file",
            "moved to the amendment's record, never deleted",
        ],
        "RD-A7": ["84,771", "367,204", "normal_(0, 0.02)", "xavier_uniform_", "kaiming_uniform_"],
        # D G-4, with R-T18c-e: every charged row-13 term is stated.
        "RD-D4": [
            "296",
            "260",
            "n_train/45,000",
            "1.5-3.5 h",
            "priced at the 2.5 h midpoint, 1/24 on each grid cell's P seed-0 primary",
            "0.05 h over the 78 P runs",
            "plus `load_s`",
            "one `launch_s` (R-T18c/R-T18e, the mean, as measured) per Arm R child, 3 per grid cell",
            "extraction, `load_s`, the audit views, the attentive fits and the Arm R launches",
        ],
        "RD-D6": ["2,400", "3,600", "/ D"],
        "RD-D8": ["240 h", "300 h"],
    }
    for rid, phrases in pinned.items():
        text = frozen.READINGS[rid].reading
        missing = [p for p in phrases if p not in text]
        assert not missing, f"{rid} lost pinned text: {missing}"


def test_readings_registry_is_immutable():
    with pytest.raises(TypeError):
        frozen.READINGS["RD-X9"] = frozen.READINGS["RD-A2"]  # type: ignore[index]
    with pytest.raises(AttributeError):
        frozen.READINGS["RD-A2"].rid = "x"  # type: ignore[misc]
