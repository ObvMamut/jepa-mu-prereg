"""Black-box comparison: clean-room oracle vs production jepa_mu.data.tokenizers.

Production is touched only through spec_for, tokenize, flatten, coord_token_index,
TOKENIZER_SPECS (plus the attributes of the objects they return).
"""

from __future__ import annotations

import copy
import json
import sys
import traceback

import numpy as np

sys.path.insert(0, "/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/"
                   "f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/cleanroom-tok")
import oracle_tok as O  # noqa: E402
import jepa_mu.data.tokenizers as P  # noqa: E402

RESULTS: list[dict] = []
NOTES: list[str] = []


def note(s: str) -> None:
    NOTES.append(s)
    print("NOTE:", s)


def prod_tokenize(spec, x, cat):
    """Find the calling convention for tabular input without reading source."""
    if cat is None:
        return P.tokenize(spec, x), "x"
    errs = []
    for label, arg in (("mapping{x,cat}", {"x": x, "cat": cat}), ("tuple(x,cat)", (x, cat))):
        try:
            return P.tokenize(spec, arg), label
        except Exception as e:  # noqa: BLE001 - probing a black box
            errs.append(f"{label}: {type(e).__name__}: {e}")
    raise RuntimeError("no tabular calling convention worked: " + " | ".join(errs))


def cmp_arrays(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a)
    b = np.asarray(b)
    r = {"shape": (a.shape == b.shape), "dtype": (a.dtype == b.dtype),
         "a_dtype": str(a.dtype), "b_dtype": str(b.dtype),
         "a_shape": a.shape, "b_shape": b.shape}
    r["bytes"] = bool(r["shape"] and r["dtype"] and
                      np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())
    r["bytes_cast"] = bool(r["shape"] and
                           np.ascontiguousarray(a.astype(b.dtype)).tobytes() ==
                           np.ascontiguousarray(b).tobytes())
    if r["shape"]:
        with np.errstate(all="ignore"):
            aa, bb = a.astype(np.float64), b.astype(np.float64)
            r["values_equal"] = bool(np.array_equal(aa, bb, equal_nan=True))
            if not r["values_equal"]:
                diff = np.argwhere(~((aa == bb) | (np.isnan(aa) & np.isnan(bb))))
                r["first_diff"] = diff[:5].tolist()
                r["n_diff"] = int(diff.shape[0])
    else:
        r["values_equal"] = False
    return r


def run_case(slug: str, label: str, osp, psp, x, cat):
    rec = {"slug": slug, "case": label}
    x_before = np.array(x, copy=True)
    try:
        otok, ovalid = O.tokenize(osp, x, cat)
        oflat = O.flatten(osp, otok, ovalid)
    except Exception as e:  # noqa: BLE001
        rec["oracle_error"] = f"{type(e).__name__}: {e}"
        otok = oflat = None
    try:
        ptk, conv = prod_tokenize(psp, x, cat)
        pflat = P.flatten(ptk)
        rec["conv"] = conv
    except Exception as e:  # noqa: BLE001
        rec["prod_error"] = f"{type(e).__name__}: {e}"
        ptk = pflat = None
    if oflat is not None and pflat is not None:
        rec["flatten"] = cmp_arrays(oflat, pflat)
        rec["tokens"] = cmp_arrays(otok, ptk.values)
        rec["tok_width"] = bool(np.array_equal(np.asarray(osp.widths), ptk.width))
        rec["tok_width_dtype"] = str(ptk.width.dtype)
        # padded region of production's values must be exactly zero for the comparison of
        # tokens to be meaningful; record it separately
        pv = np.asarray(ptk.values)
        pad = ~ovalid
        if pv.shape[1:] == pad.shape:
            rec["prod_pad_all_zero"] = bool((pv[:, pad] == 0).all())
        rec["match"] = bool(rec["flatten"]["bytes"])
        rec["match_cast"] = bool(rec["flatten"]["bytes_cast"] and rec["tokens"]["bytes_cast"]
                                 and rec["tok_width"])
        rec["prod_flat_dtype"] = str(pflat.dtype)
        rec["prod_tok_dtype"] = str(pv.dtype)
        rec["input_unchanged"] = bool(np.array_equal(x, x_before, equal_nan=True))
    else:
        rec["match"] = ("oracle_error" in rec) and ("prod_error" in rec)  # both refuse
        rec["match_cast"] = rec["match"]
    RESULTS.append(rec)
    flag = ("OK " if rec["match"] else ("OKc" if rec["match_cast"] else "XX "))
    extra = ""
    if "flatten" in rec and not rec["match"]:
        extra = json.dumps({k: rec["flatten"][k] for k in rec["flatten"]
                            if k in ("dtype", "a_dtype", "b_dtype", "values_equal",
                                     "first_diff", "n_diff", "shape")}, default=str)
    if rec["match_cast"]:
        extra = f"[prod flat {rec.get('prod_flat_dtype', '-')}, tok {rec.get('prod_tok_dtype', '-')}, pad0={rec.get('prod_pad_all_zero', '-')}, input_unchanged={rec.get('input_unchanged', '-')}]"
    print(flag, slug, label, rec.get("conv", ""), rec.get("oracle_error", ""),
          rec.get("prod_error", ""), extra)
    return rec


def geometry(slug: str, osp, psp) -> dict:
    g = {"slug": slug, "kind_o": osp.kind, "kind_p": psp.kind,
         "T_o": osp.n_tokens, "T_p": psp.n_tokens,
         "N_o": osp.N, "N_p": int(sum(psp.width)),
         "width_eq": tuple(osp.widths) == tuple(psp.width)}
    pci = P.coord_token_index(psp)
    oci = O.coord_token_index(osp)
    g["cti"] = cmp_arrays(oci, pci)
    g["cti_bytes"] = g["cti"]["bytes"]
    g["cti_values"] = g["cti"]["values_equal"]
    g["geom_match"] = (g["kind_o"] == g["kind_p"] and g["T_o"] == g["T_p"] and
                       g["N_o"] == g["N_p"] and g["width_eq"])
    if osp.kind == "tab":
        params = dict(psp.params)
        g["num_cols_eq"] = list(params.get("numeric_columns", ())) == osp.numeric_columns
        g["cat_cols_eq"] = list(params.get("categorical_columns", ())) == \
            osp.categorical_columns
        soc = params.get("slot_of_code", ())
        g["slot_map_eq"] = (len(soc) == len(osp.slot_maps) and
                            all(tuple(int(v) for v in a) == tuple(int(v) for v in b)
                                for a, b in zip(soc, osp.slot_maps)))
    else:
        params = dict(psp.params)
        if osp.kind == "ts":
            g["params_eq"] = (params.get("channels"), params.get("length"),
                              params.get("patch"), params.get("steps")) == \
                (osp.C, osp.L, osp.p, osp.T_per_ch)
    return g


def coord_encoded(shape, dtype):
    """x whose value at each position is its flat C-order index (exact in dtype)."""
    n = int(np.prod(shape))
    return np.arange(n, dtype=np.float64).reshape(shape).astype(dtype)


def main():
    GEOM = []
    # ---------------------------------------------------------------- real data + geometry
    for slug in O.ALL_SLUGS:
        m = O.manifest(slug)
        osp = O.spec_for(slug)
        try:
            psp = P.spec_for(slug, m)
        except Exception as e:  # noqa: BLE001
            note(f"spec_for({slug}) raised {type(e).__name__}: {e}")
            continue
        if slug in P.TOKENIZER_SPECS:
            if P.TOKENIZER_SPECS[slug] != psp:
                note(f"TOKENIZER_SPECS[{slug}] != spec_for({slug}, manifest)")
        elif osp.kind != "tab":
            note(f"{slug} missing from TOKENIZER_SPECS")
        g = geometry(slug, osp, psp)
        GEOM.append(g)
        print("GEOM", json.dumps({k: v for k, v in g.items() if k != "cti"}, default=str))
        x, cat = O.load_train_head(slug, 512)
        run_case(slug, "train[:512]", osp, psp, x, cat)
        if slug in ("forda", "sc35", "cifar100", "adult"):
            mp = O.ROOT / "data" / "processed" / O.DATA_SLUG.get(slug, slug) / \
                m["prep_version"] / "train.npz"
            dd = np.load(mp, mmap_mode="r", allow_pickle=False)
            xm = dd["x"][:512]
            cm = dd["cat"][:512] if "cat" in dd.files else None
            run_case(slug, "train[:512] passed as np.load object slice", osp, psp, xm, cm)

    # ---------------------------------------------------------------- synthetic edge cases
    def S(slug, mani=None):
        m = mani if mani is not None else O.manifest(slug)
        return P.spec_for(slug, m)

    rng = np.random.default_rng(7)
    for slug in O.TS_SLUGS:
        osp = O.spec_for(slug)
        psp = S(slug)
        shape = (3, osp.C, osp.L)
        run_case(slug, "coord-encoded f32", osp, psp, coord_encoded(shape, np.float32), None)
        ext = rng.choice(np.array([np.finfo(np.float32).max, -np.finfo(np.float32).max,
                                   np.finfo(np.float32).tiny, -np.finfo(np.float32).tiny,
                                   1e-45, -1e-45, 0.0, -0.0, 1.0, -1.0], np.float32),
                         size=shape)
        run_case(slug, "extremes f32 (incl -0.0, subnormal)", osp, psp, ext, None)
        run_case(slug, "all-equal f32", osp, psp, np.full(shape, 3.25, np.float32), None)
        run_case(slug, "coord-encoded f64 input", osp, psp,
                 coord_encoded(shape, np.float64), None)
        run_case(slug, "zero rows", osp, psp, np.zeros((0, osp.C, osp.L), np.float32), None)
        bad = np.zeros((2, osp.C, osp.L + 1), np.float32)
        run_case(slug, "wrong length L+1 (expect refusal)", osp, psp, bad, None)
        big = np.zeros((2, osp.C + 1, osp.L), np.float32)
        run_case(slug, "wrong channels C+1 (expect refusal)", osp, psp, big, None)
        nc = coord_encoded((3, osp.C, osp.L * 2), np.float32)[:, :, ::2]
        run_case(slug, "non-contiguous view", osp, psp, nc, None)

    for slug in O.AUDIO_SLUGS:
        osp = O.spec_for(slug)
        psp = S(slug)
        run_case(slug, "coord-encoded f16", osp, psp, coord_encoded((2, 32, 32), np.float16),
                 None)
        f16 = np.finfo(np.float16)
        ext = rng.choice(np.array([f16.max, -f16.max, f16.tiny, -f16.tiny, 6e-8, -6e-8,
                                   0.0, -0.0], np.float16), size=(3, 32, 32))
        run_case(slug, "extremes f16 (incl -0.0, subnormal)", osp, psp, ext, None)
        run_case(slug, "all-equal f16", osp, psp, np.full((2, 32, 32), -1.5, np.float16),
                 None)
        run_case(slug, "coord-encoded f32 input", osp, psp,
                 coord_encoded((2, 32, 32), np.float32), None)
        run_case(slug, "wrong shape 32x33 (expect refusal)", osp, psp,
                 np.zeros((2, 32, 33), np.float16), None)

    for slug in O.IMG_SLUGS:
        osp = O.spec_for(slug)
        psp = S(slug, O.manifest("cifar100"))
        run_case(slug, "coord-encoded f32", osp, psp,
                 coord_encoded((2, 3, 32, 32), np.float32), None)
        if slug == "cifar100":
            f32 = np.finfo(np.float32)
            ext = rng.choice(np.array([f32.max, -f32.max, f32.tiny, -0.0, 0.0, 1e-45],
                                      np.float32), size=(2, 3, 32, 32))
            run_case(slug, "extremes f32", osp, psp, ext, None)
            run_case(slug, "HWC input (expect refusal)", osp, psp,
                     np.zeros((2, 32, 32, 3), np.float32), None)

    # tabular: real manifests, synthetic codes
    for slug in O.TAB_SLUGS:
        osp = O.spec_for(slug)
        psp = S(slug)
        Fn, Fc = len(osp.numeric_columns), len(osp.categorical_columns)
        xs = coord_encoded((4, Fn), np.float32)
        cs = np.zeros((4, Fc), np.int64)
        run_case(slug, "coord-encoded numeric, code 0", osp, psp, xs, cs)
        run_case(slug, "all-equal numeric", osp, psp, np.full((4, Fn), 7.0, np.float32), cs)
        f32 = np.finfo(np.float32)
        run_case(slug, "extreme numeric", osp, psp,
                 rng.choice(np.array([f32.max, -f32.max, -0.0, 1e-45], np.float32),
                            size=(4, Fn)), cs)
        if Fc:
            # every declared code, in every column (row r has code r mod n_declared)
            nd = [len(sm) for sm in osp.slot_maps]
            R = max(nd)
            call = np.stack([np.arange(R) % k for k in nd], axis=1).astype(np.int64)
            run_case(slug, "every declared code", osp, psp,
                     np.zeros((R, Fn), np.float32), call)
            oob = np.stack([np.full(2, k) for k in nd], axis=1).astype(np.int64)
            run_case(slug, "code == n_declared (out of range)", osp, psp,
                     np.zeros((2, Fn), np.float32), oob)
            run_case(slug, "code == -1", osp, psp, np.zeros((2, Fn), np.float32),
                     np.full((2, Fc), -1, np.int64))
            run_case(slug, "cat as int32", osp, psp, np.zeros((3, Fn), np.float32),
                     np.zeros((3, Fc), np.int32))
            run_case(slug, "cat as float64 codes", osp, psp, np.zeros((3, Fn), np.float32),
                     np.zeros((3, Fc), np.float64))

    # tabular: synthetic manifests built on adult's schema (unseen levels, ties, caps)
    base = O.manifest("adult")

    def tab_manifest(counts_by_col):
        mm = copy.deepcopy(base)
        t = mm["tabular"]
        for col, counts in counts_by_col.items():
            t["train_level_counts"][col] = list(counts)
            t["levels"][col] = [f"L{i}" for i in range(len(counts))]
        return mm

    cases = {
        "unseen declared levels (count 0)": {"workclass": [5, 0, 3, 0, 9, 0, 1, 2, 0]},
        "ties broken by code": {"race": [4, 4, 4, 2, 2]},
        "exactly 15 seen + unseen": {"native-country": [10] * 15 + [0] * 27},
        "16 seen, all tied": {"native-country": [7] * 16 + [0] * 26},
        "17 seen, tie at rank 15/16": {"native-country": [9] * 14 + [5, 5, 5] + [0] * 25},
        "single seen level": {"sex": [0, 12]},
        "no seen level": {"sex": [0, 0]},
        "all-equal column (one level, rest unseen)": {"relationship": [100, 0, 0, 0, 0, 0]},
    }

    class _Sp:  # adapter: oracle spec built from a synthetic manifest
        pass

    for label, cc in cases.items():
        mm = tab_manifest(cc)
        # oracle spec from the synthetic manifest
        O_manifest_backup = O.manifest
        O.manifest = lambda s, _mm=mm: _mm  # noqa: E731
        try:
            try:
                osp = O.OSpec.__new__(O.OSpec)
                t = mm["tabular"]
                num, cat = list(t["numeric_columns"]), list(t["categorical_columns"])
                maps, cw = [], []
                for col in cat:
                    sm, w = O.tab_slot_map(t["train_level_counts"][col])
                    maps.append(sm)
                    cw.append(w)
                osp = O.OSpec("adult", "tab", len(num) + len(cat), [1] * len(num) + cw,
                              numeric_columns=num, categorical_columns=cat,
                              slot_maps=maps, cat_widths=cw)
            finally:
                O.manifest = O_manifest_backup
            try:
                psp = P.spec_for("adult", mm)
            except Exception as e:  # noqa: BLE001
                note(f"synthetic manifest [{label}]: spec_for raised "
                     f"{type(e).__name__}: {e}")
                RESULTS.append({"slug": "adult*", "case": f"spec: {label}",
                                "prod_error": f"{type(e).__name__}: {e}", "match": False})
                continue
            g = geometry("adult*", osp, psp)
            ok = g["geom_match"] and g["slot_map_eq"] and g["cti_bytes"]
            print("SYN-GEOM", "OK " if ok else "XX ", label,
                  json.dumps({k: v for k, v in g.items() if k != "cti"}, default=str))
            RESULTS.append({"slug": "adult*", "case": f"geometry: {label}", "match": ok,
                            "geom": {k: v for k, v in g.items() if k != "cti"}})
            nd = [len(sm) for sm in osp.slot_maps]
            R = max(nd) + 1
            call = np.stack([np.arange(R) % (k + 1) for k in nd], axis=1).astype(np.int64)
            # includes code == n_declared in every column (out of range)
            call_in = np.stack([np.arange(R) % k for k in nd], axis=1).astype(np.int64)
            run_case("adult*", f"{label}: every declared code", osp, psp,
                     np.zeros((R, 6), np.float32), call_in)
        except Exception:  # noqa: BLE001
            traceback.print_exc()

    # spec_for vs the manifest: does it validate?
    for slug, mut in (("forda", lambda m: m["published_counts"].__setitem__("length", 501)),
                      ("pendigits", lambda m: m["published_counts"].__setitem__("channels", 3)),
                      ("spokenarabicdigits",
                       lambda m: m["published_counts"].__setitem__("length", 94))):
        mm = copy.deepcopy(O.manifest(slug))
        mut(mm)
        try:
            psp = P.spec_for(slug, mm)
            note(f"spec_for({slug}) with mutated manifest -> accepted, "
                 f"n_tokens={psp.n_tokens} params={psp.params}")
        except Exception as e:  # noqa: BLE001
            note(f"spec_for({slug}) with mutated manifest -> {type(e).__name__}: {e}")
    for bad in ("nosuchslug", "cifar100ctx99"):
        try:
            P.spec_for(bad, O.manifest("cifar100"))
            note(f"spec_for({bad}) accepted")
        except Exception as e:  # noqa: BLE001
            note(f"spec_for({bad}) -> {type(e).__name__}: {e}")
    # spec_for for a smoke slug with a non-cifar manifest
    try:
        psp = P.spec_for("cifar100ctx20", O.manifest("forda"))
        note(f"spec_for(cifar100ctx20, forda manifest) accepted -> {psp.kind} {psp.n_tokens}")
    except Exception as e:  # noqa: BLE001
        note(f"spec_for(cifar100ctx20, forda manifest) -> {type(e).__name__}: {e}")
    # tabular spec with numeric-only manifests: is TOKENIZER_SPECS missing them?
    for s in O.TAB_SLUGS:
        if s in P.TOKENIZER_SPECS:
            note(f"TOKENIZER_SPECS has tabular slug {s}")

    json.dump({"geometry": GEOM, "results": RESULTS, "notes": NOTES},
              open("/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/"
                   "f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/cleanroom-tok/"
                   "phaseA_results.json", "w"), default=str, indent=1)
    nbad = sum(1 for r in RESULTS if not r["match"])
    nbadc = sum(1 for r in RESULTS if not r.get("match_cast", r["match"]))
    print(f"mismatches after casting oracle to production dtype: {nbadc}")
    gbad = sum(1 for g in GEOM if not (g["geom_match"] and g["cti_bytes"]))
    print(f"\nSUMMARY: {len(RESULTS)} cases, {nbad} mismatches; {len(GEOM)} geometries, "
          f"{gbad} geometry/index mismatches")


if __name__ == "__main__":
    main()
