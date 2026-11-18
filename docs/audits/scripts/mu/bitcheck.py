"""Phase B: compare the oracle's UNROUNDED values with production's in-memory (unrounded) records,
to see whether the literal reading of 07 is bit-identical to production (ambiguity A1)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json, math, sys
from collections import Counter
from pathlib import Path
from jepa_mu.mu import predict

HERE = Path(__file__).resolve().parent
fx = Path("tests/fixtures/mu_fixture")
res = predict.compute(predict.load_config(fx), fx, log=lambda m: None)
orc = json.loads((HERE / "oracle_out.json").read_text())

def flat(v, p=""):
    if isinstance(v, dict):
        for k in v:
            yield from flat(v[k], f"{p}.{k}")
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from flat(x, f"{p}[{i}]")
    else:
        yield p, v

notbit = Counter(); total = Counter(); worst = {}
for cid, rec in res["records"].items():
    o = orc["cells"][cid]
    for k in rec:
        if k not in o:
            continue
        for (pa, a), (pb, b) in zip(flat(o[k]), flat(rec[k])):
            if isinstance(a, float) or isinstance(b, float):
                total[k] += 1
                if a != b:
                    notbit[k] += 1
                    d = abs(a - b) / max(abs(a), abs(b))
                    if d > worst.get(k, (0,))[0]:
                        worst[k] = (d, cid + pa)
for k in sorted(total):
    print(f"{k:28s} floats {total[k]:6d}  not bit-identical {notbit[k]:6d}  worst rel {worst.get(k, (0, ''))[0]:.3g} {worst.get(k, (0, ''))[1]}")
for name, key in (("degeneracy", "degeneracy_report"), ("smoke_pair", "smoke_pair")):
    n = m = 0
    da, db = dict(flat(orc[key])), dict(flat(res[name]))
    assert set(da) == set(db), sorted(set(da) ^ set(db))
    for path, a in da.items():
        b = db[path]
        if isinstance(a, float) or isinstance(b, float):
            n += 1
            if a != b:
                m += 1
                print("   ", path, a, b)
    print(f"{name}: floats {n}, not bit-identical {m}")
print("theta", res["theta_star"] == orc["theta"])
