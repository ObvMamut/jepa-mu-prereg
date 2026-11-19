"""``eval.lr_select``: the probe LR rule's torch-free home (plan Task 5, ruling R-T5a).

``analysis.results_io`` re-checks each test row's LR with this function inside the queue
process, which must never load torch or numpy; ``eval.linear_probe`` re-exports the same object.
"""

import subprocess
import sys

from jepa_mu.eval import linear_probe, lr_select


def test_linear_probe_reexports_the_one_rule():
    assert linear_probe.select_lr is lr_select.select_lr
    # Largest summed count wins; a tie goes to the smaller LR (digest 04 G12).
    assert lr_select.select_lr({3e-4: (5, 5, 5), 1e-3: (6, 5, 5), 3e-3: (6, 5, 5)}) == 1e-3


def test_lr_select_imports_no_torch_or_numpy():
    code = (
        "import sys\n"
        "from jepa_mu.eval import lr_select\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy'))\n"
        "print(bad)\n"
        "sys.exit(1 if bad else 0)\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert r.returncode == 0, (r.stdout, r.stderr)
