"""``runner.env``: the fingerprint's ``cpu_probe_threads`` pin (plan Task 27; digest A G-A17).

The probe fits' result bits depend on the CPU thread count, so the count is part of the
environment fingerprint: a different pin is a different cohort (04:131). G-A17 measured 4 as the
fastest; it is a bit-pin, not a tuning knob, and the CPU stage fits with exactly this value.
"""

from pathlib import Path

from jepa_mu.eval.protocol import CPU_PROBE_THREADS
from jepa_mu.runner.env import fingerprint_fields

REPO = Path(__file__).resolve().parents[2]


def fake_nvidia(fields):
    return {"name": "NVIDIA GeForce RTX 3050 Laptop GPU", "driver_version": "595.58.03"}


def test_env_fingerprint_threads_pin():
    fields = fingerprint_fields(REPO, nvidia=fake_nvidia)
    assert fields["cpu_probe_threads"] == CPU_PROBE_THREADS == 4
