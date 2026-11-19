"""Fixtures and guards shared across test packages.

**No CUDA in the test suite.** Phase 2 runs nothing on the GPU before the user's checkpoint, and
``make check`` must not touch it either. On this machine a plain CPU ``torch.optim.AdamW.step()``
initializes a CUDA context: torch's ``_accelerator_graph_capture_health_check`` calls
``torch.accelerator.current_stream()``, which lazily creates one whenever a GPU is visible. Hiding
the GPU from the test process (``CUDA_VISIBLE_DEVICES=""``) before anything queries CUDA keeps
every test on the CPU, and the session guard below fails the run if CUDA got initialized anyway.
Set ``JEPA_MU_ALLOW_CUDA_TESTS=1`` to opt out (only for ``-m gpu`` runs after the user checkpoint).
"""

import os

if os.environ.get("JEPA_MU_ALLOW_CUDA_TESTS") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def _no_cuda_initialized():
    """Fail the session if any test initialized CUDA (see the module docstring)."""
    yield
    if os.environ.get("JEPA_MU_ALLOW_CUDA_TESTS") != "1":
        assert not torch.cuda.is_initialized(), "a test initialized CUDA; the suite must stay CPU"


@pytest.fixture
def tf32_off():
    """TF32 off for matmul and cuDNN, restored afterwards (prereg §10.7 "Precision").

    Extraction and snapshots refuse to run with TF32 on (``eval.features.require_tf32_off``), and
    cuDNN's flag defaults to True in torch, so tests that call them request this fixture.
    """
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old
