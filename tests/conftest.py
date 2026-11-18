"""Fixtures shared across test packages."""

import pytest
import torch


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
