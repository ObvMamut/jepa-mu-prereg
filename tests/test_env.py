"""The environment is part of the measurement: guard the benchmarked torch build."""


def test_torch_is_benchmarked_build():
    import torch

    assert torch.__version__ == "2.15.0+cu132"
    assert torch.version.cuda == "13.2"


def test_package_imports():
    import jepa_mu

    assert jepa_mu.__version__
