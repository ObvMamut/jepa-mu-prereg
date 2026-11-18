"""μ-core tests run single-threaded, as the P0 run does (07 §7; Task 13 pins every BLAS pool to 1).

This keeps the tests representative of the pinned run and also avoids BLAS/OpenMP thread
contention once another test module has imported torch into the same pytest process.
"""

import pytest
from threadpoolctl import threadpool_limits


@pytest.fixture(autouse=True)
def single_threaded_blas():
    with threadpool_limits(limits=1):
        yield
