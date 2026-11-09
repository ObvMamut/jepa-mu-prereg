"""JEPA mu-pipeline and experiment substrate.

Deliberately import-free: no ``numpy``/``torch`` import may happen at package import
time, because the mu entrypoint must pin BLAS thread counts in the environment *before*
numpy is first loaded (thread pools are sized once, at load).
"""

__version__ = "0.1.0"
