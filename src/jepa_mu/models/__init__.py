"""The three backbone families: frozen recipes (pure python) and their torch modules.

Deliberately import-free: the frozen mu core imports ``jepa_mu.models.recipes``, and importing this
package must not pull torch in with it (01 §6.6).
"""
