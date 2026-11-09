"""Exact numeric rules shared by splits (03 R7) and masks (01 §3.2)."""

from fractions import Fraction


def round_half_up(x: float | Fraction) -> int:
    """Round to the nearest integer, ties toward +infinity: 2.5 -> 3, 0.5 -> 1, 15.5 -> 16.

    Why not ``round``: Python's is banker's rounding (2.5 -> 2). Why not sklearn's fractional
    ``test_size``: it uses ``ceil`` and would give Adult 9,769 test rows instead of 9,768.

    Exactness: pass a ``Fraction`` for computed quantities, e.g.
    ``round_half_up(Fraction(str(frac)) * n)``, so that binary floating-point error (0.145 * 100
    is 14.499999999999998) can never move a count across a .5 boundary. A ``float`` argument is
    read as the decimal it prints as (its shortest repr), not as its binary expansion.
    """
    if isinstance(x, float):
        x = Fraction(repr(float(x)))
    return (Fraction(x) + Fraction(1, 2)).__floor__()
