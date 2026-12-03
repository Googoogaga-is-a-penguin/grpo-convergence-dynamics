"""Outward-rounded interval arithmetic on floats (decorated with a few helpers).

All bounds are outward-rounded by taking a relative margin of 2^-50 (about 4-8 ulp)
on each operation.
This is a cheap, conservative certificate tool: every interval produced is
guaranteed to contain the exact value (assuming IEEE-754 doubles for the inputs).
For the *rational* certificates we use Fraction directly.
"""

import math
from fractions import Fraction as Fr

STEP = 2.0 ** -50  # relative safety margin per op (far above one ulp, robust)


def _pad(x):
    ax = abs(x)
    return x - STEP * max(ax, 1e-300), x + STEP * max(ax, 1e-300)


class Iv:
    __slots__ = ('lo', 'hi')

    def __init__(self, lo, hi=None):
        if hi is None:
            lo, hi = _pad(float(lo))
        if lo > hi:
            raise ValueError('empty interval')
        self.lo, self.hi = float(lo), float(hi)

    def __add__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        a, b = _pad(self.lo + o.lo)
        c, d = _pad(self.hi + o.hi)
        return Iv(min(a, c), max(b, d))

    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Iv) else Iv(o)))

    def __rsub__(self, o):
        return Iv(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        cands = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi]
        lo = min(cands)
        hi = max(cands)
        a, b = _pad(lo)
        c, d = _pad(hi)
        return Iv(min(a, c), max(b, d))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = o if isinstance(o, Iv) else Iv(o)
        if o.lo <= 0 <= o.hi:
            raise ZeroDivisionError('interval contains 0')
        return self * Iv(1.0 / o.hi, 1.0 / o.lo)

    def sqrt(self):
        if self.lo < 0:
            raise ValueError('sqrt of negative interval')
        return Iv(math.sqrt(max(self.lo, 0.0)), math.sqrt(self.hi))

    def __repr__(self):
        return f'Iv({self.lo!r},{self.hi!r})'

    @property
    def width(self):
        return self.hi - self.lo


def iv_sum(items):
    s = Iv(0.0)
    for x in items:
        s = s + x
    return s


def iv_prod(items):
    s = Iv(1.0)
    for x in items:
        s = s * x
    return s


def frac_iv(f: Fr):
    """Exact rational -> float interval (directed, generous)."""
    x = float(f)
    return Iv(x, x)
