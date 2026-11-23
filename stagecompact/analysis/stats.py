"""Statistics from Sec. 4.3: Wilson intervals and paired McNemar tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """(p_hat, lo, hi) Wilson score interval."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def _binom_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


@dataclass
class Paired:
    n: int
    both: int          # success in A and B
    only_a: int        # A succeeded, B failed  (B "loses" these)
    only_b: int        # B succeeded, A failed  (B "rescues" these)
    neither: int
    p_exact: float     # exact McNemar (binomial on discordant pairs) -- use this at n=30-40

    def __str__(self):
        return (f"n={self.n} both={self.both} only_A={self.only_a} only_B={self.only_b} "
                f"neither={self.neither} McNemar exact p={self.p_exact:.3g}")


def mcnemar(a: Sequence[bool], b: Sequence[bool]) -> Paired:
    assert len(a) == len(b)
    both = sum(x and y for x, y in zip(a, b))
    oa = sum(x and not y for x, y in zip(a, b))
    ob = sum(y and not x for x, y in zip(a, b))
    nei = len(a) - both - oa - ob
    return Paired(len(a), both, oa, ob, nei, _binom_two_sided(oa, ob))


def min_lopsided_split(n_discordant: int, alpha: float = 0.05) -> int:
    """Smallest k such that a k : (d-k) split of d discordant pairs gives exact p < alpha.
    E.g. with 10 discordant pairs you need 9:1 -- useful for the 'only large effects' caveat."""
    for k in range(n_discordant // 2, n_discordant + 1):
        if _binom_two_sided(k, n_discordant - k) < alpha:
            return k
    return -1
