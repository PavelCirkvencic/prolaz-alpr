"""Statistički intervali za male uzorke i grupno resampliranje (EVAL-010, EVAL-011, SDD §20.9)."""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from typing import Any

Z_95 = 1.959963984540054


@dataclass(frozen=True)
class WilsonInterval:
    k: int
    n: int
    proportion: float | None
    lower: float | None
    upper: float | None
    confidence: float = 0.95
    method: str = "wilson_score_95"
    note: str = (
        "95% Wilsonov interval pretpostavlja približno neovisne jedinice; "
        "za povezane izvedenice iste slike koristiti grupni bootstrap po group_id."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GroupBootstrapResult:
    n_groups: int
    n_samples: int
    point_estimate: float | None
    lower: float | None
    upper: float | None
    seed: int
    n_resamples: int
    confidence: float = 0.95
    method: str = "group_bootstrap_percentile_95"
    note: str = (
        "Resampliranje se provodi isključivo po cijelim group_id skupinama (sve izvedenice ostaju uz svoju grupu)."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def wilson_interval(k: int, n: int, *, z: float = Z_95) -> WilsonInterval:
    """Izračunava 95% Wilsonov interval pouzdanosti za binomni omjer k/n (EVAL-010)."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Nevaljani parametri Wilsonova intervala: k={k}, n={n}.")
    if n == 0:
        return WilsonInterval(k=0, n=0, proportion=None, lower=None, upper=None)

    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lower = max(0.0, center - half)
    upper = min(1.0, center + half)
    return WilsonInterval(
        k=k,
        n=n,
        proportion=round(p, 6),
        lower=round(lower, 6),
        upper=round(upper, 6),
    )


def _linear_percentile(sorted_vals: list[float], q: float) -> float:
    """Linearna interpolacija percentila (q u [0, 100]) nad sortiranim uzorkom."""
    if not sorted_vals:
        raise ValueError("Prazan niz za percentil.")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (q / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def group_bootstrap_ci(
    grouped_outcomes: dict[str, list[float]],
    *,
    seed: int = 20261201,
    n_resamples: int = 2000,
) -> GroupBootstrapResult:
    """Deterministički grupni bootstrap po group_id (EVAL-011).

    Svaki unos `grouped_outcomes[group_id]` je lista binarnih/numeričkih ishoda svih uzoraka
    u toj grupi (npr. 14 sintetskih izvedenica iste baze). Pri svakom resampliranju bira se
    `G` grupa s ponavljanjem i uzimaju se SVI uzorci svake izabrane grupe zajedno.
    """
    non_empty = {g: list(vals) for g, vals in grouped_outcomes.items() if vals}
    group_ids = sorted(non_empty.keys())
    n_groups = len(group_ids)
    all_vals = [v for g in group_ids for v in non_empty[g]]
    n_samples = len(all_vals)

    if n_groups == 0 or n_samples == 0:
        return GroupBootstrapResult(
            n_groups=0,
            n_samples=0,
            point_estimate=None,
            lower=None,
            upper=None,
            seed=seed,
            n_resamples=n_resamples,
        )

    point = sum(all_vals) / n_samples
    if n_groups == 1:
        return GroupBootstrapResult(
            n_groups=1,
            n_samples=n_samples,
            point_estimate=round(point, 6),
            lower=round(point, 6),
            upper=round(point, 6),
            seed=seed,
            n_resamples=n_resamples,
            note="Samo 1 neovisna grupa — interval širine 0; grupni bootstrap zahtijeva više grupa.",
        )

    rng = random.Random(seed)
    group_sums = [sum(non_empty[g]) for g in group_ids]
    group_lens = [len(non_empty[g]) for g in group_ids]

    estimates: list[float] = []
    for _ in range(n_resamples):
        total_sum = 0.0
        total_cnt = 0
        for _ in range(n_groups):
            idx = rng.randrange(n_groups)
            total_sum += group_sums[idx]
            total_cnt += group_lens[idx]
        estimates.append(total_sum / total_cnt)

    estimates.sort()
    lo = _linear_percentile(estimates, 2.5)
    hi = _linear_percentile(estimates, 97.5)
    return GroupBootstrapResult(
        n_groups=n_groups,
        n_samples=n_samples,
        point_estimate=round(point, 6),
        lower=round(lo, 6),
        upper=round(hi, 6),
        seed=seed,
        n_resamples=n_resamples,
    )
