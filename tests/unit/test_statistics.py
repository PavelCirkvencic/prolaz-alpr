"""Jedinični testovi Wilsonova intervala i determinističkog grupnog bootstrapa (EVAL-010, 011, 013)."""

from __future__ import annotations

import pytest

from prolaz.evaluation.statistics import group_bootstrap_ci, wilson_interval


def test_wilson_interval_edges_and_zero_denominator() -> None:
    # n=0 -> N/A (None)
    w0 = wilson_interval(0, 0)
    assert w0.proportion is None and w0.lower is None and w0.upper is None

    # 0/10: lower == 0.0, upper > 0 (pravilo da 0/n nije 0% gornja granica!)
    w_zero = wilson_interval(0, 10)
    assert w_zero.proportion == 0.0
    assert w_zero.lower == 0.0
    assert 0.25 < (w_zero.upper or 0.0) < 0.35

    # 10/10: upper == 1.0, lower < 1.0
    w_full = wilson_interval(10, 10)
    assert w_full.proportion == 1.0
    assert w_full.upper == 1.0
    assert 0.65 < (w_full.lower or 1.0) < 0.75

    # 30/60 -> simetrično oko 0.5
    w_half = wilson_interval(30, 60)
    assert w_half.proportion == pytest.approx(0.5)
    assert (w_half.lower or 0.0) < 0.5 < (w_half.upper or 0.0)

    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_group_bootstrap_preserves_group_units_and_seed_reproducibility() -> None:
    # 140 sintetskih izvedenica iz 10 baza: 7 baza uvijek 1.0 (svih 14 slika), 3 baze uvijek 0.0 (svih 14 slika)
    grouped = {f"base_{i:02d}": [1.0] * 14 for i in range(1, 8)}
    for i in range(8, 11):
        grouped[f"base_{i:02d}"] = [0.0] * 14

    r1 = group_bootstrap_ci(grouped, seed=20261201, n_resamples=1000)
    r2 = group_bootstrap_ci(grouped, seed=20261201, n_resamples=1000)

    assert r1 == r2  # deterministički uz isti seed
    assert r1.n_groups == 10
    assert r1.n_samples == 140
    assert r1.point_estimate == pytest.approx(0.7)
    # Budući da se resampliraju cijele grupe (svaka 0 ili 1), širina CI mora odražavati G=10, ne N=140!
    assert (r1.upper or 0.0) - (r1.lower or 0.0) > 0.30

    # Prazan skup -> None (N/A)
    r_empty = group_bootstrap_ci({}, seed=20261201)
    assert r_empty.n_groups == 0 and r_empty.point_estimate is None and r_empty.lower is None
