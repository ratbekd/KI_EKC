#!/usr/bin/env python3
"""Numerical checks for two text claims in KI_EKC_v10 that had no code.

1. Section 4.11 (learning): doubling and halving the preference weight nu,
   holding the activation costs g_j0 at their baseline values. The printed
   figures (year 68 / income 7.7; year 137 / income 30.1) are for the
   DECENTRALISED learning economy. The planner is also reported.
2. Section 4.6 (externality): over 1,000 random draws with Theta > 1, the
   decentralised peak (weight nu/n) is never at a lower income than the
   optimal peak (weight nu).

Run from the replication folder, next to ekc_learning.py:
    python ekc_claims_check.py
"""
from __future__ import annotations

import numpy as np

import ekc_learning as L


def learning_preference_check() -> None:
    base = L.make_parameters()
    print("1. Learning: effect of nu on the emissions peak (g_j0 held fixed)")
    for k in (1.0, 2.0, 0.5):
        par = dict(base)
        par["nu"] = base["nu"] * k
        dec = L.simulate_learning_decentralised(par)
        i = int(np.argmax(dec["P"]))
        pl = L.solve_planner(par, maxiter=3000)
        j = int(np.argmax(pl["P"]))
        print(f"  nu x{k:<3}: decentralised peak year {i:3d}, income {par['y'][i]:5.1f}, P {dec['P'][i]:6.3f}"
              f" | planner peak year {j:3d}, income {par['y'][j]:5.1f}, P {pl['P'][j]:6.3f}")


def static_peak(nu: float, theta, g) -> float:
    """Income at the emissions peak of the two-activity static model (Proposition 1)."""
    th, gg = np.asarray(theta, float), np.asarray(g, float)
    r = gg / (nu * th)
    o = np.argsort(r)
    th, gg, r = th[o], gg[o], r[o]
    y1 = r[0]
    y2 = r[1] * (1 + nu * th[0]) - gg[0]
    if 1 - th[0] * y1 / (y1 + gg[0]) <= 0:          # sign change at first activation
        return y1
    if 1 - th[0] * y2 / (y2 + gg[0]) <= 0:          # interior zero in one-activity regime
        return gg[0] / (th[0] - 1)
    Th, G = th.sum(), gg.sum()
    if 1 - Th * y2 / (y2 + G) <= 0:                 # sign change at second activation
        return y2
    return G / (Th - 1)                             # interior zero, both activities


def externality_check(draws: int = 1000, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    violations = boundary = 0
    for _ in range(draws):
        theta = rng.uniform(0.2, 1.2, 2)
        while theta.sum() <= 1:
            theta = rng.uniform(0.2, 1.2, 2)
        g = rng.uniform(0.5, 20.0, 2)
        nu = rng.uniform(0.1, 3.0)
        n = int(rng.integers(2, 50))
        p_opt, p_dec = static_peak(nu, theta, g), static_peak(nu / n, theta, g)
        violations += p_dec < p_opt - 1e-9
        boundary += abs(p_dec - g.sum() / (theta.sum() - 1)) > 1e-9
    print(f"\n2. Externality: {draws} draws; decentralised peak below optimal peak in {violations}; "
          f"decentralised peak not at the interior root in {boundary}")


if __name__ == "__main__":
    learning_preference_check()
    externality_check()
