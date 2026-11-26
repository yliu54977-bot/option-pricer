"""Implied volatility: the volatility that makes Black-Scholes match a price.

Black-Scholes turns a volatility into a price. Markets quote prices, so we run
it backwards: find the sigma whose model price equals the market price. The
price rises steadily with sigma, so there is at most one answer, and Brent's
method (a safe mix of bisection and faster steps) finds it.

A price outside the no-arbitrage bounds has no answer; NaN is returned.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from .black_scholes import bs_price

SIGMA_LOW, SIGMA_HIGH = 1e-6, 5.0


def price_bounds(S, K, T, r, q=0.0, kind="call") -> tuple[float, float]:
    disc_s, disc_k = S * math.exp(-q * T), K * math.exp(-r * T)
    if kind == "call":
        return max(disc_s - disc_k, 0.0), disc_s
    return max(disc_k - disc_s, 0.0), disc_k


def implied_vol(price, S, K, T, r, q=0.0, kind: str = "call", tol: float = 1e-10) -> float:
    lo, hi = price_bounds(S, K, T, r, q, kind)
    if not (lo < price < hi) or T <= 0:
        return float("nan")
    f = lambda s: bs_price(S, K, T, r, s, q, kind) - price  # noqa: E731
    if f(SIGMA_LOW) > 0 or f(SIGMA_HIGH) < 0:
        return float("nan")
    return float(brentq(f, SIGMA_LOW, SIGMA_HIGH, xtol=tol, maxiter=200))


def implied_vols(prices, S, K, T, r, q=0.0, kind="call") -> np.ndarray:
    """Vectorized wrapper; K, prices and kind may be arrays of the same length."""
    prices, K = np.atleast_1d(prices), np.atleast_1d(K)
    kinds = np.broadcast_to(np.atleast_1d(kind), prices.shape)
    return np.array([implied_vol(p, S, k, T, r, q, kd) for p, k, kd in zip(prices, K, kinds)])
