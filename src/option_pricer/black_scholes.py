"""Black-Scholes price and Greeks for European options.

Inputs (all functions accept numbers or NumPy arrays):
    S      spot price of the stock
    K      strike price
    T      time to expiry in years
    r      risk-free interest rate, continuously compounded (0.04 = 4%)
    sigma  volatility of the stock's returns, per year (0.2 = 20%)
    q      dividend yield, continuously compounded (default 0)
    kind   "call" or "put"

The model assumes the stock follows geometric Brownian motion with constant
volatility, no transaction costs, and trading at any time.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr  # standard normal CDF


def _check_kind(kind: str) -> str:
    kind = kind.lower()
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return kind


def norm_pdf(x):
    return np.exp(-0.5 * np.asarray(x, dtype=float) ** 2) / np.sqrt(2 * np.pi)


def d1_d2(S, K, T, r, sigma, q=0.0):
    S, K, T, sigma = (np.asarray(v, dtype=float) for v in (S, K, T, sigma))
    vol_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_t
    return d1, d1 - vol_t


def bs_price(S, K, T, r, sigma, q=0.0, kind: str = "call"):
    """Black-Scholes price. With T = 0 or sigma = 0 it returns the payoff of
    the discounted forward, which is the limit of the formula."""
    kind = _check_kind(kind)
    S, K, T, sigma = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (S, K, T, sigma)))
    disc_s = S * np.exp(-q * T)   # spot minus the dividends paid before expiry
    disc_k = K * np.exp(-r * T)   # strike paid at expiry, in today's money
    degenerate = (T <= 0) | (sigma <= 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1, d2 = d1_d2(S, K, np.where(degenerate, 1.0, T), r, np.where(degenerate, 1.0, sigma), q)
    if kind == "call":
        price = disc_s * ndtr(d1) - disc_k * ndtr(d2)
        limit = np.maximum(disc_s - disc_k, 0.0)
    else:
        price = disc_k * ndtr(-d2) - disc_s * ndtr(-d1)
        limit = np.maximum(disc_k - disc_s, 0.0)
    out = np.where(degenerate, limit, price)
    return float(out) if out.ndim == 0 else out


def greeks(S, K, T, r, sigma, q=0.0, kind: str = "call") -> dict:
    """Sensitivities of the Black-Scholes price.

    delta  change in price per 1.00 move in the stock
    gamma  change in delta per 1.00 move in the stock
    vega   change in price per 1 percentage point of volatility
    theta  change in price per calendar day that passes
    rho    change in price per 1 percentage point of interest rate
    """
    kind = _check_kind(kind)
    if np.any(np.asarray(T) <= 0) or np.any(np.asarray(sigma) <= 0):
        raise ValueError("Greeks need T > 0 and sigma > 0")
    S, K, T, sigma = (np.asarray(v, dtype=float) for v in (S, K, T, sigma))
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    eq, er = np.exp(-q * T), np.exp(-r * T)
    pdf = norm_pdf(d1)
    gamma = eq * pdf / (S * sigma * np.sqrt(T))
    vega = S * eq * pdf * np.sqrt(T)
    decay = -S * eq * pdf * sigma / (2 * np.sqrt(T))
    if kind == "call":
        delta = eq * ndtr(d1)
        theta = decay - r * K * er * ndtr(d2) + q * S * eq * ndtr(d1)
        rho = K * T * er * ndtr(d2)
    else:
        delta = eq * (ndtr(d1) - 1)
        theta = decay + r * K * er * ndtr(-d2) - q * S * eq * ndtr(-d1)
        rho = -K * T * er * ndtr(-d2)
    out = {"delta": delta, "gamma": gamma, "vega": vega / 100, "theta": theta / 365, "rho": rho / 100}
    return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in out.items()}
