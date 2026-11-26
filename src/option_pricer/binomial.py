"""Cox-Ross-Rubinstein binomial tree.

Time to expiry is split into `steps` equal steps. In each step the stock moves
up by a factor u = exp(sigma * sqrt(dt)) or down by d = 1/u. The probability p
of an up move is chosen so the stock grows at the risk-free rate (minus
dividends) on average, which is what makes the price arbitrage-free.

The option's value is known at expiry (its payoff), and each earlier node is
the discounted average of the two nodes after it. For an American option each
node is also compared with exercising right away, which is why the tree can
price early exercise and the Black-Scholes formula cannot.
"""

from __future__ import annotations

import numpy as np


def tree_parameters(T: float, r: float, sigma: float, q: float, steps: int):
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("Up-move probability outside (0, 1): use more steps or check the inputs.")
    return dt, u, d, p


def binomial_price(
    S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
    kind: str = "call", style: str = "european", steps: int = 500, return_greeks: bool = False,
):
    """Price with a CRR tree. With return_greeks=True also returns delta and
    gamma read from the first two steps of the tree (works for American options)."""
    kind, style = kind.lower(), style.lower()
    if kind not in ("call", "put") or style not in ("european", "american"):
        raise ValueError("kind must be call/put and style european/american")
    if steps < 1 or T <= 0 or sigma <= 0:
        raise ValueError("Need steps >= 1, T > 0 and sigma > 0")
    dt, u, d, p = tree_parameters(T, r, sigma, q, steps)
    disc = np.exp(-r * dt)
    sign = 1.0 if kind == "call" else -1.0

    j = np.arange(steps + 1)
    prices = S * u**j * d ** (steps - j)                  # stock at expiry, low to high
    values = np.maximum(sign * (prices - K), 0.0)
    saved = {}
    for n in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
        if style == "american" or n <= 2:
            prices = S * u ** np.arange(n + 1) * d ** (n - np.arange(n + 1))
        if style == "american":
            values = np.maximum(values, sign * (prices - K))
        if n <= 2:
            saved[n] = (prices.copy(), values.copy())

    price = float(values[0])
    if not return_greeks:
        return price
    if steps < 2:
        raise ValueError("Greeks from the tree need at least 2 steps")
    (s1, v1), (s2, v2) = saved[1], saved[2]
    delta = (v1[1] - v1[0]) / (s1[1] - s1[0])
    up_delta = (v2[2] - v2[1]) / (s2[2] - s2[1])
    down_delta = (v2[1] - v2[0]) / (s2[1] - s2[0])
    gamma = (up_delta - down_delta) / ((s2[2] - s2[0]) / 2)
    return price, {"delta": float(delta), "gamma": float(gamma)}
