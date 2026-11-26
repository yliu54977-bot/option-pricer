"""Monte Carlo pricing.

Simulate many possible stock prices at expiry under geometric Brownian motion,
    S_T = S * exp((r - q - sigma^2 / 2) T + sigma * sqrt(T) * Z),  Z ~ N(0, 1),
average the option's payoff over them, and discount the average back to today.

The estimate is random, so it comes with a standard error and a 95%
confidence interval. Two standard tricks reduce the error for the same work:

* antithetic variates: pair every draw Z with -Z, so the paths balance out;
* control variate: the discounted stock price at expiry has a known average
  (S * exp(-q T)); how far its simulated average misses tells us how to
  correct the option's average.

Monte Carlo is slower than the formula for a plain option, but it also works
when there is no formula, such as the Asian (average-price) option below.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    ci_low: float
    ci_high: float
    n_paths: int


def _summarize(samples: np.ndarray, n_paths: int) -> MCResult:
    mean = float(samples.mean())
    se = float(samples.std(ddof=1) / np.sqrt(len(samples)))
    return MCResult(mean, se, mean - 1.96 * se, mean + 1.96 * se, n_paths)


def mc_price(
    S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, kind: str = "call",
    n_paths: int = 200_000, antithetic: bool = True, control_variate: bool = True, seed: int | None = 0,
) -> MCResult:
    """European option price by simulation."""
    kind = kind.lower()
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    if n_paths < 2 or T <= 0 or sigma <= 0:
        raise ValueError("Need n_paths >= 2, T > 0 and sigma > 0")
    rng = np.random.default_rng(seed)
    half = n_paths // 2 if antithetic else n_paths
    z = rng.standard_normal(half)
    if antithetic:
        z = np.concatenate([z, -z])
    drift = (r - q - 0.5 * sigma**2) * T
    s_t = S * np.exp(drift + sigma * np.sqrt(T) * z)
    disc = np.exp(-r * T)
    payoff = disc * (np.maximum(s_t - K, 0) if kind == "call" else np.maximum(K - s_t, 0))

    control = disc * s_t
    if antithetic:  # average each pair first: the pairs are the independent samples
        payoff = 0.5 * (payoff[:half] + payoff[half:])
        control = 0.5 * (control[:half] + control[half:])
    if control_variate:  # regress on the same samples the error is measured on
        expected = S * np.exp(-q * T)
        cov = np.cov(payoff, control)
        if cov[1, 1] > 0:
            payoff = payoff - (cov[0, 1] / cov[1, 1]) * (control - expected)
    return _summarize(payoff, len(z))


def mc_asian_price(
    S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, kind: str = "call",
    n_steps: int = 252, n_paths: int = 50_000, seed: int | None = 0,
) -> MCResult:
    """Arithmetic-average Asian option: the payoff uses the average price over
    the option's life. There is no simple formula, so simulation is the tool."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    half = n_paths // 2
    z = rng.standard_normal((half, n_steps))
    z = np.concatenate([z, -z])
    log_paths = np.cumsum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1)
    avg = (S * np.exp(log_paths)).mean(axis=1)
    disc = np.exp(-r * T)
    payoff = disc * (np.maximum(avg - K, 0) if kind == "call" else np.maximum(K - avg, 0))
    payoff = 0.5 * (payoff[:half] + payoff[half:])
    return _summarize(payoff, 2 * half)
