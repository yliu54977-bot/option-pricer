import math

import numpy as np
import pytest

from option_pricer import binomial_price, bs_price, greeks, implied_vol, mc_price
from option_pricer.monte_carlo import mc_asian_price

# Textbook case (Hull): S=100, K=100, T=1, r=5%, sigma=20%
BASE = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


def test_black_scholes_textbook_values():
    assert bs_price(**BASE, kind="call") == pytest.approx(10.4506, abs=1e-4)
    assert bs_price(**BASE, kind="put") == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity_with_dividends():
    for S, K, q in [(100, 90, 0.0), (100, 110, 0.03), (50, 50, 0.01)]:
        c = bs_price(S, K, 0.75, 0.04, 0.3, q, "call")
        p = bs_price(S, K, 0.75, 0.04, 0.3, q, "put")
        assert c - p == pytest.approx(S * math.exp(-q * 0.75) - K * math.exp(-0.04 * 0.75), abs=1e-10)


def test_limits_at_expiry_and_zero_volatility():
    assert bs_price(110, 100, 0.0, 0.05, 0.2, kind="call") == pytest.approx(10.0)
    assert bs_price(90, 100, 0.0, 0.05, 0.2, kind="put") == pytest.approx(10.0)
    assert bs_price(100, 100, 1.0, 0.05, 0.0, kind="call") == pytest.approx(100 - 100 * math.exp(-0.05))


def test_vectorized_strikes():
    prices = bs_price(100, np.array([80, 100, 120]), 1, 0.05, 0.2)
    assert prices.shape == (3,) and np.all(np.diff(prices) < 0)  # calls cheaper as strike rises


def test_greeks_match_finite_differences():
    h = 1e-4
    for kind in ("call", "put"):
        g = greeks(**BASE, q=0.02, kind=kind)
        f = lambda **kw: bs_price(**{**BASE, "q": 0.02, **kw}, kind=kind)  # noqa: E731
        assert g["delta"] == pytest.approx((f(S=100 + h) - f(S=100 - h)) / (2 * h), rel=1e-5)
        assert g["gamma"] == pytest.approx((f(S=100 + h) - 2 * f() + f(S=100 - h)) / h**2, rel=1e-3)
        assert g["vega"] == pytest.approx((f(sigma=0.2 + h) - f(sigma=0.2 - h)) / (2 * h) / 100, rel=1e-5)
        assert g["rho"] == pytest.approx((f(r=0.05 + h) - f(r=0.05 - h)) / (2 * h) / 100, rel=1e-5)
        assert g["theta"] == pytest.approx(-(f(T=1 + h) - f(T=1 - h)) / (2 * h) / 365, rel=1e-5)


def test_binomial_converges_to_black_scholes():
    bs = bs_price(**BASE, kind="call")
    errors = [abs(binomial_price(**BASE, steps=n) - bs) for n in (50, 200, 1000)]
    assert errors[-1] < 0.003 and errors[0] > errors[-1]


def test_american_put_worth_more_and_american_call_without_dividends_is_european():
    eu_put = binomial_price(**BASE, kind="put", style="european", steps=800)
    am_put = binomial_price(**BASE, kind="put", style="american", steps=800)
    assert am_put > eu_put + 0.2          # early exercise has value for puts
    assert am_put == pytest.approx(6.09, abs=0.01)  # known value for this case
    eu_call = binomial_price(**BASE, kind="call", style="european", steps=800)
    am_call = binomial_price(**BASE, kind="call", style="american", steps=800)
    assert am_call == pytest.approx(eu_call, abs=1e-10)  # never optimal to exercise early


def test_binomial_greeks_close_to_black_scholes():
    _, g = binomial_price(**BASE, steps=1000, return_greeks=True)
    bs_g = greeks(**BASE)
    assert g["delta"] == pytest.approx(bs_g["delta"], abs=2e-3)
    assert g["gamma"] == pytest.approx(bs_g["gamma"], abs=2e-3)


def test_monte_carlo_is_unbiased_and_intervals_cover():
    for kind in ("call", "put"):
        bs = bs_price(**BASE, q=0.01, kind=kind)
        results = [mc_price(**BASE, q=0.01, kind=kind, n_paths=50_000, seed=s) for s in range(40)]
        z = np.array([(r.price - bs) / r.std_error for r in results])
        assert np.all(np.abs(z) < 4)                       # no estimate is far off
        assert abs(z.mean()) < 0.5                         # no bias
        assert np.mean([r.ci_low < bs < r.ci_high for r in results]) >= 0.85  # ~95% coverage


def test_variance_reduction_lowers_standard_error():
    plain = mc_price(**BASE, n_paths=100_000, antithetic=False, control_variate=False, seed=1)
    reduced = mc_price(**BASE, n_paths=100_000, antithetic=True, control_variate=True, seed=1)
    assert reduced.std_error < plain.std_error / 4  # about 5x smaller for this option


def test_asian_option_cheaper_than_european():
    asian = mc_asian_price(**BASE, n_paths=40_000, seed=3)
    assert 0 < asian.price < bs_price(**BASE)  # averaging lowers volatility, so the option is cheaper


def test_implied_vol_round_trip():
    for kind in ("call", "put"):
        for sigma in (0.05, 0.2, 0.8):
            price = bs_price(100, 105, 0.5, 0.03, sigma, 0.01, kind)
            assert implied_vol(price, 100, 105, 0.5, 0.03, 0.01, kind) == pytest.approx(sigma, abs=1e-8)


def test_implied_vol_rejects_impossible_prices():
    assert math.isnan(implied_vol(0.01, 100, 50, 1, 0.05))   # below intrinsic value
    assert math.isnan(implied_vol(120, 100, 100, 1, 0.05))   # above the stock price


def test_bad_inputs():
    with pytest.raises(ValueError):
        bs_price(**BASE, kind="straddle")
    with pytest.raises(ValueError):
        binomial_price(**BASE, steps=0)
    with pytest.raises(ValueError):
        greeks(100, 100, 0, 0.05, 0.2)
