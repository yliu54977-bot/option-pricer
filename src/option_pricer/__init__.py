"""Price European and American options three ways and compare with the market."""

from .black_scholes import bs_price, greeks
from .binomial import binomial_price
from .monte_carlo import mc_price
from .implied_vol import implied_vol

__all__ = ["bs_price", "greeks", "binomial_price", "mc_price", "implied_vol"]
__version__ = "0.1.0"
