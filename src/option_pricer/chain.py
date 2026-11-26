"""Read the market's volatility smile from a real option chain.

Black-Scholes assumes one volatility for every strike. Real prices disagree:
far out-of-the-money puts cost much more than that single volatility says,
because investors pay up for crash protection. This module measures that.

Steps:
1. Load bid/ask quotes and use the mid price.
2. Find the forward price and discount factor from put-call parity:
   C - P = D * (F - K), so a straight line through (K, C - P) has slope -D
   and intercept D * F. This needs no dividend or rate assumptions, and it
   ignores the quoted spot, which may be stamped at a different time.
3. Invert Black's formula (Black-Scholes on the forward) for each strike,
   using the out-of-the-money option: puts below the forward, calls above.
   Those are the liquid ones, and parity makes the two sides equivalent.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .black_scholes import bs_price
from .implied_vol import implied_vol

SECONDS_PER_YEAR = 365.0 * 24 * 3600


def year_fraction(start: datetime, end: datetime) -> float:
    """Calendar time in years (ACT/365), to the second."""
    return (end - start).total_seconds() / SECONDS_PER_YEAR


@dataclass(frozen=True)
class ChainMeta:
    underlying: str
    spot: float
    valuation: datetime
    expiry: datetime
    source: str = ""
    rate: float | None = None  # short rate to discount with, if known

    @property
    def T(self) -> float:
        return year_fraction(self.valuation, self.expiry)


def load_meta(path: str | Path) -> ChainMeta:
    raw = json.loads(Path(path).read_text())
    return ChainMeta(
        underlying=raw["underlying"],
        spot=float(raw["spot"]),
        valuation=datetime.fromisoformat(raw["valuation"]),
        expiry=datetime.fromisoformat(raw["expiry"]),
        source=raw.get("source", ""),
        rate=float(raw["rate"]) if raw.get("rate") is not None else None,
    )


def load_quotes(path: str | Path) -> pd.DataFrame:
    return clean_quotes(pd.read_csv(path))


def clean_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """Columns needed: kind (c/p or call/put), strike, bid, ask.
    Drops quotes with no bid or a crossed market and adds mid and spread."""
    missing = {"kind", "strike", "bid", "ask"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns {sorted(missing)}")
    df = df.assign(kind=df["kind"].str.lower().str[0])
    if not df["kind"].isin(["c", "p"]).all():
        raise ValueError("kind must be call/put or c/p")
    df = df[(df["bid"] > 0) & (df["ask"] > df["bid"])].copy()
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["spread"] = df["ask"] - df["bid"]
    return df.sort_values(["strike", "kind"]).reset_index(drop=True)


def load_chain(csv_path: str | Path, meta_path: str | Path | None = None):
    """Quotes plus the JSON sidecar with spot, valuation time and expiry."""
    csv_path = Path(csv_path)
    meta_path = Path(meta_path) if meta_path else csv_path.with_suffix(".json")
    return load_quotes(csv_path), load_meta(meta_path)


@dataclass(frozen=True)
class ForwardFit:
    forward: float
    discount: float
    T: float
    strikes: tuple[float, ...]
    residuals: tuple[float, ...]  # C - P minus the fitted line, in price units

    @property
    def rate(self) -> float:
        """Continuously compounded rate implied by the discount factor."""
        return -math.log(self.discount) / self.T


def parity_pairs(quotes: pd.DataFrame) -> pd.DataFrame:
    """One row per strike that has both a call and a put quote."""
    calls = quotes[quotes["kind"] == "c"].set_index("strike")
    puts = quotes[quotes["kind"] == "p"].set_index("strike")
    both = calls.index.intersection(puts.index)
    return pd.DataFrame({
        "strike": both.to_numpy(dtype=float),
        "c_minus_p": (calls.loc[both, "mid"] - puts.loc[both, "mid"]).to_numpy(),
        "spread": (calls.loc[both, "spread"] + puts.loc[both, "spread"]).to_numpy(),
    })


def implied_forward(quotes: pd.DataFrame, T: float, n_strikes: int = 9,
                    rate: float | None = None) -> ForwardFit:
    """Forward and discount factor from put-call parity near the money.

    Uses the n_strikes pairs where |C - P| is smallest (closest to the
    forward). Each pair is weighted by 1 / (combined bid-ask spread), so wide
    quotes count less. If `rate` is given, the discount factor is fixed at
    exp(-rate * T) and only the forward is fitted.

    For short expiries pass a rate: the forward comes out the same either
    way, but the fitted slope (the discount factor) is swamped by bid-ask
    noise when T is a few weeks, and implied vols barely depend on it.
    """
    pairs = parity_pairs(quotes)
    if len(pairs) < (1 if rate is not None else 2):
        raise ValueError("need call and put quotes at common strikes")
    near = pairs.loc[pairs["c_minus_p"].abs().nsmallest(n_strikes).index].sort_values("strike")
    k, y = near["strike"].to_numpy(), near["c_minus_p"].to_numpy()
    w = 1.0 / near["spread"].to_numpy()

    if rate is None:
        slope, intercept = np.polyfit(k, y, 1, w=np.sqrt(w))
        discount = -slope
        if not 0 < discount <= 1.05:
            raise ValueError(f"parity fit gave discount factor {discount:.4f}; quotes look inconsistent")
        forward = intercept / discount
    else:
        discount = math.exp(-rate * T)
        forward = float(np.average(k + y / discount, weights=w))

    fitted = discount * (forward - k)
    return ForwardFit(float(forward), float(discount), T, tuple(k), tuple(y - fitted))


def smile(quotes: pd.DataFrame, fit: ForwardFit) -> pd.DataFrame:
    """Implied vol per strike from the out-of-the-money side.

    Black's model is Black-Scholes with the forward as the underlying and
    q = r, so bs_price(S=F, ..., r, q=r) prices it. Vols at the bid and ask
    show how much each number can be trusted.
    """
    F, T, r = fit.forward, fit.T, fit.rate
    otm = quotes[((quotes["kind"] == "p") & (quotes["strike"] < F))
                 | ((quotes["kind"] == "c") & (quotes["strike"] >= F))].copy()

    def iv(price_col):
        return [implied_vol(p, F, k, T, r, r, "call" if kd == "c" else "put")
                for p, k, kd in zip(otm[price_col], otm["strike"], otm["kind"])]

    otm["iv"], otm["iv_bid"], otm["iv_ask"] = iv("mid"), iv("bid"), iv("ask")
    otm["moneyness"] = otm["strike"] / F
    otm["log_moneyness"] = np.log(otm["moneyness"])
    cols = ["strike", "kind", "bid", "ask", "mid", "moneyness", "log_moneyness", "iv", "iv_bid", "iv_ask"]
    return otm[cols].dropna(subset=["iv"]).sort_values("strike").reset_index(drop=True)


def vol_at(sm: pd.DataFrame, moneyness: float) -> float:
    """Linear interpolation of the smile at K / F = moneyness."""
    x = sm["moneyness"].to_numpy()
    if not x.min() <= moneyness <= x.max():
        return float("nan")
    return float(np.interp(moneyness, x, sm["iv"].to_numpy()))


@dataclass(frozen=True)
class SmileSummary:
    atm_vol: float
    vol_90: float   # at 90% of the forward
    vol_110: float  # at 110% of the forward

    @property
    def skew_90_110(self) -> float:
        """Vol points the 90% put pays over the 110% call."""
        return self.vol_90 - self.vol_110


def summarize(sm: pd.DataFrame) -> SmileSummary:
    return SmileSummary(vol_at(sm, 1.0), vol_at(sm, 0.9), vol_at(sm, 1.1))


def flat_vol_check(sm: pd.DataFrame, fit: ForwardFit, sigma: float) -> pd.DataFrame:
    """What Black-Scholes with one volatility says each option is worth."""
    F, T, r = fit.forward, fit.T, fit.rate
    kinds = np.where(sm["kind"] == "c", "call", "put")
    model = [float(bs_price(F, k, T, r, sigma, r, kd)) for k, kd in zip(sm["strike"], kinds)]
    out = sm[["strike", "kind", "mid", "iv"]].copy()
    out["flat_bs"] = model
    out["market_over_model"] = out["mid"] / out["flat_bs"].where(out["flat_bs"] > 1e-12)
    return out
