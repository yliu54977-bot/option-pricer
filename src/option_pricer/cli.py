"""Command line: price an option, back out a vol, or analyse a real chain.

  option-pricer price --S 100 --K 100 --T 1 --r 0.05 --sigma 0.2
  option-pricer iv --price 10.45 --S 100 --K 100 --T 1 --r 0.05
  option-pricer smile data/spx_2026-12-18.csv --plot figures/smile.png
  option-pricer figures --out figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .binomial import binomial_price
from .black_scholes import bs_price, greeks
from .chain import flat_vol_check, implied_forward, load_chain, smile, summarize
from .implied_vol import implied_vol
from .monte_carlo import mc_price

DEFAULT_CHAIN = Path(__file__).resolve().parents[2] / "data" / "spx_2026-12-18.csv"


def _contract_args(p, with_sigma=True):
    p.add_argument("--S", type=float, required=True, help="spot price")
    p.add_argument("--K", type=float, required=True, help="strike")
    p.add_argument("--T", type=float, required=True, help="years to expiry")
    p.add_argument("--r", type=float, default=0.0, help="risk-free rate, e.g. 0.05")
    p.add_argument("--q", type=float, default=0.0, help="dividend yield, e.g. 0.01")
    p.add_argument("--kind", choices=["call", "put"], default="call")
    if with_sigma:
        p.add_argument("--sigma", type=float, required=True, help="volatility, e.g. 0.2")


def cmd_price(a):
    S, K, T, r, s, q, kind = a.S, a.K, a.T, a.r, a.sigma, a.q, a.kind
    bs = float(bs_price(S, K, T, r, s, q, kind))
    tree = binomial_price(S, K, T, r, s, q, kind, steps=a.steps)
    amer = binomial_price(S, K, T, r, s, q, kind, style="american", steps=a.steps)
    mc = mc_price(S, K, T, r, s, q, kind, n_paths=a.paths, seed=a.seed)
    print(f"{kind} S={S:g} K={K:g} T={T:g}y r={r:.2%} vol={s:.2%} q={q:.2%}")
    rows = [("Black-Scholes (European)", bs, ""),
            (f"Binomial, {a.steps} steps", tree, f"diff {tree - bs:+.4f}"),
            (f"Monte Carlo, {a.paths:,} paths", mc.price, f"95% CI [{mc.ci_low:.4f}, {mc.ci_high:.4f}]"),
            ("American (binomial)", amer, f"early-exercise premium {amer - tree:+.4f}")]
    for label, value, note in rows:
        print(f"  {label:<30}{value:10.4f}   {note}".rstrip())
    g = greeks(S, K, T, r, s, q, kind)
    print("  Greeks: " + "  ".join(f"{k} {v:+.4f}" for k, v in g.items()))
    print("          (vega and rho per 1 point, theta per calendar day)")


def cmd_iv(a):
    vol = implied_vol(a.price, a.S, a.K, a.T, a.r, a.q, a.kind)
    if np.isnan(vol):
        print("no volatility matches this price (outside the no-arbitrage bounds)")
    else:
        print(f"implied volatility {vol:.4%}")


def analyse_chain(csv_path, rate=None, fit_rate=False):
    quotes, meta = load_chain(csv_path)
    T = meta.T
    rate = None if fit_rate else (rate if rate is not None else meta.rate)
    fit = implied_forward(quotes, T, rate=rate)
    free = implied_forward(quotes, T) if rate is not None else fit
    sm = smile(quotes, fit)
    return quotes, meta, fit, free, sm, summarize(sm)


def cmd_smile(a):
    quotes, meta, fit, free, sm, summ = analyse_chain(a.csv, a.rate, a.fit_rate)
    print(f"{meta.underlying} options expiring {meta.expiry:%Y-%m-%d %H:%M}, "
          f"valued {meta.valuation:%Y-%m-%d %H:%M} ({meta.T * 365:.1f} days), {len(quotes)} quotes")
    gap = fit.forward / meta.spot - 1
    print(f"Forward from put-call parity  {fit.forward:,.2f}  ({len(fit.strikes)} strikes, "
          f"largest miss {max(map(abs, fit.residuals)):.2f})")
    print(f"Quoted spot                   {meta.spot:,.2f}  (forward is {gap:+.2%} above it)")
    print(f"Discount rate used            {fit.rate:.2%}"
          + ("" if free is fit else f"   (a free parity fit gives {free.rate:.2%}: too noisy at this expiry)"))
    print(f"Implied vol: ATM {summ.atm_vol:.1%} | 90% strike {summ.vol_90:.1%} | "
          f"110% strike {summ.vol_110:.1%} | 90-110 skew {summ.skew_90_110 * 100:.1f} vol points")

    check = flat_vol_check(sm, fit, summ.atm_vol)
    rows = sorted({int(np.abs(check["strike"] / fit.forward - m).idxmin()) for m in (0.8, 0.9, 0.95, 1.0, 1.05, 1.1)})
    print(f"\nOne flat vol ({summ.atm_vol:.1%}) vs the market:")
    print("   strike  type   market   flat BS   market IV")
    for i in rows:
        r = check.loc[i]
        print(f"  {r.strike:7,.0f}  {'put ' if r.kind == 'p' else 'call'}  {r.mid:7.2f}  {r.flat_bs:8.2f}   {r.iv:8.1%}")
    if a.plot:
        from .plots import smile_figure
        title = (f"{meta.underlying} options expiring {meta.expiry:%b %d, %Y}: "
                 f"implied volatility by strike ({meta.valuation:%b %d} close)")
        smile_figure(sm, fit, summ, title, a.plot)
        print(f"\nsaved {a.plot}")
    if a.csv_out:
        sm.to_csv(a.csv_out, index=False, float_format="%.6g")
        print(f"saved {a.csv_out}")


def cmd_figures(a):
    from .plots import convergence_figure, greeks_figure, smile_figure
    out = Path(a.out)
    convergence_figure(path=out / "convergence.png")
    greeks_figure(path=out / "greeks.png")
    _, meta, fit, _, sm, summ = analyse_chain(a.chain)
    title = (f"{meta.underlying} options expiring {meta.expiry:%b %d, %Y}: "
             f"implied volatility by strike ({meta.valuation:%b %d} close)")
    smile_figure(sm, fit, summ, title, out / "smile.png")
    print(f"saved convergence.png, greeks.png, smile.png in {out}/")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="option-pricer", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("price", help="price one option four ways, plus Greeks")
    _contract_args(p)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--paths", type=int, default=200_000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_price)

    p = sub.add_parser("iv", help="implied volatility from a price")
    _contract_args(p, with_sigma=False)
    p.add_argument("--price", type=float, required=True)
    p.set_defaults(func=cmd_iv)

    p = sub.add_parser("smile", help="forward, implied vols and skew from a chain CSV")
    p.add_argument("csv", nargs="?", default=str(DEFAULT_CHAIN))
    p.add_argument("--rate", type=float, help="discount rate (default: the data file's)")
    p.add_argument("--fit-rate", action="store_true", help="fit the discount factor from parity too")
    p.add_argument("--plot", help="save the smile chart here")
    p.add_argument("--csv-out", help="save the per-strike implied vols here")
    p.set_defaults(func=cmd_smile)

    p = sub.add_parser("figures", help="regenerate the README figures")
    p.add_argument("--out", default="figures")
    p.add_argument("--chain", default=str(DEFAULT_CHAIN))
    p.set_defaults(func=cmd_figures)

    a = parser.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
