"""Figures for the README: convergence, Greeks, and the SPX volatility smile."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .binomial import binomial_price  # noqa: E402
from .black_scholes import bs_price, greeks  # noqa: E402
from .chain import ForwardFit, SmileSummary  # noqa: E402
from .monte_carlo import mc_price  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": INK_2,
    "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.close(fig)
    return fig


def convergence_figure(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0, runs=100, path=None):
    """Left: tree error shrinks like 1/N. Right: Monte Carlo error shrinks like
    1/sqrt(N), and variance reduction shifts the whole line down."""
    exact = float(bs_price(S, K, T, r, sigma, q, "call"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.6))

    steps = np.unique(np.logspace(1, 3.3, 30).astype(int))
    err = [abs(binomial_price(S, K, T, r, sigma, q, "call", steps=int(n)) - exact) for n in steps]
    ax1.loglog(steps, err, color=BLUE, marker="o", markersize=4)
    ref = err[0] * steps[0] / steps
    ax1.loglog(steps, ref, color=INK_2, linestyle="--", linewidth=1)
    mid = len(steps) // 2
    ax1.text(steps[mid] * 1.15, ref[mid] * 1.4, "dashed: error ~ 1/N", ha="left", va="bottom", color=INK_2)
    ax1.set_title("Binomial tree: error vs Black-Scholes")
    ax1.set_xlabel("tree steps N")
    ax1.set_ylabel("|tree - exact| ($)")

    # Measured, not estimated: the spread of the price over many independent runs.
    paths = np.array([1_000, 3_000, 10_000, 30_000, 100_000])
    spread = {}
    for label, kw, color in [("plain", dict(antithetic=False, control_variate=False), ORANGE),
                             ("antithetic + control variate", {}, BLUE)]:
        sd = [np.std([mc_price(S, K, T, r, sigma, q, "call", n_paths=int(n), seed=s, **kw).price
                      for s in range(runs)]) for n in paths]
        spread[label] = np.array(sd)
        ax2.loglog(paths, sd, color=color, marker="o", markersize=4, label=label)
    ratio = np.mean(spread["plain"] / spread["antithetic + control variate"])
    ax2.text(paths[0], spread["antithetic + control variate"][-1],
             f"{ratio:.1f}x smaller spread\n= {ratio ** 2:.0f}x fewer paths for the same accuracy",
             color=INK, va="bottom", ha="left")
    ax2.set_title(f"Monte Carlo: spread of the price over {runs} runs")
    ax2.set_xlabel("simulated paths per run")
    ax2.set_ylabel("standard deviation of estimate ($)")
    ax2.legend(loc="upper right")
    fig.suptitle(f"European call, S={S:g}, K={K:g}, T={T:g}y, r={r:.0%}, vol={sigma:.0%}",
                 x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def greeks_figure(K=100.0, T=0.5, r=0.05, sigma=0.2, q=0.0, path=None):
    """Each Greek of a call against the spot price, one panel per Greek."""
    spots = np.linspace(60, 140, 161)
    g = [greeks(s, K, T, r, sigma, q, "call") for s in spots]
    panels = [("delta", r"Delta: \$ change per \$1 move"), ("gamma", r"Gamma: delta change per \$1 move"),
              ("vega", r"Vega: \$ change per 1 vol point"), ("theta", r"Theta: \$ change per day")]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), sharex=True)
    for ax, (key, title) in zip(axes.flat, panels):
        ax.plot(spots, [x[key] for x in g], color=BLUE)
        ax.axvline(K, color=INK_2, linestyle=":", linewidth=1)
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("spot price ($)")
    axes[0, 0].text(K + 1, 0.05, "strike", color=INK_2)
    fig.suptitle(f"Call Greeks, K={K:g}, T={T:g}y, r={r:.0%}, vol={sigma:.0%}",
                 x=0.01, ha="left", color=INK_2, fontsize=9)
    fig.tight_layout()
    return _save(fig, path)


def smile_figure(sm, fit: ForwardFit, summary: SmileSummary, title: str, path=None):
    """Market implied vols with bid-ask bars against one flat Black-Scholes vol."""
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = sm["moneyness"].to_numpy() * 100
    iv, lo, hi = (sm[c].to_numpy() * 100 for c in ("iv", "iv_bid", "iv_ask"))
    ax.errorbar(x, iv, yerr=[iv - lo, hi - iv], fmt="o", color=BLUE, markersize=3.5,
                elinewidth=1, capsize=0, label="market (mid, bar = bid to ask)")
    atm = summary.atm_vol * 100
    ax.axhline(atm, color=ORANGE, linestyle="--", linewidth=2,
               label=f"Black-Scholes: one vol for all strikes ({atm:.1f}%)")
    ax.axvline(100, color=INK_2, linestyle=":", linewidth=1)
    top = np.nanmax(hi)
    ax.text(99, top, "out-of-the-money puts", ha="right", va="top", color=INK_2)
    ax.text(101, top, "out-of-the-money calls", ha="left", va="top", color=INK_2)
    ax.text(x[0], iv[0] + 1.2, f"{sm['strike'].iloc[0]:,.0f} put: {iv[0]:.0f}%", color=INK, ha="left")
    ax.set_xlabel(f"strike as % of the forward ({fit.forward:,.0f})")
    ax.set_ylabel("implied volatility (%)")
    ax.set_title(title)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
    fig.tight_layout()
    return _save(fig, path)
