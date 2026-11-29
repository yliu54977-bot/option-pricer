# Option Pricer

[![tests](https://github.com/yliu54977-bot/option-pricer/actions/workflows/tests.yml/badge.svg)](https://github.com/yliu54977-bot/option-pricer/actions/workflows/tests.yml)

Prices European and American options three ways (Black-Scholes, a binomial tree, Monte Carlo), checks the three against each other, and then compares the textbook model with real S&P 500 (SPX) option prices.

The main result: one Black-Scholes volatility cannot price the SPX chain. On Nov 25, 2026, the market valued options 20% below the forward at 48% implied volatility and options at the forward at 22.5%. A flat 22.5% model says the 5,775 put is worth $0.00; it traded at $9.30.

![SPX implied volatility by strike](figures/smile.png)

## What it does

| Part | File | What it computes |
|---|---|---|
| Black-Scholes | `black_scholes.py` | Closed-form price with a dividend yield, plus delta, gamma, vega, theta and rho |
| Binomial tree | `binomial.py` | Cox-Ross-Rubinstein tree, European or American exercise; delta and gamma read off the tree |
| Monte Carlo | `monte_carlo.py` | Simulated prices with a 95% confidence interval; antithetic paths and a control variate cut the error; an Asian (average-price) option as an example with no formula |
| Implied volatility | `implied_vol.py` | The volatility that makes Black-Scholes match a market price (Brent's method, with no-arbitrage bounds) |
| Real chain | `chain.py` | Forward price from put-call parity, implied volatility for every strike, skew summary, flat-volatility comparison |
| Figures and CLI | `plots.py`, `cli.py` | The charts in this README and the `option-pricer` command |

## Results

### 1. The three methods agree

Textbook case: S = 100, K = 100, one year, r = 5%, volatility 20%.

```
$ option-pricer price --S 100 --K 100 --T 1 --r 0.05 --sigma 0.2 --kind put
put S=100 K=100 T=1y r=5.00% vol=20.00% q=0.00%
  Black-Scholes (European)          5.5735
  Binomial, 500 steps               5.5695   diff -0.0040
  Monte Carlo, 200,000 paths        5.5725   95% CI [5.5604, 5.5846]
  American (binomial)               6.0888   early-exercise premium +0.5193
  Greeks: delta -0.3632  gamma +0.0188  vega +0.3752  theta -0.0045  rho -0.4189
          (vega and rho per 1 point, theta per calendar day)
```

- The call is 10.4506 and the put 5.5735, the standard textbook values for these inputs.
- The American put is worth $0.52 more than the European one, because exercising early lets the holder collect the strike and earn interest on it. An American call on a stock with no dividend is never worth exercising early, and the tree gives exactly the European price.

### 2. How fast each method converges

![Convergence](figures/convergence.png)

- **Tree:** the error falls like 1/N. Ten times more steps gives ten times less error (under $0.003 at 1,000 steps).
- **Monte Carlo:** the error falls like 1/√N, so 100 times more paths only cuts it by 10. Pairing each random path with its mirror image (antithetic variates) and correcting with a quantity whose average is known (the discounted stock price, a control variate) cut the spread 5.1 times. Getting the same accuracy without these tricks would take about 26 times as many paths.
- Across 200 independent runs, the 95% interval contained the exact price 92–95% of the time, so the error bars are honest.

### 3. Greeks

![Greeks](figures/greeks.png)

Delta runs from 0 to 1 as the option moves into the money. Gamma and vega peak near the strike, where the option is most uncertain. Theta is most negative there too: time decay costs the most when the outcome is still open.

### 4. Real SPX options: the volatility smile

Data: 117 bid/ask quotes for SPX options expiring Dec 18, 2026, read from Yahoo Finance at the Nov 25 close ([`data/`](data/), with the source and filters in the `.json` file next to the CSV).

```
$ option-pricer smile
SPX options expiring 2026-12-18 09:30, valued 2026-11-25 16:00 (22.7 days), 117 quotes
Forward from put-call parity  7,226.77  (9 strikes, largest miss 1.97)
Quoted spot                   7,182.78  (forward is +0.61% above it)
Discount rate used            4.09%   (a free parity fit gives 6.55%: too noisy at this expiry)
Implied vol: ATM 22.5% | 90% strike 34.6% | 110% strike 17.3% | 90-110 skew 17.3 vol points

One flat vol (22.5%) vs the market:
   strike  type   market   flat BS   market IV
    5,775  put      9.30      0.00      48.1%
    6,500  put     31.65      4.39      34.7%
    6,875  put     71.25     40.51      28.5%
    7,225  put    160.70    160.62      22.5%
    7,600  call    17.50     41.97      16.8%
    7,950  call     1.57      7.80      17.3%
```

How it works and what it shows:

- **Forward from parity, not from the quoted spot.** A call minus a put at the same strike is worth the discounted forward minus the strike (C − P = D·(F − K)), whatever the volatility. Fitting a line through nine near-the-money strikes gives F = 7,226.77, and every pair sits within $2 of the line, about the size of the bid-ask spreads (eight of the nine fall inside them).
- **The quoted spot is out of step with the option quotes.** With rates around 4% and a dividend yield around 1%, the forward should be about 0.2% above spot. It is 0.6% above, so Yahoo's 7,182.78 close and its option quotes were most likely taken at different moments. Using the parity forward makes the analysis immune to that.
- **The rate barely matters.** The slope of the parity line gives the discount factor, but over 23 days bid-ask noise swamps it (a free fit says 6.55%). The analysis uses the 1-month Treasury yield instead (4.09%, [FRED GS1M](https://fred.stlouisfed.org/series/GS1M), Oct 2026 average). The forward changes by less than a cent, and the implied vols by less than 0.05 points.
- **Downside protection is expensive.** Implied volatility rises from 22.5% at the forward to 34.6% at 90% and 48% at 80%. Investors pay for crash insurance, and sellers charge for the risk that markets fall faster than they rise. Black-Scholes, which assumes normally distributed log returns, says a put 20% out of the money in three weeks is almost impossible; the market prices it at $9.30.
- **Upside calls are cheap, then turn up.** Calls are priced below the at-the-money vol, bottom out at 16.3% around 108% of the forward, and rise again further out: the classic equity "smirk".

## Run it

```bash
pip install -e ".[dev]"
pytest                      # 21 tests
option-pricer price --S 100 --K 100 --T 1 --r 0.05 --sigma 0.2
option-pricer iv --price 10.4506 --S 100 --K 100 --T 1 --r 0.05
option-pricer smile --plot figures/smile.png --csv-out data/spx_2026-12-18_smile.csv
option-pricer figures       # regenerates every chart
```

Any chain with columns `kind,strike,bid,ask` works: save it as CSV, add a `.json` file next to it with `underlying`, `spot`, `valuation`, `expiry` and (optionally) `rate`, and run `option-pricer smile your_file.csv`.

## Tests

21 tests in `tests/`:

- Black-Scholes against textbook values, put-call parity with dividends, limits at zero time and zero volatility.
- Every Greek against a finite-difference bump.
- Binomial convergence to Black-Scholes; American put above European; American call (no dividend) equal to European.
- Monte Carlo unbiased (95% intervals cover the true price across 40 seeds); variance reduction at least 4 times smaller error; Asian option below the European.
- Implied volatility round trips, and NaN for impossible prices.
- Forward, discount factor and a known smile recovered exactly from synthetic quotes; the real SPX chain passes sanity checks (parity holds to within the spread, downside vols above upside).

## Limits

- Yahoo's quotes are a delayed snapshot with no open interest. Mid prices stand in for fair value, and the bid/ask bars on the chart show how much that can be off.
- One expiry only. A full volatility surface would repeat this across expiries and fit a smooth model (such as SVI) instead of joining the points.
- Time runs on calendar days (ACT/365) to the 09:30 opening settlement, and dividends enter only through the forward.

## Project layout

```
src/option_pricer/   pricing models, chain analysis, plots, CLI
tests/               pytest suite
data/                SPX chain (CSV + metadata JSON) and the computed implied vols
figures/             charts used above
```
