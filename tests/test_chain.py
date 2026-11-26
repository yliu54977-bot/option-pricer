from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from option_pricer.black_scholes import bs_price
from option_pricer.chain import (clean_quotes, flat_vol_check, implied_forward, load_chain,
                                 load_quotes, smile, summarize, year_fraction)
from option_pricer.cli import main

DATA = Path(__file__).resolve().parents[1] / "data" / "spx_2026-12-18.csv"
F, R, T = 5000.0, 0.04, 0.25


def true_vol(K):
    k = np.log(K / F)
    return 0.20 - 0.30 * k + 0.50 * k * k


def synthetic_quotes(half_spread=0.05):
    rows = []
    for K in np.arange(4000, 6001, 50.0):
        for kind in ("call", "put"):
            p = float(bs_price(F, K, T, R, true_vol(K), R, kind))  # Black-76 via q = r
            rows.append((kind, K, p - half_spread, p + half_spread))
    return clean_quotes(pd.DataFrame(rows, columns=["kind", "strike", "bid", "ask"]))


def test_year_fraction():
    t0 = datetime(2026, 1, 1)
    assert year_fraction(t0, t0 + timedelta(days=365)) == pytest.approx(1.0)
    assert year_fraction(t0, t0 + timedelta(hours=12)) == pytest.approx(0.5 / 365)


def test_forward_and_discount_recovered_from_parity():
    fit = implied_forward(synthetic_quotes(), T)
    assert fit.forward == pytest.approx(F, abs=1e-6)
    assert fit.discount == pytest.approx(np.exp(-R * T), abs=1e-9)
    assert fit.rate == pytest.approx(R, abs=1e-6)
    assert max(map(abs, fit.residuals)) < 1e-6


def test_forward_with_fixed_rate():
    fit = implied_forward(synthetic_quotes(), T, rate=R)
    assert fit.forward == pytest.approx(F, abs=1e-6)


def test_smile_recovers_the_vols_and_uses_otm_options():
    q = synthetic_quotes()
    sm = smile(q, implied_forward(q, T))
    np.testing.assert_allclose(sm["iv"], true_vol(sm["strike"].to_numpy()), atol=1e-7)
    assert (sm.loc[sm["strike"] < F, "kind"] == "p").all()
    assert (sm.loc[sm["strike"] >= F, "kind"] == "c").all()
    assert (sm["iv_bid"] <= sm["iv"]).all() and (sm["iv"] <= sm["iv_ask"]).all()
    s = summarize(sm)
    assert s.atm_vol == pytest.approx(0.20, abs=1e-4)
    assert s.skew_90_110 > 0


def test_load_quotes_validates_and_filters(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("kind,strike,bid\nc,100,1\n")
    with pytest.raises(ValueError, match="missing"):
        load_quotes(bad)
    ok = tmp_path / "ok.csv"
    ok.write_text("kind,strike,bid,ask\nCall,100,1,1.2\nput,100,0,0.1\nc,105,0.5,0.4\n")
    q = load_quotes(ok)
    assert list(q["kind"]) == ["c"] and q["mid"].iloc[0] == pytest.approx(1.1)


def test_real_spx_chain():
    quotes, meta = load_chain(DATA)
    assert meta.T * 365 == pytest.approx(22.73, abs=0.01)
    fit = implied_forward(quotes, meta.T, rate=meta.rate)
    assert abs(fit.forward / meta.spot - 1) < 0.01
    assert max(map(abs, fit.residuals)) < 3  # parity holds to within the bid-ask noise
    sm = smile(quotes, fit)
    s = summarize(sm)
    assert 0.10 < s.atm_vol < 0.40
    assert s.vol_90 > s.atm_vol > s.vol_110  # equity skew: downside strikes cost more
    check = flat_vol_check(sm, fit, s.atm_vol)
    deep_put = check.iloc[0]
    assert deep_put["kind"] == "p" and deep_put["mid"] > 100 * deep_put["flat_bs"]


def test_cli_smoke(capsys):
    main(["price", "--S", "100", "--K", "100", "--T", "1", "--r", "0.05", "--sigma", "0.2",
          "--paths", "20000"])
    assert "10.4506" in capsys.readouterr().out
    main(["iv", "--price", "10.4506", "--S", "100", "--K", "100", "--T", "1", "--r", "0.05"])
    assert "20.00" in capsys.readouterr().out
    main(["smile", str(DATA)])
    out = capsys.readouterr().out
    assert "Forward from put-call parity" in out and "skew" in out
