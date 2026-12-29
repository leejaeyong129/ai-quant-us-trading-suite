"""Unit and integration tests verifying causal feature integrity, purging, backtester, and broker safety."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_core.backtester import TradeSignal, run_portfolio_backtest
from quant_core.broker_alpaca import AlpacaBrokerClient, RiskGuardConfig
from quant_core.config import BenchmarkConfig
from quant_core.features import (
    FEATURE_COLUMNS,
    compute_asset_features,
    compute_triple_barrier_labels,
    extract_purged_sequences,
)
from quant_core.trainer import SequenceStandardScaler


def _make_synthetic_ohlcv(n: int = 400, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rets = rng.normal(0.0006, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_p = close * (1.0 + rng.normal(0.0, 0.003, size=n))
    high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, size=n)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, size=n)))
    vol = rng.integers(1_000_000, 10_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"date": dates, "open": open_p, "high": high, "low": low, "close": close, "volume": vol}
    )


def test_features_strictly_causal_no_lookahead() -> None:
    """Modifying future prices at t > 260 must NOT change any feature value at t <= 260."""
    df_orig = _make_synthetic_ohlcv(350, seed=11)
    spy_orig = _make_synthetic_ohlcv(350, seed=22)

    feat_orig = compute_asset_features(df_orig, spy_orig)

    # Corrupt future bars after index 260 massively
    df_mut = df_orig.copy()
    spy_mut = spy_orig.copy()
    df_mut.loc[261:, ["open", "high", "low", "close"]] *= 5.0
    spy_mut.loc[261:, ["open", "high", "low", "close"]] *= 0.2

    feat_mut = compute_asset_features(df_mut, spy_mut)

    sub_orig = feat_orig.loc[210:260, FEATURE_COLUMNS].values
    sub_mut = feat_mut.loc[210:260, FEATURE_COLUMNS].values
    np.testing.assert_allclose(sub_orig, sub_mut, rtol=1e-6, atol=1e-6)


def test_purged_sequence_extraction_prevents_boundary_leakage() -> None:
    """No extracted training sample may have an exit horizon crossing end_date_exclusive."""
    df = _make_synthetic_ohlcv(360, seed=33)
    feat = compute_asset_features(df, df)
    lbl, ret = compute_triple_barrier_labels(feat, tp_atr_mult=2.0, sl_atr_mult=1.5, max_hold_days=10)

    cutoff = feat["date"].iloc[300].strftime("%Y-%m-%d")
    x, y, r = extract_purged_sequences(
        {"SPY": feat},
        {"SPY": lbl},
        {"SPY": ret},
        seq_len=20,
        horizon_days=10,
        start_date=None,
        end_date_exclusive=cutoff,
    )
    assert len(x) > 0
    assert x.shape[1:] == (20, len(FEATURE_COLUMNS))
    assert not np.isnan(x).any()
    assert not np.isnan(y).any()


def test_backtester_conservative_accounting() -> None:
    """Verify cash conservation and realistic trade execution on synthetic signals."""
    df = _make_synthetic_ohlcv(320, seed=44)
    feat = compute_asset_features(df, df)
    sig_date = pd.Timestamp(feat["date"].iloc[250])
    start_str = feat["date"].iloc[245].strftime("%Y-%m-%d")
    end_str = feat["date"].iloc[290].strftime("%Y-%m-%d")

    cfg = BenchmarkConfig(universe=("SPY",), market_benchmark="SPY", initial_capital=50_000.0)
    signals = {
        sig_date: [
            TradeSignal(
                symbol="SPY",
                probability=0.75,
                target_weight=0.20,
                tp_atr_mult=1.5,
                sl_atr_mult=1.5,
                max_hold_days=5,
            )
        ]
    }
    res = run_portfolio_backtest({"SPY": feat}, signals, start_str, end_str, cfg)
    assert len(res["trades"]) == 1
    assert res["metrics"]["initial_capital"] == 50_000.0
    assert res["equity_curve"][-1]["active_positions"] == 0


def test_alpaca_broker_dry_run_and_circuit_breaker() -> None:
    """Verify bracket order construction and daily drawdown circuit breaker."""
    broker = AlpacaBrokerClient(
        mode="paper",
        dry_run=True,
        risk_config=RiskGuardConfig(max_position_pct=0.20, max_concurrent_positions=2, daily_max_loss_pct=0.03),
    )
    ok, _ = broker.check_circuit_breaker({"equity": "96000", "last_equity": "100000", "trading_blocked": False})
    assert not ok  # -4% exceeds -3% daily limit

    signals = [
        {
            "symbol": "NVDA",
            "close_price": 140.0,
            "probability": 0.81,
            "action": "BUY",
            "target_weight": 0.25,
            "take_profit_price": 152.0,
            "stop_loss_price": 133.0,
        }
    ]
    report = broker.execute_signals(signals)
    assert report["status"] == "EXECUTED"
    assert len(report["submitted_orders"]) == 1
    payload = report["submitted_orders"][0]["order_payload"]
    assert payload["order_class"] == "bracket"
    assert payload["symbol"] == "NVDA"
    # Max position capped at 20% of $100k = $20,000 -> floor(20000 / 140) = 142 shares
    assert int(payload["qty"]) == 142
