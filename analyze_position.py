"""
Existing Position Diagnostic & Action Plan Analyzer (Bot 1, Bot 2, Bot 3)
=========================================================================
Evaluates any currently held US stock/ETF position (including recent IPOs with < 200 bars)
using the trained PyTorch ensembles and exact ATR-based exit/risk rules from:
  - Bot 1: Balanced Risk-Adjusted AI (BiGRU-Attention)
  - Bot 2: Ultra-Conservative High-Win-Rate AI (Dilated SE-TCN)
  - Bot 3: Momentum & Trend-Following AI (Transformer)

Usage:
  python analyze_position.py --symbol ANT --entry 155.4 --shares 14 --current 150.9
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import numpy as np
import pandas as pd
from curl_cffi import requests as curl_requests

from bot1_balanced_quant import BalancedQuantBot
from bot2_high_winrate import HighWinRateQuantBot
from bot3_trend_momentum import TrendMomentumQuantBot
from quant_core.config import DEFAULT_CONFIG
from quant_core.data_loader import load_symbol_data
from quant_core.features import FEATURE_COLUMNS, _wilder_rsi
from quant_core.trainer import predict_ensemble_proba


def fetch_recent_daily_bars(symbol: str, range_str: str = "1y") -> pd.DataFrame:
    """Fetch daily OHLCV bars for any US ticker, including recent IPOs with fewer than 500 bars."""
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol.upper()}"
        f"?range={range_str}&interval=1d&includeAdjustedClose=true"
    )
    resp = curl_requests.get(url, impersonate="chrome", timeout=20)
    resp.raise_for_status()
    result = resp.json()["chart"]["result"][0]
    ts = result["timestamp"]
    q = result["indicators"]["quote"][0]
    adj = result["indicators"].get("adjclose", [{}])[0].get("adjclose", q["close"])

    df = pd.DataFrame(
        {
            "date": (
                pd.to_datetime(ts, unit="s", utc=True)
                .tz_convert("America/New_York")
                .tz_localize(None)
                .normalize()
            ),
            "open": pd.to_numeric(q["open"], errors="coerce"),
            "high": pd.to_numeric(q["high"], errors="coerce"),
            "low": pd.to_numeric(q["low"], errors="coerce"),
            "close": pd.to_numeric(q["close"], errors="coerce"),
            "adj_close": pd.to_numeric(adj, errors="coerce"),
            "volume": pd.to_numeric(q["volume"], errors="coerce"),
        }
    ).dropna(subset=["open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)

    valid_adj = df["adj_close"].notna() & (df["close"] > 0) & (df["adj_close"] > 0)
    factor = np.where(valid_adj, df["adj_close"] / df["close"], 1.0)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col] * factor
    return df[["date", "open", "high", "low", "close", "volume"]]


def compute_ipo_safe_features(df: pd.DataFrame, spy_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the exact 31 features from FEATURE_COLUMNS, safely falling back to expanding
    windows when a newly IPO'd stock has fewer than 60 or 200 trading days.
    """
    out = df.copy().sort_values("date").reset_index(drop=True)
    close = out["close"]
    high = out["high"]
    low = out["low"]
    open_p = out["open"]
    volume = out["volume"]

    prev_close = close.shift(1).fillna(open_p)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean()
    out["atr_14"] = atr_14

    log_c = np.log(close.clip(lower=1e-8))
    for h in (1, 2, 3, 5, 10, 20, 60):
        # For short IPO history where h >= len(df), anchor to first close
        out[f"ret_{h}d"] = log_c.diff(h).fillna(log_c - log_c.iloc[0])

    ret_1 = out["ret_1d"]
    out["atr_pct"] = atr_14 / (close + 1e-8)
    out["rvol_10"] = ret_1.rolling(10, min_periods=3).std().bfill() * np.sqrt(252.0)
    out["rvol_20"] = ret_1.rolling(20, min_periods=5).std().bfill() * np.sqrt(252.0)
    rvol_60 = ret_1.rolling(60, min_periods=5).std().bfill() * np.sqrt(252.0)
    out["vol_ratio_10_60"] = out["rvol_10"] / (rvol_60 + 1e-8)

    out["candle_body_atr"] = (close - open_p) / (atr_14 + 1e-8)
    out["intraday_pos"] = (close - low) / (high - low + 1e-8) - 0.5
    out["overnight_gap_atr"] = (open_p - prev_close) / (atr_14 + 1e-8)

    rsi_5 = _wilder_rsi(close, 5).fillna(50.0)
    rsi_14 = _wilder_rsi(close, 14).fillna(50.0)
    out["rsi_5"] = rsi_5
    out["rsi_14"] = rsi_14
    out["rsi_5_norm"] = (rsi_5 - 50.0) / 50.0
    out["rsi_14_norm"] = (rsi_14 - 50.0) / 50.0

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist_atr"] = (macd - macd_sig) / (atr_14 + 1e-8)

    sma5 = close.rolling(5, min_periods=1).mean()
    std5 = close.rolling(5, min_periods=2).std().bfill().fillna(1e-4)
    sma20 = close.rolling(20, min_periods=1).mean()
    std20 = close.rolling(20, min_periods=2).std().bfill().fillna(1e-4)
    sma50 = close.rolling(50, min_periods=1).mean()
    sma200 = close.rolling(200, min_periods=1).mean()

    out["sma5"] = sma5
    out["sma20"] = sma20
    out["sma50"] = sma50
    out["sma200"] = sma200

    out["bb_zscore_20"] = (close - sma20) / (std20 + 1e-8)
    out["zscore_5"] = (close - sma5) / (std5 + 1e-8)
    out["dist_sma20_atr"] = (close - sma20) / (atr_14 + 1e-8)
    out["dist_sma50_atr"] = (close - sma50) / (atr_14 + 1e-8)
    out["dist_sma200_pct"] = (close / (sma200 + 1e-8)) - 1.0

    high_20 = high.rolling(20, min_periods=1).max()
    low_20 = low.rolling(20, min_periods=1).min()
    out["high_20"] = high_20
    out["low_20"] = low_20
    out["donchian_pos_20"] = (close - low_20) / (high_20 - low_20 + 1e-8)

    net_move_14 = (close - close.shift(14).fillna(close.iloc[0])).abs()
    path_move_14 = close.diff().abs().fillna(0.0).rolling(14, min_periods=1).sum()
    out["efficiency_14"] = net_move_14 / (path_move_14 + 1e-8)

    log_vol = np.log1p(volume.clip(lower=0.0))
    out["vol_zscore_20"] = (
        (log_vol - log_vol.rolling(20, min_periods=2).mean())
        / (log_vol.rolling(20, min_periods=2).std() + 1e-8)
    ).fillna(0.0)
    signed_vol = np.sign(ret_1.fillna(0.0)) * volume
    out["vw_flow_10"] = signed_vol.rolling(10, min_periods=1).sum() / (
        volume.rolling(10, min_periods=1).sum() + 1e-8
    )

    spy = spy_df[["date", "close"]].copy().sort_values("date").reset_index(drop=True)
    spy_log = np.log(spy["close"].clip(lower=1e-8))
    spy["spy_ret_5d"] = spy_log.diff(5)
    spy["spy_ret_20d"] = spy_log.diff(20)
    spy["spy_rvol_20"] = spy_log.diff(1).rolling(20).std() * np.sqrt(252.0)
    spy_sma200 = spy["close"].rolling(200).mean()
    spy["spy_bull_regime"] = np.where(spy["close"] >= spy_sma200, 1.0, -1.0)

    out = out.merge(
        spy[["date", "spy_ret_5d", "spy_ret_20d", "spy_rvol_20", "spy_bull_regime"]],
        on="date",
        how="left",
    )
    out[["spy_ret_5d", "spy_ret_20d", "spy_rvol_20", "spy_bull_regime"]] = (
        out[["spy_ret_5d", "spy_ret_20d", "spy_rvol_20", "spy_bull_regime"]].ffill().bfill()
    )
    out["rel_strength_20d"] = out["ret_20d"] - out["spy_ret_20d"]

    for col in FEATURE_COLUMNS:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-10.0, 10.0)
    return out


def build_sequence_window(df: pd.DataFrame, seq_len: int) -> np.ndarray:
    """Extract last `seq_len` rows of features, left-padding with earliest bar if IPO history < seq_len."""
    mat = df[FEATURE_COLUMNS].values.astype(np.float32)
    if len(mat) >= seq_len:
        return mat[-seq_len:]
    pad_count = seq_len - len(mat)
    pad = np.repeat(mat[:1], pad_count, axis=0)
    return np.concatenate([pad, mat], axis=0)


def analyze_position(
    symbol: str,
    entry_price: float,
    shares: float,
    current_price: float | None = None,
    days_held: int = 1,
) -> Dict:
    spy_df = load_symbol_data("SPY", DEFAULT_CONFIG.data_start_date)
    asset_df = fetch_recent_daily_bars(symbol, range_str="1y")
    feat_df = compute_ipo_safe_features(asset_df, spy_df)

    last = feat_df.iloc[-1]
    mkt_close = float(last["close"])
    cur_price = float(current_price) if current_price is not None else mkt_close
    atr_14 = float(last["atr_14"])
    atr_pct = (atr_14 / cur_price) * 100.0

    cost_basis = entry_price * shares
    cur_value = cur_price * shares
    unrealized_pnl = cur_value - cost_basis
    unrealized_pct = (unrealized_pnl / cost_basis) * 100.0

    bots = [
        BalancedQuantBot(DEFAULT_CONFIG),
        HighWinRateQuantBot(DEFAULT_CONFIG),
        TrendMomentumQuantBot(DEFAULT_CONFIG),
    ]

    bot_plans: List[Dict] = []
    for bot in bots:
        bot.load_or_fit_live({"SPY": feat_df})  # loads pre-trained .pt checkpoint from checkpoints/
        assert bot.live_scaler is not None
        win = build_sequence_window(feat_df, bot.seq_len)
        x_s = bot.live_scaler.transform(win[None, :, :])
        prob = float(predict_ensemble_proba(bot.live_models, x_s)[0])
        regime_ok = bool(bot.candidate_mask(feat_df)[-1])

        tp_price = entry_price + bot.tp_atr_mult * atr_14
        sl_price = entry_price - bot.sl_atr_mult * atr_14
        be_trigger = (
            entry_price + bot.breakeven_trigger_atr * atr_14
            if getattr(bot, "breakeven_trigger_atr", None) is not None
            else None
        )

        tp_pnl = (tp_price - entry_price) * shares
        sl_pnl = (sl_price - entry_price) * shares
        tp_pct = ((tp_price / entry_price) - 1.0) * 100.0
        sl_pct = ((sl_price / entry_price) - 1.0) * 100.0

        # Determine exact holding action relative to bot's rules
        if cur_price <= sl_price:
            status = "STOP_LOSS_TRIGGERED"
        elif cur_price >= tp_price:
            status = "TAKE_PROFIT_REACHED"
        elif days_held >= bot.max_hold_days:
            status = "TIME_EXIT_DUE"
        else:
            status = "HOLD_WITH_BRACKET"

        # Add-on / dip buy signal check from current price
        add_on_signal = bool(regime_ok and prob >= bot.live_threshold)

        bot_plans.append(
            {
                "bot_id": bot.bot_id,
                "bot_name": bot.bot_name,
                "ai_probability": round(prob, 4),
                "threshold_tau": round(bot.live_threshold, 4),
                "regime_filter_pass": regime_ok,
                "new_entry_or_addon_signal": "BUY" if add_on_signal else "NO_ADDON",
                "position_status": status,
                "take_profit_price": round(tp_price, 2),
                "take_profit_pct_from_entry": round(tp_pct, 2),
                "take_profit_pnl_usd": round(tp_pnl, 2),
                "stop_loss_price": round(sl_price, 2),
                "stop_loss_pct_from_entry": round(sl_pct, 2),
                "stop_loss_pnl_usd": round(sl_pnl, 2),
                "breakeven_trigger_price": round(be_trigger, 2) if be_trigger else None,
                "trailing_stop_atr": round(bot.sl_atr_mult * atr_14, 2) if bot.bot_id == "bot3_trend_momentum" else None,
                "max_hold_days": bot.max_hold_days,
                "remaining_hold_days": max(0, bot.max_hold_days - days_held),
            }
        )

    return {
        "symbol": symbol.upper(),
        "total_trading_days_available": int(len(feat_df)),
        "ipo_short_history_warning": len(feat_df) < 200,
        "as_of_date": pd.Timestamp(last["date"]).strftime("%Y-%m-%d"),
        "position": {
            "entry_price": entry_price,
            "shares": shares,
            "cost_basis_usd": round(cost_basis, 2),
            "current_price": cur_price,
            "market_close": round(mkt_close, 2),
            "current_value_usd": round(cur_value, 2),
            "unrealized_pnl_usd": round(unrealized_pnl, 2),
            "unrealized_pnl_pct": round(unrealized_pct, 2),
            "days_held": days_held,
        },
        "technicals": {
            "atr_14_usd": round(atr_14, 2),
            "atr_14_pct": round(atr_pct, 2),
            "annualized_vol_20d_pct": round(float(last["rvol_20"]) * 100.0, 1),
            "rsi_5": round(float(last["rsi_5"]), 1),
            "rsi_14": round(float(last["rsi_14"]), 1),
            "zscore_5": round(float(last["zscore_5"]), 2),
            "sma_5": round(float(last["sma5"]), 2),
            "sma_20": round(float(last["sma20"]), 2),
            "high_20d": round(float(last["high_20"]), 2),
            "low_20d": round(float(last["low_20"]), 2),
            "donchian_pos_20_pct": round(float(last["donchian_pos_20"]) * 100.0, 1),
            "spy_bull_regime": bool(float(last["spy_bull_regime"]) > 0),
        },
        "bot_plans": bot_plans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze an existing US Stock/ETF position using Bots 1, 2, and 3.")
    parser.add_argument("--symbol", required=True, help="Ticker symbol (e.g. ANT, NVDA, SPY)")
    parser.add_argument("--entry", type=float, required=True, help="Average entry price in USD")
    parser.add_argument("--shares", type=float, required=True, help="Number of shares held")
    parser.add_argument("--current", type=float, default=None, help="Optional current/after-hours price override")
    parser.add_argument("--days-held", type=int, default=1, help="Trading days held so far (default: 1)")
    args = parser.parse_args()

    report = analyze_position(
        symbol=args.symbol,
        entry_price=args.entry,
        shares=args.shares,
        current_price=args.current,
        days_held=args.days_held,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
