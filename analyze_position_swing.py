"""
Existing Position Diagnostic & Swing Action Plan Analyzer (Bot 1, Bot 2, Bot 3)
===============================================================================
Evaluates any currently held US stock/ETF position (including recent IPOs with < 200 bars)
for multi-day swing management using the trained PyTorch ensembles and ATR-based risk rules:
  - Bot 1: Balanced Risk-Adjusted AI (BiGRU-Attention)
  - Bot 2: Ultra-Conservative High-Win-Rate AI (Dilated SE-TCN)
  - Bot 3: Momentum & Trend-Following AI (Transformer)

Usage:
  python analyze_position_swing.py --symbol ANT --entry 155.4 --shares 14 --current 153.4
  python analyze_position_swing.py --symbol MSTR --entry 66.7 --shares 15 --current 66.84 --fee-pct 0.002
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


def apply_live_price_override(df: pd.DataFrame, current_price: float | None) -> tuple[pd.DataFrame, float, bool]:
    """
    Reflect `--current` (live/premarket/after-hours price) into the OHLCV DataFrame
    before feature computation so RSI, Z-scores, ATR, and AI probabilities stay up to date.
    Returns: (updated_df, last_completed_close, live_override_applied)
    """
    out = df.copy().sort_values("date").reset_index(drop=True)
    last_completed_close = float(out["close"].iloc[-1])

    if current_price is None or current_price <= 0:
        return out, last_completed_close, False

    cur_p = float(current_price)
    today_et = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    last_date = pd.Timestamp(out["date"].iloc[-1]).normalize()

    if last_date >= today_et:
        idx = out.index[-1]
        out.loc[idx, "close"] = cur_p
        out.loc[idx, "high"] = max(float(out.loc[idx, "high"]), cur_p)
        out.loc[idx, "low"] = min(float(out.loc[idx, "low"]), cur_p)
    else:
        median_vol = float(out["volume"].tail(20).median()) if len(out) > 0 else 0.0
        live_row = pd.DataFrame(
            [
                {
                    "date": today_et,
                    "open": last_completed_close,
                    "high": max(last_completed_close, cur_p),
                    "low": min(last_completed_close, cur_p),
                    "close": cur_p,
                    "volume": median_vol,
                }
            ]
        )
        out = pd.concat([out, live_row], ignore_index=True)

    return out, last_completed_close, True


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


def build_swing_warnings(
    feat_df: pd.DataFrame,
    cur_price: float,
    atr_pct: float,
    spy_bull: bool,
) -> List[str]:
    """Generate swing-specific risk warnings to prevent catching falling knives or dead-range stocks."""
    last = feat_df.iloc[-1]
    warnings: List[str] = []

    if len(feat_df) < 200:
        warnings.append("IPO_SHORT_HISTORY (<200 bars): 장기 추세/200일선 신뢰도 낮음, 락업 일정 별도 확인 필요")
    if cur_price < float(last["sma20"]) and cur_price < float(last["sma50"]):
        warnings.append("DOWNTREND_BELOW_SMA20_AND_SMA50: 20일·50일선 모두 하회 중 (역추세 물타기 금지)")
    if atr_pct < 2.0:
        warnings.append("LOW_SWING_VOLATILITY (ATR < 2.0%): 일봉 변동성이 너무 낮아 스윙 효율 떨어짐")
    elif atr_pct > 8.0:
        warnings.append("EXTREME_VOLATILITY (ATR > 8.0%): 고변동성 종목, 비중 15~20% 이하 축소 권장")
    if not spy_bull:
        warnings.append("BEAR_MARKET_REGIME (SPY < SMA200): 지수 약세 구간, 보수적 손절 적용 권장")

    return warnings


def analyze_position(
    symbol: str,
    entry_price: float,
    shares: float,
    current_price: float | None = None,
    days_held: int = 1,
    round_trip_fee_pct: float = 0.002,
) -> Dict:
    spy_df = load_symbol_data("SPY", DEFAULT_CONFIG.data_start_date)
    raw_df = fetch_recent_daily_bars(symbol, range_str="1y")
    asset_df, mkt_close, live_override_applied = apply_live_price_override(raw_df, current_price)
    feat_df = compute_ipo_safe_features(asset_df, spy_df)

    last = feat_df.iloc[-1]
    cur_price = float(last["close"])
    atr_14 = float(last["atr_14"])
    atr_pct = (atr_14 / cur_price) * 100.0
    spy_bull = bool(float(last["spy_bull_regime"]) > 0)

    cost_basis = entry_price * shares
    cur_value = cur_price * shares
    est_round_trip_fee_usd = cost_basis * round_trip_fee_pct
    real_breakeven_price = entry_price * (1.0 + round_trip_fee_pct)

    gross_pnl = cur_value - cost_basis
    net_pnl = gross_pnl - est_round_trip_fee_usd
    net_pnl_pct = (net_pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0

    in_downtrend = cur_price < float(last["sma20"]) and cur_price < float(last["sma50"])
    swing_warnings = build_swing_warnings(feat_df, cur_price, atr_pct, spy_bull)

    bots = [
        BalancedQuantBot(DEFAULT_CONFIG),
        HighWinRateQuantBot(DEFAULT_CONFIG),
        TrendMomentumQuantBot(DEFAULT_CONFIG),
    ]

    bot_plans: List[Dict] = []
    for bot in bots:
        bot.load_or_fit_live({"SPY": feat_df})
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

        # Effective stop-loss moves up to real breakeven once BE trigger is hit
        effective_sl_price = sl_price
        breakeven_active = bool(be_trigger is not None and cur_price >= be_trigger)
        if breakeven_active:
            effective_sl_price = max(sl_price, real_breakeven_price)

        trailing_stop_price = None
        if bot.bot_id == "bot3_trend_momentum":
            trailing_stop_price = max(effective_sl_price, cur_price - bot.sl_atr_mult * atr_14)

        tp_net_pnl = (tp_price - entry_price) * shares - est_round_trip_fee_usd
        sl_net_pnl = (effective_sl_price - entry_price) * shares - est_round_trip_fee_usd
        tp_pct = ((tp_price / entry_price) - 1.0) * 100.0
        sl_pct = ((effective_sl_price / entry_price) - 1.0) * 100.0
        rr_ratio = round(tp_pct / abs(sl_pct), 2) if sl_pct < 0 else None

        if cur_price <= effective_sl_price:
            status = "STOP_LOSS_TRIGGERED"
        elif cur_price >= tp_price:
            status = "TAKE_PROFIT_REACHED"
        elif days_held >= bot.max_hold_days:
            status = "TIME_EXIT_DUE"
        elif breakeven_active:
            status = "HOLD_WITH_BREAKEVEN_STOP"
        else:
            status = "HOLD_WITH_BRACKET"

        raw_signal = bool(regime_ok and prob >= bot.live_threshold)
        # Swing safety: block add-on signal if stock is below both SMA20 and SMA50
        safe_addon_signal = bool(raw_signal and not in_downtrend)

        bot_plans.append(
            {
                "bot_id": bot.bot_id,
                "bot_name": bot.bot_name,
                "ai_probability": round(prob, 4),
                "threshold_tau": round(bot.live_threshold, 4),
                "regime_filter_pass": regime_ok,
                "raw_model_signal": "BUY" if raw_signal else "WAIT",
                "swing_safe_addon_signal": "BUY" if safe_addon_signal else "NO_ADDON",
                "position_status": status,
                "take_profit_price": round(tp_price, 2),
                "take_profit_pct_from_entry": round(tp_pct, 2),
                "take_profit_net_pnl_usd": round(tp_net_pnl, 2),
                "stop_loss_price": round(effective_sl_price, 2),
                "stop_loss_pct_from_entry": round(sl_pct, 2),
                "stop_loss_net_pnl_usd": round(sl_net_pnl, 2),
                "risk_reward_ratio": rr_ratio,
                "breakeven_trigger_price": round(be_trigger, 2) if be_trigger else None,
                "breakeven_stop_active": breakeven_active,
                "trailing_stop_price": round(trailing_stop_price, 2) if trailing_stop_price else None,
                "max_hold_days": bot.max_hold_days,
                "remaining_hold_days": max(0, bot.max_hold_days - days_held),
            }
        )

    # Consensus summary across the 3 swing bots
    stop_votes = sum(1 for b in bot_plans if b["position_status"] == "STOP_LOSS_TRIGGERED")
    tp_votes = sum(1 for b in bot_plans if b["position_status"] == "TAKE_PROFIT_REACHED")
    time_exit_votes = sum(1 for b in bot_plans if b["position_status"] == "TIME_EXIT_DUE")
    safe_buy_votes = sum(1 for b in bot_plans if b["swing_safe_addon_signal"] == "BUY")
    avg_prob = float(np.mean([b["ai_probability"] for b in bot_plans]))

    if stop_votes >= 2:
        consensus_action = "STOP_LOSS_NOW (2/3 이상 손절선 이탈)"
    elif tp_votes >= 2:
        consensus_action = "TAKE_PROFIT_PARTIAL_OR_FULL (2/3 이상 익절 목표 도달)"
    elif time_exit_votes >= 2:
        consensus_action = "TIME_EXIT_REVIEW (최대 보유 기간 도달, 정리 검토)"
    elif any(b["breakeven_stop_active"] for b in bot_plans):
        consensus_action = "HOLD_AND_MOVE_SL_TO_BREAKEVEN (본전 스탑 상향 후 추세 추종)"
    else:
        consensus_action = "HOLD_WITH_BRACKET (익절/손절 예약 유지)"

    if in_downtrend:
        addon_verdict = "BLOCKED (20·50일선 하회 하락 추세 — 물타기 금지)"
    elif safe_buy_votes >= 2:
        addon_verdict = f"ALLOW_ADDON ({safe_buy_votes}/3 봇 동의 — 분할 비중 30% 한도 내)"
    else:
        addon_verdict = f"NO_ADDON ({safe_buy_votes}/3 봇만 동의 — 관망)"

    return {
        "mode": "SWING_POSITION_ANALYZER",
        "symbol": symbol.upper(),
        "total_trading_days_available": int(len(raw_df)),
        "as_of_date": pd.Timestamp(last["date"]).strftime("%Y-%m-%d"),
        "live_price_applied_to_model": live_override_applied,
        "swing_summary": {
            "consensus_action": consensus_action,
            "addon_verdict": addon_verdict,
            "bots_agreeing_safe_buy": f"{safe_buy_votes}/3",
            "avg_ai_probability": round(avg_prob, 4),
            "warnings": swing_warnings,
        },
        "position": {
            "entry_price": entry_price,
            "real_breakeven_price": round(real_breakeven_price, 2),
            "shares": shares,
            "cost_basis_usd": round(cost_basis, 2),
            "current_price": round(cur_price, 2),
            "last_regular_close": round(mkt_close, 2),
            "current_value_usd": round(cur_value, 2),
            "round_trip_fee_pct": round(round_trip_fee_pct * 100.0, 2),
            "est_round_trip_fee_usd": round(est_round_trip_fee_usd, 2),
            "gross_unrealized_pnl_usd": round(gross_pnl, 2),
            "net_unrealized_pnl_usd": round(net_pnl, 2),
            "net_unrealized_pnl_pct": round(net_pnl_pct, 2),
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
            "sma_50": round(float(last["sma50"]), 2),
            "high_20d": round(float(last["high_20"]), 2),
            "low_20d": round(float(last["low_20"]), 2),
            "donchian_pos_20_pct": round(float(last["donchian_pos_20"]) * 100.0, 1),
            "spy_bull_regime": spy_bull,
        },
        "bot_plans": bot_plans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze an existing US Stock/ETF swing position using Bots 1, 2, and 3."
    )
    parser.add_argument("--symbol", required=True, help="Ticker symbol (e.g. ANT, NVDA, SPY)")
    parser.add_argument("--entry", type=float, required=True, help="Average entry price in USD")
    parser.add_argument("--shares", type=float, required=True, help="Number of shares held")
    parser.add_argument("--current", type=float, default=None, help="Optional current/after-hours price override")
    parser.add_argument("--days-held", type=int, default=1, help="Trading days held so far (default: 1)")
    parser.add_argument(
        "--fee-pct",
        type=float,
        default=0.002,
        help="Estimated round-trip fee ratio (default: 0.002 = 0.2%%)",
    )
    args = parser.parse_args()

    report = analyze_position(
        symbol=args.symbol,
        entry_price=args.entry,
        shares=args.shares,
        current_price=args.current,
        days_held=args.days_held,
        round_trip_fee_pct=args.fee_pct,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
