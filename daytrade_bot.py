"""
US Intraday / Day-Trading Scanner & Live 1m/5m Position Analyzer
================================================================
Uses live Yahoo Finance premarket/regular/after-hours intraday bars (`includePrePost=true`)
plus daily ATR% to:
  1) Scan tickers and filter out low-volatility / dead-range / falling-knife traps
     (e.g., rejects ATR < 3.5% or weak volume; flags >5% gap-ups as WAIT_PULLBACK)
  2) Diagnose an active day-trade position using live 1m VWAP, EMA9/EMA21,
     volume surge vs 20-bar MA, and Toss 0.2% round-trip fee-adjusted TP/SL levels.

Dependencies: numpy, pandas, curl_cffi (same as existing project)

Usage:
  # 1. Scan watchlist for today's best day-trade setups
  python daytrade_bot.py --scan --symbols MSTR ANT NVDA USAR TSLA IONQ RBLX

  # 2. Live 1m diagnostic for an active day-trade position
  python daytrade_bot.py --symbol MSTR --entry 66.7 --shares 15 --fee-pct 0.002
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

import numpy as np
import pandas as pd
from curl_cffi import requests as curl_requests

DEFAULT_WATCHLIST = [
    "MSTR",
    "ANT",
    "NVDA",
    "TSLA",
    "USAR",
    "IONQ",
    "RBLX",
    "RIOT",
    "COIN",
    "PLTR",
]


_HTTP_SESSION = curl_requests.Session(impersonate="chrome")


def fetch_yahoo_bars(
    symbol: str,
    range_str: str,
    interval: str,
    include_prepost: bool = True,
) -> pd.DataFrame:
    """Fetch OHLCV bars from Yahoo Finance in America/New_York time."""
    prepost = "true" if include_prepost else "false"
    hosts = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
    last_err: Exception | None = None
    data = None
    for attempt in range(4):
        host = hosts[attempt % len(hosts)]
        url = (
            f"https://{host}/v8/finance/chart/{symbol.upper()}"
            f"?range={range_str}&interval={interval}&includePrePost={prepost}&includeAdjustedClose=true"
        )
        try:
            resp = _HTTP_SESSION.get(url, timeout=20)
            resp.raise_for_status()
            data = resp.json()["chart"]["result"][0]
            break
        except Exception as exc:
            last_err = exc
    if data is None:
        raise RuntimeError(f"Failed to fetch Yahoo bars for {symbol}: {last_err}") from last_err

    ts = data.get("timestamp") or []
    q = data["indicators"]["quote"][0]

    df = pd.DataFrame(
        {
            "dt": (
                pd.to_datetime(ts, unit="s", utc=True)
                .tz_convert("America/New_York")
                .tz_localize(None)
            ),
            "open": pd.to_numeric(q.get("open"), errors="coerce"),
            "high": pd.to_numeric(q.get("high"), errors="coerce"),
            "low": pd.to_numeric(q.get("low"), errors="coerce"),
            "close": pd.to_numeric(q.get("close"), errors="coerce"),
            "volume": pd.to_numeric(q.get("volume"), errors="coerce"),
        }
    )
    df["volume"] = df["volume"].fillna(0.0)
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df.drop_duplicates(subset=["dt"], keep="last").sort_values("dt").reset_index(drop=True)


def compute_daily_metrics(symbol: str) -> Dict:
    """Compute daily ATR_14%, previous regular close, and 20-day avg daily volume."""
    ddf = fetch_yahoo_bars(symbol, range_str="2mo", interval="1d", include_prepost=False)
    if len(ddf) < 2:
        raise ValueError(f"Insufficient daily data for {symbol}")

    close = ddf["close"]
    high = ddf["high"]
    low = ddf["low"]
    prev_close = close.shift(1).fillna(ddf["open"])
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr_14 = float(tr.ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean().iloc[-1])

    today_et = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    last_bar_date = pd.Timestamp(ddf["dt"].iloc[-1]).normalize()
    if last_bar_date >= today_et and len(ddf) >= 2:
        prev_reg_close = float(ddf["close"].iloc[-2])
        prev_day_low = float(ddf["low"].iloc[-2])
        prev_day_high = float(ddf["high"].iloc[-2])
    else:
        prev_reg_close = float(ddf["close"].iloc[-1])
        prev_day_low = float(ddf["low"].iloc[-1])
        prev_day_high = float(ddf["high"].iloc[-1])

    sma20 = float(close.rolling(20, min_periods=1).mean().iloc[-1])
    avg_vol_20d = float(ddf["volume"].tail(20).mean())
    atr_pct = (atr_14 / prev_reg_close) * 100.0 if prev_reg_close > 0 else 0.0

    return {
        "prev_close": prev_reg_close,
        "prev_day_high": prev_day_high,
        "prev_day_low": prev_day_low,
        "daily_sma20": sma20,
        "daily_atr_14": atr_14,
        "daily_atr_pct": atr_pct,
        "avg_vol_20d": avg_vol_20d,
    }


def add_intraday_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add session VWAP, EMA9, EMA21, 5-bar/20-bar Vol MA, and intraday ATR."""
    out = df.copy()
    out["session_date"] = out["dt"].dt.normalize()
    latest_date = out["session_date"].iloc[-1]
    cur = out[out["session_date"] == latest_date].copy().reset_index(drop=True)

    typical = (cur["high"] + cur["low"] + cur["close"]) / 3.0
    cum_vol = cur["volume"].cumsum()
    cum_pv = (typical * cur["volume"]).cumsum()
    cur["vwap"] = np.where(cum_vol > 0, cum_pv / cum_vol, cur["close"])

    cur["ema9"] = cur["close"].ewm(span=9, adjust=False).mean()
    cur["ema21"] = cur["close"].ewm(span=21, adjust=False).mean()
    cur["vol_ma20"] = cur["volume"].rolling(20, min_periods=1).mean()

    prev_c = cur["close"].shift(1).fillna(cur["open"])
    tr = pd.concat(
        [cur["high"] - cur["low"], (cur["high"] - prev_c).abs(), (cur["low"] - prev_c).abs()],
        axis=1,
    ).max(axis=1)
    cur["intra_atr"] = tr.ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean()
    return cur


def get_session_tag(dt_et: pd.Timestamp) -> str:
    mins = dt_et.hour * 60 + dt_et.minute
    if mins < 9 * 60 + 30:
        return "PREMARKET"
    if mins < 9 * 60 + 45:
        return "OPENING_15M_HIGH_NOISE"
    if mins < 16 * 60:
        return "REGULAR_SESSION"
    return "AFTER_HOURS"


def scan_ticker_for_daytrade(
    symbol: str,
    min_atr_pct: float = 3.5,
    min_rvol: float = 1.2,
    fee_pct: float = 0.002,
) -> Dict:
    """Score a ticker strictly for intraday day-trading (momentum + liquidity + risk rules)."""
    daily = compute_daily_metrics(symbol)
    raw_5m = fetch_yahoo_bars(symbol, range_str="5d", interval="5m", include_prepost=True)
    if raw_5m.empty:
        return {"symbol": symbol.upper(), "error": "No intraday data"}

    cur = add_intraday_indicators(raw_5m)
    last = cur.iloc[-1]
    cur_price = float(last["close"])
    vwap = float(last["vwap"])
    ema9 = float(last["ema9"])
    ema21 = float(last["ema21"])
    intra_atr = float(last["intra_atr"])
    session_tag = get_session_tag(pd.Timestamp(last["dt"]))

    gap_or_chg_pct = ((cur_price / daily["prev_close"]) - 1.0) * 100.0
    session_high = float(cur["high"].max())
    session_low = float(cur["low"].min())
    session_vol = float(cur["volume"].sum())
    vol_vs_ma20 = float(last["volume"] / (last["vol_ma20"] + 1e-8))

    # Compare today's cumulative volume against same time-of-day on prior days
    raw_5m["session_date"] = raw_5m["dt"].dt.normalize()
    raw_5m["hm"] = raw_5m["dt"].dt.hour * 60 + raw_5m["dt"].dt.minute
    latest_date = raw_5m["session_date"].iloc[-1]
    latest_hm = int(last["dt"].hour * 60 + last["dt"].minute)
    prior_same_time = (
        raw_5m[(raw_5m["session_date"] < latest_date) & (raw_5m["hm"] <= latest_hm)]
        .groupby("session_date")["volume"]
        .sum()
    )
    avg_prior_vol = float(prior_same_time.mean()) if len(prior_same_time) > 0 else 0.0
    rvol = round(session_vol / avg_prior_vol, 2) if avg_prior_vol > 0 else 1.0

    # Hard day-trade rejection filters (eliminates PATH / CPNG / falling knives)
    reject_reasons: List[str] = []
    warnings: List[str] = []

    if daily["daily_atr_pct"] < min_atr_pct:
        reject_reasons.append(f"LOW_VOLATILITY (일봉 ATR {daily['daily_atr_pct']:.1f}% < {min_atr_pct}%)")
    if rvol < min_rvol and session_vol < 300_000:
        reject_reasons.append(f"WEAK_VOLUME (RVOL {rvol:.2f}x < {min_rvol}x)")
    if cur_price < vwap and cur_price < ema21:
        reject_reasons.append("BELOW_VWAP_AND_EMA21 (단기 하락 추세)")

    if gap_or_chg_pct >= 5.0:
        warnings.append(f"GAP_UP_EXTENDED (+{gap_or_chg_pct:.1f}%): 장전 추격 금지, 개장 후 VWAP/눌림목 대기")
    elif gap_or_chg_pct <= -4.0:
        warnings.append(f"HEAVY_DROP ({gap_or_chg_pct:.1f}%): 칼날 잡기 주의, 전일 저점 지지 확인 필수")
    if session_tag == "OPENING_15M_HIGH_NOISE":
        warnings.append("OPENING_15M_RULE: 개장 후 15분(23:30~23:45 KST) 노이즈 구간 — 방향 확인 후 진입")

    # Day-trade score (0~100)
    score = 0
    if daily["daily_atr_pct"] >= min_atr_pct:
        score += 25
    if rvol >= 1.5 or session_vol >= 1_000_000:
        score += 25
    elif rvol >= min_rvol:
        score += 15
    if cur_price >= vwap:
        score += 20
    if ema9 >= ema21:
        score += 15
    if cur_price >= daily["daily_sma20"]:
        score += 15

    # Actionable intraday plan (fee-adjusted)
    sl_dist = max(intra_atr * 2.5, cur_price * 0.015)  # min 1.5% stop
    entry_ref = min(cur_price, vwap) if gap_or_chg_pct >= 5.0 else cur_price
    sl_price = max(session_low * 0.997, entry_ref - sl_dist)
    risk = max(entry_ref - sl_price, cur_price * 0.012)
    tp1_price = entry_ref + max(risk * 1.3, entry_ref * (fee_pct + 0.018))
    tp2_price = entry_ref + max(risk * 2.2, entry_ref * (fee_pct + 0.035))

    if reject_reasons:
        verdict = "PASS (단타 부적합)"
    elif gap_or_chg_pct >= 5.0:
        verdict = "WATCH_PULLBACK (수급 강함 — VWAP/눌림목 대기)"
    elif score >= 75:
        verdict = "TOP_CANDIDATE (단타 진입 후보 — 비중 20~30% 이내)"
    else:
        verdict = "WATCHLIST (추세/거래량 추가 확인)"

    return {
        "symbol": symbol.upper(),
        "score": score,
        "verdict": verdict,
        "session": session_tag,
        "last_bar_et": pd.Timestamp(last["dt"]).strftime("%Y-%m-%d %H:%M"),
        "price": round(cur_price, 2),
        "change_vs_prev_close_pct": round(gap_or_chg_pct, 2),
        "daily_atr_pct": round(daily["daily_atr_pct"], 2),
        "session_volume": int(session_vol),
        "rvol_same_time": rvol,
        "last_5m_vol_vs_ma20": round(vol_vs_ma20, 2),
        "levels": {
            "vwap": round(vwap, 2),
            "ema9": round(ema9, 2),
            "ema21": round(ema21, 2),
            "session_high": round(session_high, 2),
            "session_low": round(session_low, 2),
            "prev_day_low": round(daily["prev_day_low"], 2),
        },
        "daytrade_plan": {
            "ideal_entry_ref": round(entry_ref, 2),
            "real_breakeven": round(entry_ref * (1.0 + fee_pct), 2),
            "tp1_half_exit": round(tp1_price, 2),
            "tp2_full_exit": round(tp2_price, 2),
            "stop_loss": round(sl_price, 2),
            "rr_to_tp2": round((tp2_price - entry_ref) / max(entry_ref - sl_price, 1e-6), 2),
        },
        "reject_reasons": reject_reasons,
        "warnings": warnings,
    }


def analyze_intraday_position(
    symbol: str,
    entry_price: float,
    shares: float,
    fee_pct: float = 0.002,
) -> Dict:
    """Live 1-minute diagnostic for an active day-trade position."""
    daily = compute_daily_metrics(symbol)
    raw_1m = fetch_yahoo_bars(symbol, range_str="1d", interval="1m", include_prepost=True)
    if raw_1m.empty:
        raise ValueError(f"No live 1m data available for {symbol}")

    cur = add_intraday_indicators(raw_1m)
    last = cur.iloc[-1]
    cur_price = float(last["close"])
    vwap = float(last["vwap"])
    ema9 = float(last["ema9"])
    ema21 = float(last["ema21"])
    intra_atr = float(last["intra_atr"])
    vol_vs_ma20 = float(last["volume"] / (last["vol_ma20"] + 1e-8))
    session_tag = get_session_tag(pd.Timestamp(last["dt"]))

    cost_basis = entry_price * shares
    est_fee = cost_basis * fee_pct
    real_be = entry_price * (1.0 + fee_pct)
    gross_pnl = (cur_price - entry_price) * shares
    net_pnl = gross_pnl - est_fee
    net_pnl_pct = (net_pnl / cost_basis) * 100.0 if cost_basis > 0 else 0.0

    # Intraday bracket (min 1.5% stop, wider TP than SL)
    sl_dist = max(intra_atr * 4.0, entry_price * 0.018)
    sl_price = round(entry_price - sl_dist, 2)
    tp1_price = round(entry_price + sl_dist * 1.4, 2)
    tp2_price = round(entry_price + sl_dist * 2.3, 2)

    if cur_price <= sl_price:
        action = "STOP_LOSS_NOW (손절선 이탈 — 물타기 금지, 즉시 정리)"
    elif cur_price >= tp2_price:
        action = "TAKE_PROFIT_FULL (2차 익절 도달 — 전량 정리 또는 1분봉 5선 이탈 시 청산)"
    elif cur_price >= tp1_price:
        action = "TAKE_PROFIT_HALF (1차 익절 도달 — 절반 익절 후 나머지는 본전 스탑 상향)"
    elif cur_price < vwap and ema9 < ema21:
        action = "CAUTION_BELOW_VWAP (VWAP·이평선 하회 — 반등 시 본전/약손절 정리 우선)"
    else:
        action = "HOLD_ABOVE_VWAP (VWAP 위 유지 중 — 1차 익절/손절 예약 유지)"

    return {
        "mode": "LIVE_1M_DAYTRADE_DIAGNOSTIC",
        "symbol": symbol.upper(),
        "session": session_tag,
        "last_1m_bar_et": pd.Timestamp(last["dt"]).strftime("%Y-%m-%d %H:%M"),
        "action": action,
        "position": {
            "entry_price": entry_price,
            "real_breakeven_price": round(real_be, 2),
            "shares": shares,
            "current_price": round(cur_price, 2),
            "est_round_trip_fee_usd": round(est_fee, 2),
            "net_pnl_usd": round(net_pnl, 2),
            "net_pnl_pct": round(net_pnl_pct, 2),
        },
        "intraday_1m": {
            "vwap": round(vwap, 2),
            "above_vwap": cur_price >= vwap,
            "ema9": round(ema9, 2),
            "ema21": round(ema21, 2),
            "session_high": round(float(cur["high"].max()), 2),
            "session_low": round(float(cur["low"].min()), 2),
            "prev_day_low": round(daily["prev_day_low"], 2),
            "last_1m_vol": int(last["volume"]),
            "last_1m_vol_vs_ma20": round(vol_vs_ma20, 2),
        },
        "bracket": {
            "tp1_half": tp1_price,
            "tp2_full": tp2_price,
            "stop_loss": sl_price,
            "sl_net_pnl_usd": round((sl_price - entry_price) * shares - est_fee, 2),
            "tp1_net_pnl_usd": round((tp1_price - entry_price) * shares - est_fee, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="US Day-Trading Scanner & Live 1m Position Diagnostic")
    parser.add_argument("--scan", action="store_true", help="Scan symbols for today's best day-trade setups")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_WATCHLIST, help="Tickers to scan")
    parser.add_argument("--min-atr-pct", type=float, default=3.5, help="Minimum daily ATR%% (default: 3.5)")
    parser.add_argument("--min-rvol", type=float, default=1.2, help="Minimum relative volume (default: 1.2)")

    parser.add_argument("--symbol", type=str, default=None, help="Single ticker for live 1m position diagnostic")
    parser.add_argument("--entry", type=float, default=None, help="Average entry price in USD")
    parser.add_argument("--shares", type=float, default=None, help="Number of shares held")
    parser.add_argument("--fee-pct", type=float, default=0.002, help="Round-trip fee rate (default: 0.002)")
    args = parser.parse_args()

    if args.scan:
        results = []
        for sym in args.symbols:
            try:
                results.append(
                    scan_ticker_for_daytrade(
                        sym,
                        min_atr_pct=args.min_atr_pct,
                        min_rvol=args.min_rvol,
                        fee_pct=args.fee_pct,
                    )
                )
            except Exception as e:
                results.append({"symbol": sym.upper(), "error": str(e)})
        results.sort(key=lambda r: (len(r.get("reject_reasons", ["err"])), -r.get("score", 0)))
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    if args.symbol and args.entry is not None and args.shares is not None:
        report = analyze_intraday_position(
            symbol=args.symbol,
            entry_price=args.entry,
            shares=args.shares,
            fee_pct=args.fee_pct,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    parser.error("Use either `--scan` or `--symbol TICKER --entry PRICE --shares QTY`.")


if __name__ == "__main__":
    main()
