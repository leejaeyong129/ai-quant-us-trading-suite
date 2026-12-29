"""Real historical US Stock & ETF OHLCV data loader with split/dividend adjustment and caching."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import yfinance as yf
from curl_cffi import requests as curl_requests

from quant_core.config import DATA_CACHE_DIR, DEFAULT_CONFIG


def _fetch_yahoo_daily(symbol: str, start_date: str) -> pd.DataFrame:
    """Fetch daily split- and dividend-adjusted OHLCV from Yahoo Finance v8 Chart API over HTTP/2."""
    period1 = int(datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    period2 = int(time.time()) + 86400

    hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com"]
    last_err: Exception | None = None

    for host in hosts:
        url = (
            f"https://{host}/v8/finance/chart/{symbol}"
            f"?period1={period1}&period2={period2}&interval=1d&includeAdjustedClose=true"
        )
        try:
            resp = curl_requests.get(url, impersonate="chrome", timeout=20)
            resp.raise_for_status()
            payload = resp.json()
            result = payload["chart"]["result"][0]
            timestamps = result["timestamp"]
            quote = result["indicators"]["quote"][0]
            adj_list = (
                result["indicators"]
                .get("adjclose", [{}])[0]
                .get("adjclose", quote["close"])
            )

            df = pd.DataFrame(
                {
                    "date": (
                        pd.to_datetime(timestamps, unit="s", utc=True)
                        .tz_convert("America/New_York")
                        .tz_localize(None)
                        .normalize()
                    ),
                    "open": pd.to_numeric(quote["open"], errors="coerce"),
                    "high": pd.to_numeric(quote["high"], errors="coerce"),
                    "low": pd.to_numeric(quote["low"], errors="coerce"),
                    "close": pd.to_numeric(quote["close"], errors="coerce"),
                    "adj_close": pd.to_numeric(adj_list, errors="coerce"),
                    "volume": pd.to_numeric(quote["volume"], errors="coerce"),
                }
            )
            df = df.dropna(subset=["open", "high", "low", "close", "volume"]).copy()
            df = df.drop_duplicates(subset=["date"], keep="last").sort_values("date")

            valid_adj = df["adj_close"].notna() & (df["close"] > 0) & (df["adj_close"] > 0)
            factor = np.where(valid_adj, df["adj_close"] / df["close"], 1.0)
            for col in ("open", "high", "low", "close"):
                df[col] = df[col] * factor

            df = df[["date", "open", "high", "low", "close", "volume"]]
            df = df[df["date"] >= pd.Timestamp(start_date)].reset_index(drop=True)
            if len(df) < 500:
                raise ValueError(f"Insufficient rows ({len(df)}) returned for {symbol}")
            return df
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.3)

    # Secondary fallback via yfinance Ticker.history(auto_adjust=True)
    hist = yf.Ticker(symbol).history(start=start_date, auto_adjust=True)
    if hist is None or len(hist) < 500:
        raise RuntimeError(f"Market data download failed for {symbol}: {last_err}")
    hist = hist.reset_index()
    hist.columns = [c.lower() for c in hist.columns]
    date_col = "date" if "date" in hist.columns else hist.columns[0]
    hist["date"] = pd.to_datetime(hist[date_col]).dt.tz_localize(None).dt.normalize()
    return hist[["date", "open", "high", "low", "close", "volume"]].dropna().reset_index(drop=True)


def load_symbol_data(
    symbol: str,
    start_date: str = DEFAULT_CONFIG.data_start_date,
    cache_dir: Path = DATA_CACHE_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Load and cache clean daily OHLCV data for a US stock or ETF."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{symbol.upper()}_daily.csv"

    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, parse_dates=["date"])
        return df.sort_values("date").reset_index(drop=True)

    df = _fetch_yahoo_daily(symbol.upper(), start_date)
    df["high"] = np.maximum.reduce([df["high"].values, df["open"].values, df["close"].values])
    df["low"] = np.minimum.reduce([df["low"].values, df["open"].values, df["close"].values])
    df.to_csv(cache_path, index=False)
    return df


def load_universe_data(
    symbols: Iterable[str] = DEFAULT_CONFIG.universe,
    start_date: str = DEFAULT_CONFIG.data_start_date,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Load aligned historical daily datasets across the entire trading universe."""
    raw: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        raw[sym] = load_symbol_data(sym, start_date=start_date, force_refresh=force_refresh)

    common_dates = None
    for df in raw.values():
        dates = set(df["date"])
        common_dates = dates if common_dates is None else (common_dates & dates)

    ordered_dates = sorted(common_dates) if common_dates else []
    aligned: Dict[str, pd.DataFrame] = {}
    for sym, df in raw.items():
        sub = df[df["date"].isin(ordered_dates)].sort_values("date").reset_index(drop=True)
        aligned[sym] = sub
    return aligned
