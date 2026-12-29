"""Strictly causal feature engineering, triple-barrier labeling, and purged sequence datasets."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


FEATURE_COLUMNS: List[str] = [
    "ret_1d",
    "ret_2d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "atr_pct",
    "rvol_10",
    "rvol_20",
    "vol_ratio_10_60",
    "candle_body_atr",
    "intraday_pos",
    "overnight_gap_atr",
    "rsi_5_norm",
    "rsi_14_norm",
    "macd_hist_atr",
    "bb_zscore_20",
    "zscore_5",
    "dist_sma20_atr",
    "dist_sma50_atr",
    "dist_sma200_pct",
    "donchian_pos_20",
    "efficiency_14",
    "vol_zscore_20",
    "vw_flow_10",
    "spy_ret_5d",
    "spy_ret_20d",
    "spy_rvol_20",
    "spy_bull_regime",
    "rel_strength_20d",
]


def _wilder_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_asset_features(df: pd.DataFrame, spy_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal features for one symbol aligned with SPY market context."""
    out = df.copy().sort_values("date").reset_index(drop=True)
    close = out["close"]
    high = out["high"]
    low = out["low"]
    open_p = out["open"]
    volume = out["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_14 = tr.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    out["atr_14"] = atr_14

    # Log returns across horizons
    log_c = np.log(close.clip(lower=1e-8))
    for h in (1, 2, 3, 5, 10, 20, 60):
        out[f"ret_{h}d"] = log_c.diff(h)

    # Volatility & candle microstructure
    ret_1 = out["ret_1d"]
    out["atr_pct"] = atr_14 / (close + 1e-8)
    out["rvol_10"] = ret_1.rolling(10).std() * np.sqrt(252.0)
    out["rvol_20"] = ret_1.rolling(20).std() * np.sqrt(252.0)
    rvol_60 = ret_1.rolling(60).std() * np.sqrt(252.0)
    out["vol_ratio_10_60"] = out["rvol_10"] / (rvol_60 + 1e-8)

    out["candle_body_atr"] = (close - open_p) / (atr_14 + 1e-8)
    out["intraday_pos"] = (close - low) / (high - low + 1e-8) - 0.5
    out["overnight_gap_atr"] = (open_p - prev_close) / (atr_14 + 1e-8)

    # Oscillators
    rsi_5 = _wilder_rsi(close, 5)
    rsi_14 = _wilder_rsi(close, 14)
    out["rsi_5"] = rsi_5
    out["rsi_14"] = rsi_14
    out["rsi_5_norm"] = (rsi_5 - 50.0) / 50.0
    out["rsi_14_norm"] = (rsi_14 - 50.0) / 50.0

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    out["macd_hist_atr"] = (macd - macd_sig) / (atr_14 + 1e-8)

    sma5 = close.rolling(5).mean()
    std5 = close.rolling(5).std()
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()

    out["sma20"] = sma20
    out["sma50"] = sma50
    out["sma200"] = sma200

    out["bb_zscore_20"] = (close - sma20) / (std20 + 1e-8)
    out["zscore_5"] = (close - sma5) / (std5 + 1e-8)
    out["dist_sma20_atr"] = (close - sma20) / (atr_14 + 1e-8)
    out["dist_sma50_atr"] = (close - sma50) / (atr_14 + 1e-8)
    out["dist_sma200_pct"] = (close / (sma200 + 1e-8)) - 1.0

    high_20 = high.rolling(20).max()
    low_20 = low.rolling(20).min()
    out["high_20"] = high_20
    out["donchian_pos_20"] = (close - low_20) / (high_20 - low_20 + 1e-8)

    net_move_14 = (close - close.shift(14)).abs()
    path_move_14 = close.diff().abs().rolling(14).sum()
    out["efficiency_14"] = net_move_14 / (path_move_14 + 1e-8)

    log_vol = np.log1p(volume.clip(lower=0.0))
    out["vol_zscore_20"] = (log_vol - log_vol.rolling(20).mean()) / (log_vol.rolling(20).std() + 1e-8)
    signed_vol = np.sign(ret_1.fillna(0.0)) * volume
    out["vw_flow_10"] = signed_vol.rolling(10).sum() / (volume.rolling(10).sum() + 1e-8)

    # Market regime features from SPY aligned by date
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
    out["rel_strength_20d"] = out["ret_20d"] - out["spy_ret_20d"]

    # Clip extreme fat-tail outliers causally to prevent gradient explosion
    for col in FEATURE_COLUMNS:
        out[col] = out[col].replace([np.inf, -np.inf], np.nan).clip(-10.0, 10.0)

    return out


def build_universe_features(universe_data: Dict[str, pd.DataFrame], benchmark_sym: str = "SPY") -> Dict[str, pd.DataFrame]:
    """Compute causal feature frames for every symbol in the universe."""
    spy_df = universe_data[benchmark_sym]
    return {sym: compute_asset_features(df, spy_df) for sym, df in universe_data.items()}


def compute_triple_barrier_labels(
    df: pd.DataFrame,
    tp_atr_mult: float,
    sl_atr_mult: float,
    max_hold_days: int,
    trailing_sl: bool = False,
    min_positive_return: float = 0.0015,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute realistic next-open entry Triple-Barrier labels for bars 0..N-1.

    Entry occurs at Open[t+1]. Barriers are based on ATR[t]:
      - Take Profit: entry_price + tp_atr_mult * ATR[t]
      - Stop Loss:   entry_price - sl_atr_mult * ATR[t] (or trailing from highest High)
      - Vertical Barrier: Close[t + max_hold_days]
    Conservative tie-break: if Low <= SL and High >= TP on the same day, SL hits first.

    Returns:
      labels: binary float32 array (1.0 if net return > min_positive_return, else 0.0), NaN near end
      realized_rets: float32 array of simulated net return per sample
    """
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_14"].values

    labels = np.full(n, np.nan, dtype=np.float32)
    rets = np.full(n, np.nan, dtype=np.float32)

    for t in range(n - max_hold_days - 1):
        atr = atrs[t]
        if np.isnan(atr) or atr <= 0:
            continue
        entry = opens[t + 1]
        if entry <= 0:
            continue

        tp_price = entry + tp_atr_mult * atr
        sl_dist = sl_atr_mult * atr
        sl_price = entry - sl_dist
        peak_price = entry
        exit_price = closes[t + max_hold_days]

        for k in range(1, max_hold_days + 1):
            idx = t + k
            # Check stop loss first (conservative)
            if lows[idx] <= sl_price:
                exit_price = min(opens[idx], sl_price) if opens[idx] < sl_price else sl_price
                break
            if highs[idx] >= tp_price:
                exit_price = max(opens[idx], tp_price) if opens[idx] > tp_price else tp_price
                break
            if trailing_sl and closes[idx] > peak_price:
                peak_price = closes[idx]
                sl_price = max(sl_price, peak_price - sl_dist)

        gross_ret = (exit_price - entry) / entry
        net_ret = gross_ret - 0.0014  # account for 14 bps round-trip friction
        rets[t] = net_ret
        labels[t] = 1.0 if net_ret > min_positive_return else 0.0

    return labels, rets


def extract_purged_sequences(
    feature_frames: Dict[str, pd.DataFrame],
    label_map: Dict[str, np.ndarray],
    ret_map: Dict[str, np.ndarray],
    seq_len: int,
    horizon_days: int,
    start_date: str | None,
    end_date_exclusive: str,
    candidate_mask_map: Dict[str, np.ndarray] | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 3D sequences (N, seq_len, F) with strict temporal purging so no training label
    ever peeks across `end_date_exclusive` into validation or test windows.
    """
    xs: List[np.ndarray] = []
    ys: List[float] = []
    rs: List[float] = []

    end_ts = pd.Timestamp(end_date_exclusive)
    start_ts = pd.Timestamp(start_date) if start_date else None

    for sym, df in feature_frames.items():
        feats = df[FEATURE_COLUMNS].values.astype(np.float32)
        dates = df["date"].values
        labels = label_map[sym]
        rets = ret_map[sym]
        mask = candidate_mask_map[sym] if candidate_mask_map is not None else np.ones(len(df), dtype=bool)

        n = len(df)
        for t in range(seq_len - 1, n - horizon_days - 1):
            if not mask[t]:
                continue
            dt = pd.Timestamp(dates[t])
            if start_ts is not None and dt < start_ts:
                continue
            # Purge condition: signal bar AND exit horizon bar must both precede end_date_exclusive
            exit_dt = pd.Timestamp(dates[t + horizon_days])
            if dt >= end_ts or exit_dt >= end_ts:
                continue

            lbl = labels[t]
            if np.isnan(lbl):
                continue
            window = feats[t - seq_len + 1 : t + 1]
            if np.isnan(window).any():
                continue

            xs.append(window)
            ys.append(float(lbl))
            rs.append(float(rets[t]))

    if not xs:
        return (
            np.empty((0, seq_len, len(FEATURE_COLUMNS)), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.array(ys, dtype=np.float32),
        np.array(rs, dtype=np.float32),
    )
