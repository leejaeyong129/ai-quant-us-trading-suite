"""Shared multi-asset event-driven portfolio backtester for identical strategy benchmarking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from quant_core.config import BenchmarkConfig, DEFAULT_CONFIG


@dataclass
class TradeSignal:
    """Standardized daily trade signal emitted at Close[t] for execution at Open[t+1]."""

    symbol: str
    probability: float
    target_weight: float
    tp_atr_mult: float
    sl_atr_mult: float
    max_hold_days: int
    trailing_sl: bool = False
    breakeven_trigger_atr: float | None = None


@dataclass
class ClosedTrade:
    symbol: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    shares: float
    net_pnl: float
    net_return_pct: float
    hold_days: int
    exit_reason: str
    signal_prob: float


@dataclass
class Position:
    symbol: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: float
    entry_cost: float
    atr_at_entry: float
    tp_price: float
    sl_price: float
    sl_dist: float
    max_hold_days: int
    trailing_sl: bool
    breakeven_trigger_atr: float | None
    peak_price: float
    hold_days: int
    signal_prob: float


def run_portfolio_backtest(
    feature_frames: Dict[str, pd.DataFrame],
    daily_signals: Dict[pd.Timestamp, List[TradeSignal]],
    test_start_date: str,
    test_end_date: str,
    config: BenchmarkConfig = DEFAULT_CONFIG,
) -> Dict:
    """
    Simulate daily multi-asset portfolio execution under identical market conditions.

    Execution rules:
      1. Signals generated on date `t` (using data <= Close[t]) execute at `Open[t+1]`
         plus slippage & commission.
      2. Active positions check intra-day Stop-Loss (`Low <= SL`) and Take-Profit (`High >= TP`)
         on every bar after entry, with conservative tie-breaking (SL checked before TP),
         plus max holding period exit at `Close`.
      3. Cash and share quantities are strictly tracked (no implicit leverage).
    """
    friction_rate = (config.commission_bps + config.slippage_bps) / 10_000.0
    comm_rate = config.commission_bps / 10_000.0
    slip_rate = config.slippage_bps / 10_000.0

    ref_sym = config.market_benchmark
    calendar = feature_frames[ref_sym]["date"]
    start_ts = pd.Timestamp(test_start_date)
    end_ts = pd.Timestamp(test_end_date)

    test_dates = [pd.Timestamp(d) for d in calendar if start_ts <= pd.Timestamp(d) <= end_ts]
    if not test_dates:
        raise ValueError(f"No trading dates found in [{test_start_date}, {test_end_date}]")

    # Fast lookup by (symbol, date)
    bar_lookup: Dict[str, Dict[pd.Timestamp, dict]] = {}
    for sym, df in feature_frames.items():
        records = df[["date", "open", "high", "low", "close", "atr_14"]].to_dict("records")
        bar_lookup[sym] = {pd.Timestamp(r["date"]): r for r in records}

    cash = float(config.initial_capital)
    positions: Dict[str, Position] = {}
    pending_signals: List[TradeSignal] = []
    pending_atr: Dict[str, float] = {}

    equity_curve: List[dict] = []
    closed_trades: List[ClosedTrade] = []

    for dt in test_dates:
        # 1. Execute pending signals from yesterday's close at today's Open
        if pending_signals:
            # Estimate current equity at today's open for sizing
            open_equity = cash + sum(
                pos.shares * bar_lookup[sym][dt]["open"]
                for sym, pos in positions.items()
                if dt in bar_lookup[sym]
            )
            ranked = sorted(pending_signals, key=lambda s: s.probability, reverse=True)
            for sig in ranked:
                if len(positions) >= config.max_concurrent_positions:
                    break
                if sig.symbol in positions:
                    continue
                bar = bar_lookup.get(sig.symbol, {}).get(dt)
                atr_val = pending_atr.get(sig.symbol, np.nan)
                if bar is None or np.isnan(atr_val) or atr_val <= 0:
                    continue

                raw_open = float(bar["open"])
                if raw_open <= 0:
                    continue
                fill_entry = raw_open * (1.0 + slip_rate)
                weight = min(float(sig.target_weight), config.max_position_weight)
                alloc_dollars = min(open_equity * weight, cash / (1.0 + comm_rate))
                if alloc_dollars < 500.0:
                    continue

                shares = alloc_dollars / fill_entry
                entry_comm = alloc_dollars * comm_rate
                cash -= alloc_dollars + entry_comm

                sl_dist = sig.sl_atr_mult * atr_val
                positions[sig.symbol] = Position(
                    symbol=sig.symbol,
                    entry_date=dt,
                    entry_price=fill_entry,
                    shares=shares,
                    entry_cost=alloc_dollars + entry_comm,
                    atr_at_entry=atr_val,
                    tp_price=fill_entry + sig.tp_atr_mult * atr_val,
                    sl_price=fill_entry - sl_dist,
                    sl_dist=sl_dist,
                    max_hold_days=sig.max_hold_days,
                    trailing_sl=sig.trailing_sl,
                    breakeven_trigger_atr=sig.breakeven_trigger_atr,
                    peak_price=fill_entry,
                    hold_days=0,
                    signal_prob=sig.probability,
                )
            pending_signals = []
            pending_atr = {}

        # 2. Update active positions across today's session (High / Low / Close)
        to_close: List[Tuple[str, float, str]] = []
        for sym, pos in positions.items():
            bar = bar_lookup[sym].get(dt)
            if bar is None:
                continue
            pos.hold_days += 1
            b_open = float(bar["open"])
            b_high = float(bar["high"])
            b_low = float(bar["low"])
            b_close = float(bar["close"])

            # Conservative intra-day check: SL evaluated before TP
            if b_low <= pos.sl_price:
                raw_exit = min(b_open, pos.sl_price) if pos.hold_days > 1 else pos.sl_price
                to_close.append((sym, raw_exit, "STOP_LOSS"))
                continue
            if b_high >= pos.tp_price:
                raw_exit = max(b_open, pos.tp_price) if pos.hold_days > 1 else pos.tp_price
                to_close.append((sym, raw_exit, "TAKE_PROFIT"))
                continue
            if pos.hold_days >= pos.max_hold_days:
                to_close.append((sym, b_close, "TIME_EXIT"))
                continue

            # End-of-day trailing / breakeven stop ratchet based on confirmed Close
            if b_close > pos.peak_price:
                pos.peak_price = b_close
            if pos.trailing_sl:
                pos.sl_price = max(pos.sl_price, pos.peak_price - pos.sl_dist)
            if pos.breakeven_trigger_atr is not None:
                if (pos.peak_price - pos.entry_price) >= pos.breakeven_trigger_atr * pos.atr_at_entry:
                    pos.sl_price = max(pos.sl_price, pos.entry_price * (1.0 + 3.0 * friction_rate))

        for sym, raw_exit, reason in to_close:
            pos = positions.pop(sym)
            fill_exit = raw_exit * (1.0 - slip_rate)
            gross_proceeds = pos.shares * fill_exit
            exit_comm = gross_proceeds * comm_rate
            net_proceeds = gross_proceeds - exit_comm
            cash += net_proceeds

            net_pnl = net_proceeds - pos.entry_cost
            net_ret_pct = (net_pnl / pos.entry_cost) * 100.0
            closed_trades.append(
                ClosedTrade(
                    symbol=sym,
                    entry_date=pos.entry_date.strftime("%Y-%m-%d"),
                    exit_date=dt.strftime("%Y-%m-%d"),
                    entry_price=round(pos.entry_price, 4),
                    exit_price=round(fill_exit, 4),
                    shares=round(pos.shares, 4),
                    net_pnl=round(net_pnl, 2),
                    net_return_pct=round(net_ret_pct, 4),
                    hold_days=pos.hold_days,
                    exit_reason=reason,
                    signal_prob=round(pos.signal_prob, 4),
                )
            )

        # 3. Mark-to-market daily portfolio equity at Close
        mtm_positions = sum(
            pos.shares * float(bar_lookup[sym][dt]["close"])
            for sym, pos in positions.items()
            if dt in bar_lookup[sym]
        )
        total_equity = cash + mtm_positions
        equity_curve.append(
            {
                "date": dt.strftime("%Y-%m-%d"),
                "equity": round(total_equity, 2),
                "cash": round(cash, 2),
                "active_positions": len(positions),
            }
        )

        # 4. Collect end-of-day signals generated at Close[dt] for tomorrow's Open
        sigs_today = daily_signals.get(dt, [])
        if sigs_today:
            pending_signals = sigs_today
            pending_atr = {
                s.symbol: float(bar_lookup[s.symbol][dt]["atr_14"])
                for s in sigs_today
                if dt in bar_lookup.get(s.symbol, {})
            }

    # Force mark-to-market liquidation at end of test window so all PnL is realized fairly
    final_dt = test_dates[-1]
    for sym, pos in list(positions.items()):
        raw_exit = float(bar_lookup[sym][final_dt]["close"])
        fill_exit = raw_exit * (1.0 - slip_rate)
        gross_proceeds = pos.shares * fill_exit
        exit_comm = gross_proceeds * comm_rate
        net_proceeds = gross_proceeds - exit_comm
        cash += net_proceeds
        net_pnl = net_proceeds - pos.entry_cost
        net_ret_pct = (net_pnl / pos.entry_cost) * 100.0
        closed_trades.append(
            ClosedTrade(
                symbol=sym,
                entry_date=pos.entry_date.strftime("%Y-%m-%d"),
                exit_date=final_dt.strftime("%Y-%m-%d"),
                entry_price=round(pos.entry_price, 4),
                exit_price=round(fill_exit, 4),
                shares=round(pos.shares, 4),
                net_pnl=round(net_pnl, 2),
                net_return_pct=round(net_ret_pct, 4),
                hold_days=pos.hold_days,
                exit_reason="END_OF_WINDOW",
                signal_prob=round(pos.signal_prob, 4),
            )
        )
        positions.pop(sym)
    equity_curve[-1]["equity"] = round(cash, 2)
    equity_curve[-1]["cash"] = round(cash, 2)
    equity_curve[-1]["active_positions"] = 0

    metrics = compute_performance_metrics(equity_curve, closed_trades, config)
    return {
        "metrics": metrics,
        "equity_curve": equity_curve,
        "trades": [asdict(t) for t in closed_trades],
    }


def compute_performance_metrics(
    equity_curve: List[dict],
    closed_trades: List[ClosedTrade],
    config: BenchmarkConfig = DEFAULT_CONFIG,
) -> Dict:
    """Calculate institutional risk, return, and win-rate metrics."""
    eq = np.array([row["equity"] for row in equity_curve], dtype=np.float64)
    init_cap = float(config.initial_capital)
    final_eq = float(eq[-1])
    total_return_pct = ((final_eq / init_cap) - 1.0) * 100.0

    n_days = max(len(eq), 1)
    years = n_days / 252.0
    cagr_pct = (((final_eq / init_cap) ** (1.0 / max(years, 1e-6))) - 1.0) * 100.0

    daily_rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.zeros(1)
    rf_daily = config.risk_free_rate_annual / 252.0
    excess = daily_rets - rf_daily
    vol_annual = float(np.std(daily_rets, ddof=1) * np.sqrt(252.0)) if len(daily_rets) > 2 else 0.0
    sharpe = (
        float((np.mean(excess) / (np.std(daily_rets, ddof=1) + 1e-12)) * np.sqrt(252.0))
        if vol_annual > 0
        else 0.0
    )

    downside = daily_rets[daily_rets < rf_daily] - rf_daily
    downside_std = float(np.sqrt(np.mean(downside**2))) if len(downside) > 0 else 0.0
    sortino = float((np.mean(excess) / (downside_std + 1e-12)) * np.sqrt(252.0)) if downside_std > 0 else 0.0

    running_max = np.maximum.accumulate(eq)
    drawdowns = (eq - running_max) / running_max
    max_dd_pct = float(np.min(drawdowns) * 100.0)  # negative percentage
    calmar = float(cagr_pct / max(abs(max_dd_pct), 0.5))

    n_trades = len(closed_trades)
    if n_trades > 0:
        pnls = np.array([t.net_pnl for t in closed_trades], dtype=np.float64)
        pcts = np.array([t.net_return_pct for t in closed_trades], dtype=np.float64)
        wins = pcts[pcts > 0]
        losses = pcts[pcts <= 0]
        win_rate = float((len(wins) / n_trades) * 100.0)
        avg_win_pct = float(np.mean(wins)) if len(wins) > 0 else 0.0
        avg_loss_pct = float(np.mean(losses)) if len(losses) > 0 else 0.0
        payoff_ratio = float(avg_win_pct / abs(avg_loss_pct)) if avg_loss_pct < 0 else (9.99 if avg_win_pct > 0 else 0.0)
        gross_profit = float(np.sum(pnls[pnls > 0]))
        gross_loss = float(abs(np.sum(pnls[pnls < 0])))
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else (9.99 if gross_profit > 0 else 0.0)
        expectancy_pct = float(np.mean(pcts))
        avg_hold_days = float(np.mean([t.hold_days for t in closed_trades]))
    else:
        win_rate = avg_win_pct = avg_loss_pct = payoff_ratio = profit_factor = expectancy_pct = avg_hold_days = 0.0

    # Multi-objective Risk + Win-Rate Composite Score (0 - 100 scale)
    # Rewards high win rate ONLY when paired with positive expectancy, strong Sharpe, Profit Factor > 1, and low MDD.
    win_score = np.clip(win_rate, 0.0, 95.0) / 95.0 * 30.0
    sharpe_score = np.clip(sharpe / 2.0, 0.0, 1.0) * 25.0
    pf_score = np.clip((profit_factor - 1.0) / 1.5, 0.0, 1.0) * 20.0
    mdd_safety_score = np.clip(1.0 - (abs(max_dd_pct) / 30.0), 0.0, 1.0) * 15.0
    sample_reliability = np.clip(n_trades / 40.0, 0.0, 1.0) * 10.0
    if total_return_pct <= 0 or profit_factor < 1.0:
        composite_score = float((win_score + mdd_safety_score) * 0.4)
    else:
        composite_score = float(win_score + sharpe_score + pf_score + mdd_safety_score + sample_reliability)

    return {
        "initial_capital": round(init_cap, 2),
        "final_equity": round(final_eq, 2),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "annual_volatility_pct": round(vol_annual * 100.0, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "sharpe_ratio": round(sharpe, 3),
        "sortino_ratio": round(sortino, 3),
        "calmar_ratio": round(calmar, 3),
        "total_trades": n_trades,
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(min(profit_factor, 99.99), 3),
        "payoff_ratio": round(min(payoff_ratio, 99.99), 3),
        "avg_win_pct": round(avg_win_pct, 3),
        "avg_loss_pct": round(avg_loss_pct, 3),
        "expectancy_per_trade_pct": round(expectancy_pct, 3),
        "avg_hold_days": round(avg_hold_days, 2),
        "composite_risk_win_score": round(composite_score, 2),
    }
