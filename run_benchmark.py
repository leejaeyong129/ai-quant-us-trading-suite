"""
Unified Walk-Forward Benchmark Runner for all 3 AI Quant Trading Bots
=====================================================================
Runs Bot 1 (Balanced BiGRU-Attention), Bot 2 (High-Win-Rate Dilated SE-TCN),
and Bot 3 (Trend-Momentum Transformer) under identical US market conditions:
  - Universe: SPY, QQQ, NVDA, AAPL, MSFT, GOOGL
  - Out-of-Sample Walk-Forward Window: 2022-01-01 to 2026-12-29 (5 full years: bear + recovery + bull)
  - Initial Capital: $100,000 | Max 4 Concurrent Positions | 2 bps Fee + 5 bps Slippage per side
"""

from __future__ import annotations

import json
import time
from typing import Dict, List

import numpy as np
import pandas as pd

from bot1_balanced_quant import BalancedQuantBot
from bot2_high_winrate import HighWinRateQuantBot
from bot3_trend_momentum import TrendMomentumQuantBot
from quant_core.config import DEFAULT_CONFIG, RESULTS_DIR, BenchmarkConfig
from quant_core.data_loader import load_universe_data
from quant_core.features import build_universe_features


def compute_spy_benchmark(spy_df: pd.DataFrame, config: BenchmarkConfig) -> Dict:
    """Compute passive SPY Buy-and-Hold benchmark over the identical out-of-sample dates."""
    start_ts = pd.Timestamp(config.walk_forward_folds[0][0])
    end_ts = pd.Timestamp(config.walk_forward_folds[-1][1])
    sub = spy_df[(spy_df["date"] >= start_ts) & (spy_df["date"] <= end_ts)].copy().reset_index(drop=True)

    closes = sub["close"].values.astype(np.float64)
    eq = config.initial_capital * (closes / closes[0])
    total_ret = ((eq[-1] / config.initial_capital) - 1.0) * 100.0
    years = len(eq) / 252.0
    cagr = (((eq[-1] / config.initial_capital) ** (1.0 / max(years, 1e-6))) - 1.0) * 100.0

    daily_rets = np.diff(eq) / eq[:-1]
    rf_daily = config.risk_free_rate_annual / 252.0
    sharpe = float(((np.mean(daily_rets - rf_daily)) / (np.std(daily_rets, ddof=1) + 1e-12)) * np.sqrt(252.0))
    running_max = np.maximum.accumulate(eq)
    mdd = float(np.min((eq - running_max) / running_max) * 100.0)

    curve = [
        {"date": pd.Timestamp(d).strftime("%Y-%m-%d"), "equity": round(float(v), 2)}
        for d, v in zip(sub["date"], eq)
    ]
    return {
        "symbol": "SPY Buy & Hold",
        "initial_capital": round(config.initial_capital, 2),
        "final_equity": round(float(eq[-1]), 2),
        "total_return_pct": round(float(total_ret), 2),
        "cagr_pct": round(float(cagr), 2),
        "max_drawdown_pct": round(float(mdd), 2),
        "sharpe_ratio": round(sharpe, 3),
        "equity_curve": curve,
    }


def select_recommended_bot(bot_results: List[Dict]) -> Dict:
    """
    Evaluate all 3 bots on joint Risk + Win-Rate criteria:
      - Requires positive expectancy (Profit Factor > 1.05, Total Return > 0)
      - Ranks by Composite Risk-Win Score (combining Win Rate, Sharpe, Profit Factor, Low MDD, and Sample Size)
    """
    ranked = sorted(
        bot_results,
        key=lambda r: r["metrics"]["composite_risk_win_score"],
        reverse=True,
    )
    winner = ranked[0]
    wm = winner["metrics"]

    comparison_notes = []
    for res in ranked:
        m = res["metrics"]
        comparison_notes.append(
            f"{res['bot_name']}: Win Rate {m['win_rate_pct']:.1f}%, "
            f"Return {m['total_return_pct']:+.1f}% (CAGR {m['cagr_pct']:+.1f}%), "
            f"MDD {m['max_drawdown_pct']:.1f}%, Sharpe {m['sharpe_ratio']:.2f}, "
            f"PF {m['profit_factor']:.2f}, Trades {m['total_trades']}, "
            f"Risk-Win Score {m['composite_risk_win_score']:.1f}/100"
        )

    return {
        "recommended_bot_id": winner["bot_id"],
        "recommended_bot_name": winner["bot_name"],
        "recommended_metrics": wm,
        "ranking_order": [r["bot_id"] for r in ranked],
        "summary_lines": comparison_notes,
    }


def run_all_benchmarks(config: BenchmarkConfig = DEFAULT_CONFIG) -> Dict:
    t0 = time.time()
    print("Loading & aligning real US Stock/ETF market data...")
    universe_data = load_universe_data(config.universe, config.data_start_date)
    feature_frames = build_universe_features(universe_data, config.market_benchmark)

    bots = [
        BalancedQuantBot(config),
        HighWinRateQuantBot(config),
        TrendMomentumQuantBot(config),
    ]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bot_results: List[Dict] = []

    for bot in bots:
        b_start = time.time()
        print(f"\n>>> Training & Walk-Forward Testing {bot.bot_name} ...")
        res = bot.run_walk_forward(feature_frames)
        elapsed = time.time() - b_start
        res["runtime_sec"] = round(elapsed, 2)

        # Save per-bot full output
        (RESULTS_DIR / f"{bot.bot_id}_result.json").write_text(json.dumps(res, indent=2))

        # Generate current latest live signals snapshot
        res["latest_signals"] = bot.generate_latest_signals(feature_frames)
        bot_results.append(res)

        m = res["metrics"]
        print(
            f"    Completed in {elapsed:.1f}s | WinRate={m['win_rate_pct']:.2f}% | "
            f"Return={m['total_return_pct']:+.2f}% | MDD={m['max_drawdown_pct']:.2f}% | "
            f"Sharpe={m['sharpe_ratio']:.3f} | PF={m['profit_factor']:.2f} | "
            f"Trades={m['total_trades']} | Score={m['composite_risk_win_score']:.2f}"
        )

    spy_bench = compute_spy_benchmark(universe_data[config.market_benchmark], config)
    recommendation = select_recommended_bot(bot_results)

    summary = {
        "generated_at": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_runtime_sec": round(time.time() - t0, 2),
        "environment": {
            "universe": list(config.universe),
            "out_of_sample_start": config.walk_forward_folds[0][0],
            "out_of_sample_end": feature_frames["SPY"]["date"].max().strftime("%Y-%m-%d"),
            "initial_capital": config.initial_capital,
            "max_concurrent_positions": config.max_concurrent_positions,
            "max_position_weight": config.max_position_weight,
            "commission_bps_per_side": config.commission_bps,
            "slippage_bps_per_side": config.slippage_bps,
            "walk_forward_folds": [list(f) for f in config.walk_forward_folds],
        },
        "spy_benchmark": spy_bench,
        "recommendation": recommendation,
        "bots": bot_results,
    }

    summary_path = RESULTS_DIR / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\n=== BENCHMARK COMPLETE ===")
    for line in recommendation["summary_lines"]:
        print(" -", line)
    print(
        f" - SPY Buy & Hold: Return {spy_bench['total_return_pct']:+.1f}% "
        f"(CAGR {spy_bench['cagr_pct']:+.1f}%), MDD {spy_bench['max_drawdown_pct']:.1f}%, "
        f"Sharpe {spy_bench['sharpe_ratio']:.2f}"
    )
    print(f"\nRecommended Winner (Risk + Win Rate): {recommendation['recommended_bot_name']}")
    return summary


if __name__ == "__main__":
    run_all_benchmarks()
