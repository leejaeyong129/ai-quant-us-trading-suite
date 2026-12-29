"""
Automated Paper / Live Execution CLI Runner
===========================================
Run any of the 3 AI Quant Bots (or auto-select the benchmark winner) against Alpaca Markets API.

Examples:
  # 1. Safe Dry-Run preview (no API keys required):
  python run_live_bot.py --bot recommended --dry-run

  # 2. Submit orders to Alpaca Paper Trading account:
  ALPACA_API_KEY=... ALPACA_SECRET_KEY=... python run_live_bot.py --bot bot1 --mode paper

  # 3. Live real-money execution (requires explicit --confirm-live flag):
  ALPACA_API_KEY=... ALPACA_SECRET_KEY=... python run_live_bot.py --bot bot1 --mode live --confirm-live
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from bot1_balanced_quant import BalancedQuantBot
from bot2_high_winrate import HighWinRateQuantBot
from bot3_trend_momentum import TrendMomentumQuantBot
from quant_core.broker_alpaca import AlpacaBrokerClient
from quant_core.config import DEFAULT_CONFIG, PROJECT_ROOT, RESULTS_DIR
from quant_core.data_loader import load_universe_data
from quant_core.features import build_universe_features


def load_dotenv_if_present(env_path: Path) -> None:
    import os

    if not env_path.exists():
        return
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def resolve_bot(bot_choice: str):
    mapping = {
        "bot1": BalancedQuantBot,
        "bot1_balanced": BalancedQuantBot,
        "bot2": HighWinRateQuantBot,
        "bot2_high_winrate": HighWinRateQuantBot,
        "bot3": TrendMomentumQuantBot,
        "bot3_trend_momentum": TrendMomentumQuantBot,
    }
    if bot_choice == "recommended":
        summary_file = RESULTS_DIR / "benchmark_summary.json"
        if summary_file.exists():
            data = json.loads(summary_file.read_text())
            rec_id = data.get("recommendation", {}).get("recommended_bot_id", "bot1_balanced")
            return mapping.get(rec_id, BalancedQuantBot)(DEFAULT_CONFIG)
        return BalancedQuantBot(DEFAULT_CONFIG)

    if bot_choice not in mapping:
        raise ValueError(f"Unknown --bot '{bot_choice}'. Choose from: recommended, bot1, bot2, bot3")
    return mapping[bot_choice](DEFAULT_CONFIG)


def run_once(bot_choice: str, mode: str, dry_run: bool, force_refresh_data: bool) -> dict:
    bot = resolve_bot(bot_choice)
    print(f"[AI Quant Runner] Selected Strategy: {bot.bot_name}")
    print(f"[AI Quant Runner] Fetching latest US Stock/ETF market bars...")
    universe_data = load_universe_data(DEFAULT_CONFIG.universe, force_refresh=force_refresh_data)
    feature_frames = build_universe_features(universe_data, DEFAULT_CONFIG.market_benchmark)

    signals = bot.generate_latest_signals(feature_frames)
    print("\n=== Latest AI Model Signal Table ===")
    for s in signals:
        print(
            f"  {s['symbol']:5s} | Date={s['as_of_date']} | Close=${s['close_price']:7.2f} | "
            f"Prob={s['probability']:.3f} (Tau={s['threshold']:.3f}) | "
            f"RegimeOK={str(s['regime_candidate']):5s} | Action={s['action']:4s} | "
            f"TP=${s['take_profit_price']:7.2f} | SL=${s['stop_loss_price']:7.2f}"
        )

    broker = AlpacaBrokerClient(mode=mode, dry_run=dry_run)
    exec_report = broker.execute_signals(signals)
    print("\n=== Broker Execution Report ===")
    print(json.dumps(exec_report, indent=2))
    return {"bot_id": bot.bot_id, "bot_name": bot.bot_name, "signals": signals, "execution": exec_report}


def main() -> None:
    load_dotenv_if_present(PROJECT_ROOT / ".env")

    parser = argparse.ArgumentParser(description="AI Quant US Stock/ETF Automated Paper & Live Trading Runner")
    parser.add_argument(
        "--bot",
        default="recommended",
        choices=["recommended", "bot1", "bot2", "bot3"],
        help="Which AI model to run ('recommended' uses the walk-forward benchmark winner)",
    )
    parser.add_argument(
        "--mode",
        default="paper",
        choices=["paper", "live"],
        help="Alpaca account environment: 'paper' or 'live'",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate order generation locally without sending HTTP orders to Alpaca",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required safety flag when --mode live is selected without --dry-run",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Force re-download of latest daily bars from Yahoo Finance",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Run continuously on a scheduled interval",
    )
    parser.add_argument(
        "--interval-hours",
        type=float,
        default=24.0,
        help="Hours between signal checks when --loop is enabled (default: 24h)",
    )
    args = parser.parse_args()

    if args.mode == "live" and not args.dry_run and not args.confirm_live:
        raise SystemExit(
            "SAFETY BLOCK: Live real-money trading requires passing --confirm-live explicitly."
        )

    if not args.loop:
        run_once(args.bot, args.mode, args.dry_run, args.refresh_data)
    else:
        while True:
            run_once(args.bot, args.mode, args.dry_run, force_refresh_data=True)
            print(f"Sleeping for {args.interval_hours} hours...")
            time.sleep(max(60.0, args.interval_hours * 3600.0))


if __name__ == "__main__":
    main()
