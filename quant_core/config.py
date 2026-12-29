"""Shared benchmark configuration ensuring identical market conditions across all 3 bots."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CACHE_DIR = PROJECT_ROOT / "data_cache"
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"


@dataclass(frozen=True)
class BenchmarkConfig:
    """Immutable environment settings shared by Bot 1, Bot 2, and Bot 3."""

    # Liquid US ETFs & Large-Cap Tech Universe
    universe: Tuple[str, ...] = ("SPY", "QQQ", "NVDA", "AAPL", "MSFT", "GOOGL")
    market_benchmark: str = "SPY"

    # Historical Data Window
    data_start_date: str = "2016-01-01"
    # Expanding-window Walk-Forward Out-of-Sample Test Folds:
    # (train_end_exclusive / test_start_inclusive, test_end_inclusive)
    # Covers 2022 bear market, 2023 recovery, 2024-2026 bull & volatility regimes.
    walk_forward_folds: Tuple[Tuple[str, str], ...] = (
        ("2022-01-01", "2022-12-31"),
        ("2023-01-01", "2023-12-31"),
        ("2024-01-01", "2024-12-31"),
        ("2025-01-01", "2026-12-31"),
    )

    # Portfolio & Execution Realism
    initial_capital: float = 100_000.0
    max_concurrent_positions: int = 4
    max_position_weight: float = 0.25  # Max 25% of equity in any single symbol
    commission_bps: float = 2.0        # 0.02% per side (regulatory/exchange fees)
    slippage_bps: float = 5.0          # 0.05% per side (realistic liquid large-cap slippage)
    risk_free_rate_annual: float = 0.0 # Consistent with 0% interest accrued on idle cash

    # Reproducibility seeds for 3-model deep ensemble per fold
    ensemble_seeds: Tuple[int, ...] = (42, 107, 2026)


DEFAULT_CONFIG = BenchmarkConfig()
