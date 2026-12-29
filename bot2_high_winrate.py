"""
Bot 2: Ultra-Conservative High-Win-Rate Deep Quant (DeepReversalTCN)
====================================================================
Objective:
  Maximize trade Win Rate by filtering exclusively for oversold short-term mean-reversion
  pullbacks inside structural uptrends, scored by a Dilated 1D Temporal Convolutional Network
  with Squeeze-and-Excitation channel attention and strict high-precision probability filtering.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from quant_core.backtester import TradeSignal, run_portfolio_backtest
from quant_core.config import CHECKPOINTS_DIR, DEFAULT_CONFIG, RESULTS_DIR, BenchmarkConfig
from quant_core.data_loader import load_universe_data
from quant_core.features import (
    FEATURE_COLUMNS,
    build_universe_features,
    compute_triple_barrier_labels,
    extract_purged_sequences,
)
from quant_core.trainer import (
    SequenceStandardScaler,
    predict_ensemble_proba,
    train_single_model,
)


class DilatedResidualBlock(nn.Module):
    """Causal 1D dilated convolutional block with Squeeze-and-Excitation channel weighting."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=self.pad)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=self.pad)
        self.bn2 = nn.BatchNorm1d(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(channels, max(channels // 4, 8)),
            nn.GELU(),
            nn.Linear(max(channels // 4, 8), channels),
            nn.Sigmoid(),
        )

    def _chomp(self, t: torch.Tensor) -> torch.Tensor:
        return t[:, :, : -self.pad] if self.pad > 0 else t

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop(self.act(self.bn1(self._chomp(self.conv1(x)))))
        out = self.drop(self.act(self.bn2(self._chomp(self.conv2(out)))))
        se_w = self.se(out).unsqueeze(-1)
        return self.act(x + out * se_w)


class DeepReversalTCN(nn.Module):
    """Multi-scale Dilated TCN + Squeeze-and-Excitation specialized for short-term bounce precision."""

    def __init__(self, num_features: int, channels: int = 48, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_conv = nn.Conv1d(num_features, channels, kernel_size=1)
        self.blocks = nn.Sequential(
            DilatedResidualBlock(channels, kernel_size=3, dilation=1, dropout=dropout),
            DilatedResidualBlock(channels, kernel_size=3, dilation=2, dropout=dropout),
            DilatedResidualBlock(channels, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(channels * 2),
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(channels, 1)
        self.reg_head = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, F) -> (B, F, L)
        h = self.in_conv(x.transpose(1, 2))
        h = self.blocks(h)
        last_tok = h[:, :, -1]
        mean_tok = h.mean(dim=-1)
        rep = self.head(torch.cat([last_tok, mean_tok], dim=-1))
        return self.cls_head(rep), self.reg_head(rep)


class HighWinRateQuantBot:
    """Bot 2: Ultra-Conservative Mean-Reversion High-Win-Rate AI Strategy."""

    bot_id = "bot2_high_winrate"
    bot_name = "Bot 2: Ultra-Conservative High-Win-Rate AI (Dilated SE-TCN)"
    seq_len = 20
    tp_atr_mult = 1.05
    sl_atr_mult = 2.65
    max_hold_days = 10
    breakeven_trigger_atr = None

    def __init__(self, config: BenchmarkConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.live_models: List[nn.Module] = []
        self.live_scaler: SequenceStandardScaler | None = None
        self.live_threshold: float = 0.72

    @staticmethod
    def candidate_mask(df: pd.DataFrame) -> np.ndarray:
        """
        Strict oversold pullback regime inside confirmed bull uptrends:
          - Asset & Market primary trend intact (Close >= SMA200 and SPY >= SPY_SMA200)
          - Short-term oversold pullback (RSI(5) < 36 or 5-day Z-score < -0.85)
        """
        primary_uptrend = (df["close"] >= df["sma200"]) & (df["spy_bull_regime"] > 0)
        short_dip = (df["rsi_5"] < 36.0) | (df["zscore_5"] < -0.85)
        calm_vol = df["spy_rvol_20"] < 0.30
        mask = primary_uptrend & short_dip & calm_vol
        return mask.fillna(False).values

    @staticmethod
    def calibrate_threshold(val_probs: np.ndarray, val_labels: np.ndarray) -> float:
        """
        Enforce ultra-conservative selectivity: search ONLY top 60th-88th percentile
        conviction thresholds on validation set to maximize Win Rate (precision).
        """
        if len(val_probs) < 12:
            return 0.68

        q_grid = np.linspace(0.60, 0.88, 15)
        min_samples = max(8, int(len(val_probs) * 0.12))
        best_tau = float(np.quantile(val_probs, 0.72))
        best_score = -1.0

        for q in q_grid:
            tau = float(np.quantile(val_probs, q))
            sel = val_probs >= tau
            cnt = int(np.sum(sel))
            if cnt < min_samples:
                continue
            wr = float(np.mean(val_labels[sel]))
            score = wr + 0.04 * q
            if score > best_score:
                best_score = score
                best_tau = tau

        return float(np.clip(best_tau, 0.55, 0.92))

    def _compute_labels(self, feature_frames: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        label_map, ret_map, mask_map = {}, {}, {}
        for sym, df in feature_frames.items():
            lbl, ret = compute_triple_barrier_labels(
                df,
                tp_atr_mult=self.tp_atr_mult,
                sl_atr_mult=self.sl_atr_mult,
                max_hold_days=self.max_hold_days,
                trailing_sl=False,
                min_positive_return=0.0010,
            )
            label_map[sym] = lbl
            ret_map[sym] = ret
            mask_map[sym] = self.candidate_mask(df)
        return label_map, ret_map, mask_map

    def _train_fold_ensemble(
        self,
        feature_frames: Dict[str, pd.DataFrame],
        label_map: Dict[str, np.ndarray],
        ret_map: Dict[str, np.ndarray],
        mask_map: Dict[str, np.ndarray],
        fold_cutoff_date: str,
    ) -> Tuple[List[nn.Module], SequenceStandardScaler, float, dict]:
        cutoff_ts = pd.Timestamp(fold_cutoff_date)
        val_start_ts = cutoff_ts - timedelta(days=365)
        val_start_str = val_start_ts.strftime("%Y-%m-%d")

        # Train on uptrend history so TCN learns bounce vs breakdown dynamics cleanly
        uptrend_train_mask = {
            sym: (df["close"] >= df["sma200"] * 0.95).fillna(False).values
            for sym, df in feature_frames.items()
        }
        x_train, y_train, r_train = extract_purged_sequences(
            feature_frames,
            label_map,
            ret_map,
            seq_len=self.seq_len,
            horizon_days=self.max_hold_days,
            start_date=None,
            end_date_exclusive=val_start_str,
            candidate_mask_map=uptrend_train_mask,
        )
        x_val, y_val, r_val = extract_purged_sequences(
            feature_frames,
            label_map,
            ret_map,
            seq_len=self.seq_len,
            horizon_days=self.max_hold_days,
            start_date=val_start_str,
            end_date_exclusive=fold_cutoff_date,
            candidate_mask_map=mask_map,
        )

        if len(x_val) < 15:
            x_val, y_val, r_val = extract_purged_sequences(
                feature_frames,
                label_map,
                ret_map,
                seq_len=self.seq_len,
                horizon_days=self.max_hold_days,
                start_date=val_start_str,
                end_date_exclusive=fold_cutoff_date,
                candidate_mask_map=uptrend_train_mask,
            )

        scaler = SequenceStandardScaler().fit(x_train)
        x_train_s = scaler.transform(x_train)
        x_val_s = scaler.transform(x_val)

        models: List[nn.Module] = []
        for seed in self.config.ensemble_seeds:
            m = train_single_model(
                model_builder=lambda: DeepReversalTCN(len(FEATURE_COLUMNS), channels=48, dropout=0.25),
                x_train=x_train_s,
                y_train=y_train,
                r_train=r_train,
                x_val=x_val_s,
                y_val=y_val,
                r_val=r_val,
                seed=seed,
                epochs=22,
                batch_size=256,
                lr=1.1e-3,
            )
            models.append(m)

        val_probs = predict_ensemble_proba(models, x_val_s)
        tau = self.calibrate_threshold(val_probs, y_val)
        sel = val_probs >= tau
        val_wr = float(np.mean(y_val[sel]) * 100.0) if np.any(sel) else 0.0

        diag = {
            "cutoff_date": fold_cutoff_date,
            "train_samples": int(len(x_train)),
            "val_samples": int(len(x_val)),
            "calibrated_threshold": round(tau, 4),
            "val_selected_trades": int(np.sum(sel)),
            "val_win_rate_pct": round(val_wr, 2),
        }
        return models, scaler, tau, diag

    def run_walk_forward(self, feature_frames: Dict[str, pd.DataFrame] | None = None) -> Dict:
        if feature_frames is None:
            feature_frames = build_universe_features(load_universe_data(self.config.universe))

        label_map, ret_map, mask_map = self._compute_labels(feature_frames)
        daily_signals: Dict[pd.Timestamp, List[TradeSignal]] = defaultdict(list)
        fold_diagnostics: List[dict] = []

        for test_start, test_end in self.config.walk_forward_folds:
            models, scaler, tau, diag = self._train_fold_ensemble(
                feature_frames, label_map, ret_map, mask_map, fold_cutoff_date=test_start
            )
            fold_diagnostics.append(diag)

            self.live_models = models
            self.live_scaler = scaler
            self.live_threshold = tau

            start_ts = pd.Timestamp(test_start)
            end_ts = pd.Timestamp(test_end)

            for sym, df in feature_frames.items():
                feats = df[FEATURE_COLUMNS].values.astype(np.float32)
                dates = df["date"].values
                mask = mask_map[sym]

                cand_indices: List[int] = []
                cand_seqs: List[np.ndarray] = []
                for t in range(self.seq_len - 1, len(df)):
                    dt = pd.Timestamp(dates[t])
                    if dt < start_ts or dt > end_ts:
                        continue
                    if not mask[t]:
                        continue
                    win = feats[t - self.seq_len + 1 : t + 1]
                    if np.isnan(win).any():
                        continue
                    cand_indices.append(t)
                    cand_seqs.append(win)

                if not cand_seqs:
                    continue

                x_test_s = scaler.transform(np.stack(cand_seqs, axis=0))
                probs = predict_ensemble_proba(models, x_test_s)

                for idx_pos, t in enumerate(cand_indices):
                    p = float(probs[idx_pos])
                    if p >= tau:
                        dt = pd.Timestamp(dates[t])
                        # Conservative fixed-fractional 18% weight per selective setup
                        daily_signals[dt].append(
                            TradeSignal(
                                symbol=sym,
                                probability=p,
                                target_weight=0.18,
                                tp_atr_mult=self.tp_atr_mult,
                                sl_atr_mult=self.sl_atr_mult,
                                max_hold_days=self.max_hold_days,
                                trailing_sl=False,
                                breakeven_trigger_atr=self.breakeven_trigger_atr,
                            )
                        )

        overall_start = self.config.walk_forward_folds[0][0]
        overall_end = self.config.walk_forward_folds[-1][1]
        bt = run_portfolio_backtest(
            feature_frames=feature_frames,
            daily_signals=daily_signals,
            test_start_date=overall_start,
            test_end_date=overall_end,
            config=self.config,
        )
        self._save_checkpoint()
        return {
            "bot_id": self.bot_id,
            "bot_name": self.bot_name,
            "architecture": "3-Block Dilated Causal TCN + Squeeze-and-Excitation Attention (3-Seed Ensemble)",
            "strategy_profile": (
                f"Ultra-Selective Dip Mean-Reversion (+{self.tp_atr_mult:.2f} ATR Quick TP / "
                f"-{self.sl_atr_mult:.2f} ATR Protective SL + High-Quantile Threshold)"
            ),
            "fold_diagnostics": fold_diagnostics,
            **bt,
        }

    def _save_checkpoint(self) -> None:
        if not self.live_models or self.live_scaler is None:
            return
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "bot_id": self.bot_id,
            "threshold": self.live_threshold,
            "scaler_mean": self.live_scaler.mean_,
            "scaler_std": self.live_scaler.std_,
            "state_dicts": [m.state_dict() for m in self.live_models],
        }
        torch.save(payload, CHECKPOINTS_DIR / f"{self.bot_id}.pt")

    def load_or_fit_live(self, feature_frames: Dict[str, pd.DataFrame]) -> None:
        ckpt_path = CHECKPOINTS_DIR / f"{self.bot_id}.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self.live_threshold = float(ckpt["threshold"])
            self.live_scaler = SequenceStandardScaler(mean_=ckpt["scaler_mean"], std_=ckpt["scaler_std"])
            self.live_models = []
            for sd in ckpt["state_dicts"]:
                m = DeepReversalTCN(len(FEATURE_COLUMNS), channels=48, dropout=0.25)
                m.load_state_dict(sd)
                m.eval()
                self.live_models.append(m)
            return

        label_map, ret_map, mask_map = self._compute_labels(feature_frames)
        latest_dt = max(df["date"].max() for df in feature_frames.values()).strftime("%Y-%m-%d")
        models, scaler, tau, _ = self._train_fold_ensemble(
            feature_frames, label_map, ret_map, mask_map, fold_cutoff_date=latest_dt
        )
        self.live_models = models
        self.live_scaler = scaler
        self.live_threshold = tau
        self._save_checkpoint()

    def generate_latest_signals(self, feature_frames: Dict[str, pd.DataFrame]) -> List[dict]:
        self.load_or_fit_live(feature_frames)
        assert self.live_scaler is not None
        recommendations: List[dict] = []

        for sym, df in feature_frames.items():
            if len(df) < self.seq_len:
                continue
            mask = self.candidate_mask(df)
            win = df[FEATURE_COLUMNS].values[-self.seq_len :].astype(np.float32)
            if np.isnan(win).any():
                continue
            x_s = self.live_scaler.transform(win[None, :, :])
            prob = float(predict_ensemble_proba(self.live_models, x_s)[0])
            last = df.iloc[-1]
            close_p = float(last["close"])
            atr_v = float(last["atr_14"])
            qualifies = bool(mask[-1]) and (prob >= self.live_threshold)

            recommendations.append(
                {
                    "symbol": sym,
                    "as_of_date": pd.Timestamp(last["date"]).strftime("%Y-%m-%d"),
                    "close_price": round(close_p, 2),
                    "atr_14": round(atr_v, 2),
                    "regime_candidate": bool(mask[-1]),
                    "probability": round(prob, 4),
                    "threshold": round(self.live_threshold, 4),
                    "action": "BUY" if qualifies else "HOLD",
                    "target_weight": 0.18 if qualifies else 0.0,
                    "take_profit_price": round(close_p + self.tp_atr_mult * atr_v, 2),
                    "stop_loss_price": round(close_p - self.sl_atr_mult * atr_v, 2),
                    "max_hold_days": self.max_hold_days,
                }
            )
        return sorted(recommendations, key=lambda r: r["probability"], reverse=True)


def main() -> None:
    print(f"Running {HighWinRateQuantBot.bot_name} Walk-Forward Training & Out-of-Sample Backtest...")
    bot = HighWinRateQuantBot()
    result = bot.run_walk_forward()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{bot.bot_id}_result.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    main()
