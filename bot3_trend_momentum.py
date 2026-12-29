"""
Bot 3: Momentum & Trend-Following Deep Quant (TransformerTrendNet)
==================================================================
Objective:
  Capture large multi-week momentum trends and breakouts using a Positional-Encoded
  Transformer Encoder over 30-day sequences paired with wide asymmetric profit targets
  (+5.5 ATR) and Trailing ATR Chandelier Stops (accepting lower win rate for high payoff ratio).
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


class TransformerTrendNet(nn.Module):
    """Sequence Transformer Encoder tailored for multi-week momentum breakout persistence."""

    def __init__(
        self,
        num_features: int,
        seq_len: int = 30,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model * 2)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(d_model, 1)
        self.reg_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        L = x.size(1)
        h = self.input_proj(x) + self.pos_emb[:, :L, :]
        enc = self.encoder(h)
        fused = self.norm(torch.cat([enc[:, -1, :], enc.mean(dim=1)], dim=-1))
        rep = self.head(fused)
        return self.cls_head(rep), self.reg_head(rep)


class TrendMomentumQuantBot:
    """Bot 3: Momentum & Trend-Following AI Strategy."""

    bot_id = "bot3_trend_momentum"
    bot_name = "Bot 3: Momentum & Trend-Following AI (Transformer)"
    seq_len = 30
    tp_atr_mult = 8.00
    sl_atr_mult = 3.15
    max_hold_days = 45

    def __init__(self, config: BenchmarkConfig = DEFAULT_CONFIG) -> None:
        self.config = config
        self.live_models: List[nn.Module] = []
        self.live_scaler: SequenceStandardScaler | None = None
        self.live_threshold: float = 0.52

    @staticmethod
    def candidate_mask(df: pd.DataFrame) -> np.ndarray:
        """
        Macro momentum breakout & trend alignment filter:
          - Price above SMA50 and SMA200 (primary & intermediate trend aligned)
          - Positive 20-day momentum & upper 20-day channel thrust
        """
        trend_aligned = (df["close"] > df["sma50"]) & (df["close"] > df["sma200"]) & (df["sma50"] >= df["sma200"] * 0.98)
        pos_momentum = (df["ret_20d"] > 0.015) & (df["donchian_pos_20"] >= 0.75)
        mask = trend_aligned & pos_momentum
        return mask.fillna(False).values

    @staticmethod
    def calibrate_threshold(val_probs: np.ndarray, val_rets: np.ndarray) -> float:
        """Optimize validation threshold for total trend payoff & positive asymmetric expectancy."""
        if len(val_probs) < 15:
            return 0.50

        best_tau = float(np.quantile(val_probs, 0.45))
        best_score = -1e9
        q_grid = np.linspace(0.25, 0.75, 21)
        min_cnt = max(12, int(len(val_probs) * 0.20))

        for q in q_grid:
            tau = float(np.quantile(val_probs, q))
            sel = val_probs >= tau
            cnt = int(np.sum(sel))
            if cnt < min_cnt:
                continue
            sub_rets = val_rets[sel]
            mean_ret = float(np.mean(sub_rets))
            if mean_ret <= 0:
                continue
            score = mean_ret * np.sqrt(min(cnt, 100))
            if score > best_score:
                best_score = score
                best_tau = tau

        return float(np.clip(best_tau, 0.35, 0.80))

    def _compute_labels(self, feature_frames: Dict[str, pd.DataFrame]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        label_map, ret_map, mask_map = {}, {}, {}
        for sym, df in feature_frames.items():
            lbl, ret = compute_triple_barrier_labels(
                df,
                tp_atr_mult=self.tp_atr_mult,
                sl_atr_mult=self.sl_atr_mult,
                max_hold_days=self.max_hold_days,
                trailing_sl=True,
                min_positive_return=0.005,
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

        x_train, y_train, r_train = extract_purged_sequences(
            feature_frames,
            label_map,
            ret_map,
            seq_len=self.seq_len,
            horizon_days=self.max_hold_days,
            start_date=None,
            end_date_exclusive=val_start_str,
            candidate_mask_map=mask_map,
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
                candidate_mask_map=None,
            )

        scaler = SequenceStandardScaler().fit(x_train)
        x_train_s = scaler.transform(x_train)
        x_val_s = scaler.transform(x_val)

        models: List[nn.Module] = []
        for seed in self.config.ensemble_seeds:
            m = train_single_model(
                model_builder=lambda: TransformerTrendNet(
                    len(FEATURE_COLUMNS), seq_len=self.seq_len, d_model=64, nhead=4, num_layers=2, dropout=0.25
                ),
                x_train=x_train_s,
                y_train=y_train,
                r_train=r_train,
                x_val=x_val_s,
                y_val=y_val,
                r_val=r_val,
                seed=seed,
                epochs=22,
                batch_size=256,
                lr=1.0e-3,
            )
            models.append(m)

        val_probs = predict_ensemble_proba(models, x_val_s)
        tau = self.calibrate_threshold(val_probs, r_val)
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
                        # Aggressive 24% allocation on confirmed momentum breakouts
                        daily_signals[dt].append(
                            TradeSignal(
                                symbol=sym,
                                probability=p,
                                target_weight=0.24,
                                tp_atr_mult=self.tp_atr_mult,
                                sl_atr_mult=self.sl_atr_mult,
                                max_hold_days=self.max_hold_days,
                                trailing_sl=True,
                                breakeven_trigger_atr=None,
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
            "architecture": "2-Layer Transformer Encoder + Positional Encoding (3-Seed Ensemble, 30d Window)",
            "strategy_profile": (
                f"Momentum Breakout & Trend-Following (+{self.tp_atr_mult:.2f} ATR Wide Target / "
                f"{self.sl_atr_mult:.2f} ATR Close-Based Trailing Chandelier Stop)"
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
                m = TransformerTrendNet(
                    len(FEATURE_COLUMNS), seq_len=self.seq_len, d_model=64, nhead=4, num_layers=2, dropout=0.25
                )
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
                    "target_weight": 0.24 if qualifies else 0.0,
                    "take_profit_price": round(close_p + self.tp_atr_mult * atr_v, 2),
                    "stop_loss_price": round(close_p - self.sl_atr_mult * atr_v, 2),
                    "max_hold_days": self.max_hold_days,
                }
            )
        return sorted(recommendations, key=lambda r: r["probability"], reverse=True)


def main() -> None:
    print(f"Running {TrendMomentumQuantBot.bot_name} Walk-Forward Training & Out-of-Sample Backtest...")
    bot = TrendMomentumQuantBot()
    result = bot.run_walk_forward()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{bot.bot_id}_result.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    main()
