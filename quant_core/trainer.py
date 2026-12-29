"""Leak-free PyTorch time-series sequence scaler and walk-forward ensemble trainer."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Callable, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class SequenceStandardScaler:
    """Standardizes 3D tensors (N, L, F) using statistics strictly from training fold."""

    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "SequenceStandardScaler":
        flat = x.reshape(-1, x.shape[-1])
        self.mean_ = np.mean(flat, axis=0, dtype=np.float64).astype(np.float32)
        std = np.std(flat, axis=0, dtype=np.float64).astype(np.float32)
        self.std_ = np.where(std < 1e-6, 1.0, std).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("SequenceStandardScaler must be fit before transform")
        scaled = (x - self.mean_[None, None, :]) / self.std_[None, None, :]
        return np.clip(scaled, -8.0, 8.0).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def train_single_model(
    model_builder: Callable[[], nn.Module],
    x_train: np.ndarray,
    y_train: np.ndarray,
    r_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    r_val: np.ndarray | None = None,
    seed: int = 42,
    epochs: int = 22,
    batch_size: int = 256,
    lr: float = 1.2e-3,
    weight_decay: float = 3e-4,
    label_smoothing: float = 0.02,
    aux_reg_weight: float = 0.30,
) -> nn.Module:
    """
    Train one PyTorch neural network with calibrated unweighted BCE + Huber multi-task loss
    and consistent chronological validation early stopping.
    """
    set_global_seed(seed)
    device = get_device()
    model = model_builder().to(device)

    # Unweighted BCE ensures predicted sigmoid probabilities are true calibrated posteriors P(y=1|x)
    # and keeps training objective identical to validation early-stopping objective.
    bce = nn.BCEWithLogitsLoss()
    huber = nn.HuberLoss(delta=0.05)

    train_ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train),
        torch.from_numpy(r_train),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    xv_t = torch.from_numpy(x_val).to(device)
    yv_t = torch.from_numpy(y_val).to(device)
    rv_t = torch.from_numpy(r_val).to(device) if r_val is not None else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.1)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience = 5
    stale_epochs = 0

    for _epoch in range(epochs):
        model.train()
        for bx, by, br in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            br = br.to(device)

            smoothed_y = by * (1.0 - label_smoothing) + 0.5 * label_smoothing
            optimizer.zero_grad()
            out = model(bx)
            if isinstance(out, tuple):
                logits, pred_ret = out
                loss = bce(logits.squeeze(-1), smoothed_y) + aux_reg_weight * huber(
                    pred_ret.squeeze(-1), br * 10.0
                )
            else:
                logits = out
                loss = bce(logits.squeeze(-1), smoothed_y)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_out = model(xv_t)
            if isinstance(v_out, tuple):
                v_logits, v_ret = v_out
                v_loss_t = bce(v_logits.squeeze(-1), yv_t)
                if rv_t is not None:
                    v_loss_t = v_loss_t + aux_reg_weight * huber(v_ret.squeeze(-1), rv_t * 10.0)
                v_loss = float(v_loss_t.item())
            else:
                v_loss = float(bce(v_out.squeeze(-1), yv_t).item())

        if v_loss < best_val_loss - 1e-4:
            best_val_loss = v_loss
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_ensemble_proba(models: List[nn.Module], x_scaled: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Compute calibrated ensemble average probability across trained seed models."""
    if len(x_scaled) == 0:
        return np.empty((0,), dtype=np.float32)

    device = get_device()
    probs_sum = np.zeros(len(x_scaled), dtype=np.float64)

    for model in models:
        model.eval()
        preds: List[np.ndarray] = []
        for start in range(0, len(x_scaled), batch_size):
            batch = torch.from_numpy(x_scaled[start : start + batch_size]).to(device)
            out = model(batch)
            logits = out[0] if isinstance(out, tuple) else out
            p = torch.sigmoid(logits.squeeze(-1)).cpu().numpy()
            preds.append(np.atleast_1d(p))
        probs_sum += np.concatenate(preds, axis=0)

    return (probs_sum / len(models)).astype(np.float32)
