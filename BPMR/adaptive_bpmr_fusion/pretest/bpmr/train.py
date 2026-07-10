from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import torch
from .models import ReliabilityGate, CalibratedResidualReliabilityGate


@dataclass
class TrainResult:
    model: torch.nn.Module
    history: pd.DataFrame


def logistic_llr_loss(fused: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.softplus(-y * fused).mean()


def train_gate(features: np.ndarray, llrs: np.ndarray, y: np.ndarray,
               input_dim: int, hidden_dim: int = 16, epochs: int = 30,
               batch_size: int = 1024, lr: float = 1e-3,
               weight_decay: float = 1e-4, seed: int = 42,
               device: str | None = None) -> TrainResult:
    """Version-4 gate training, kept for the ablation study."""
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = ReliabilityGate(input_dim=input_dim, hidden_dim=hidden_dim).to(device)
    Xt = torch.tensor(features, dtype=torch.float32)
    Lt = torch.tensor(llrs, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    hist = []
    n = len(Xt)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for s in range(0, n, batch_size):
            idx = perm[s:s + batch_size]
            xb, lb, yb = Xt[idx].to(device), Lt[idx].to(device), yt[idx].to(device)
            opt.zero_grad(set_to_none=True)
            fused, _ = model(xb, lb)
            loss = logistic_llr_loss(fused, yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        hist.append({"epoch": epoch, "loss": total / n})
    return TrainResult(model=model, history=pd.DataFrame(hist))


def train_v5_gate(features: np.ndarray, llrs: np.ndarray, y: np.ndarray,
                  input_dim: int, hidden_dim: int = 24, epochs: int = 40,
                  batch_size: int = 2048, lr: float = 1e-3,
                  weight_decay: float = 1e-4, seed: int = 42,
                  resid_scale: float = 4.0, use_calibration: bool = True,
                  resid_l1: float = 0.0, val_frac: float = 0.1,
                  patience: int = 6, device: str | None = None) -> TrainResult:
    """
    Version-5 training:
      - held-out validation split with early stopping (best-checkpoint restore);
      - cosine learning-rate schedule;
      - optional L1 penalty on the residual term to keep corrections sparse.
    """
    torch.manual_seed(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CalibratedResidualReliabilityGate(
        input_dim=input_dim, hidden_dim=hidden_dim,
        resid_scale=resid_scale, use_calibration=use_calibration
    ).to(device)
    model.set_input_stats(features.mean(axis=0), features.std(axis=0) + 1e-8)

    n = len(features)
    idx = np.random.default_rng(seed).permutation(n)
    n_val = max(1, int(n * val_frac))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]

    Xt = torch.tensor(features, dtype=torch.float32)
    Lt = torch.tensor(llrs, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    Xv, Lv, yv = Xt[val_idx].to(device), Lt[val_idx].to(device), yt[val_idx].to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    hist, best_val, best_state, bad = [], float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.default_rng(seed + epoch).permutation(len(tr_idx))
        total = 0.0
        for s in range(0, len(tr_idx), batch_size):
            b = tr_idx[perm[s:s + batch_size]]
            xb, lb, yb = Xt[b].to(device), Lt[b].to(device), yt[b].to(device)
            opt.zero_grad(set_to_none=True)
            fused, _, resid = model(xb, lb)
            loss = logistic_llr_loss(fused, yb)
            if resid_l1 > 0:
                loss = loss + resid_l1 * resid.abs().mean()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(b)
        sched.step()

        model.eval()
        with torch.no_grad():
            fv, _, _ = model(Xv, Lv)
            vloss = float(logistic_llr_loss(fv, yv).item())
        hist.append({"epoch": epoch, "train_loss": total / len(tr_idx),
                     "val_loss": vloss})
        if vloss < best_val - 1e-5:
            best_val = vloss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return TrainResult(model=model, history=pd.DataFrame(hist))


@torch.no_grad()
def predict_gate(model: ReliabilityGate, features: np.ndarray, llrs: np.ndarray,
                 batch_size: int = 8192, device: str | None = None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    fused_all, alpha_all = [], []
    for start in range(0, len(features), batch_size):
        x = torch.tensor(features[start:start + batch_size], dtype=torch.float32, device=device)
        l = torch.tensor(llrs[start:start + batch_size], dtype=torch.float32, device=device)
        fused, alpha = model(x, l)
        fused_all.append(fused.cpu().numpy())
        alpha_all.append(alpha.cpu().numpy())
    return np.concatenate(fused_all), np.concatenate(alpha_all)


@torch.no_grad()
def predict_v5_gate(model: CalibratedResidualReliabilityGate,
                    features: np.ndarray, llrs: np.ndarray,
                    batch_size: int = 8192, device: str | None = None):
    """Returns (fused, alpha, residual)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    fused_all, alpha_all, resid_all = [], [], []
    for start in range(0, len(features), batch_size):
        x = torch.tensor(features[start:start + batch_size], dtype=torch.float32, device=device)
        l = torch.tensor(llrs[start:start + batch_size], dtype=torch.float32, device=device)
        fused, alpha, resid = model(x, l)
        fused_all.append(fused.cpu().numpy())
        alpha_all.append(alpha.cpu().numpy())
        resid_all.append(resid.cpu().numpy())
    return (np.concatenate(fused_all), np.concatenate(alpha_all),
            np.concatenate(resid_all))
