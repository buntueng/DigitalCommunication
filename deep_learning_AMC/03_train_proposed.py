#!/usr/bin/env python3
"""
03_train_proposed.py
====================
Train and evaluate the PROPOSED lightweight gated-fusion network for Automatic
Modulation Classification (AMC) on the RadioML2016.10a / 10b datasets, under the
exact same training/evaluation protocol as 02_train_baselines.py so the numbers
are directly comparable.

Proposed model (manuscript Section 3, "Lightweight Gated Fusion Network"):
    * Raw-IQ temporal branch     : Conv1D x2  ->  GRU           -> f_IQ  in R^d
    * Signal-structure branch    : AP transform -> Conv1D x2    -> f_AP  in R^d
    * Gated fusion module        : project both to a common space, then a
                                   softmax gate alpha=[a_IQ, a_AP] (a_IQ+a_AP=1)
                                   produces f_fusion = a_IQ*f~_IQ + a_AP*f~_AP
    * Classifier                 : Linear + Softmax                       -> C

The signal-structure (amplitude-phase) representation z in R^{4xL} is computed
inside the model directly from the raw I/Q frame, so the data loader is byte-for-
byte identical to the baseline script (input stays (N, 2, 128)):
    a(t)      = sqrt(I^2 + Q^2 + eps)
    c_phi(t)  = I / (a + eps)
    s_phi(t)  = Q / (a + eps)
    dphi(t)   = atan2(I[t-1]Q[t] - Q[t-1]I[t],  I[t-1]I[t] + Q[t-1]Q[t])

ABLATION VARIANTS (manuscript Table "Ablation study", rows A1-A4):
    Proposed_IQ      (A1) : raw-IQ branch only,            no fusion
    Proposed_AP      (A2) : signal-structure branch only,  no fusion
    Proposed_Concat  (A3) : both branches, static concatenation fusion
    Proposed         (A4) : both branches, learnable gated fusion  <-- full model

For each model it saves, under  results/<dataset>/<model>_* , the SAME files as
the baseline script (history.csv, metrics.json, per_snr.csv, per_class.csv,
confusion_overall.npy, confusion_highsnr.npy, best.pt) and appends a one-row
summary to results/<dataset>/summary_proposed.csv . For the gated variant it
additionally records the mean learned gate weights in metrics.json.

USAGE
-----
    # full proposed model only
    python 03_train_proposed.py --data ./data/radioml_10a.npz --models Proposed

    # full ablation table (A1..A4) on 10b
    python 03_train_proposed.py --data ./data/radioml_10b.npz \
        --models Proposed_IQ Proposed_AP Proposed_Concat Proposed

    # fast smoke test
    python 03_train_proposed.py --data ./data/radioml_10a.npz --quick
"""
import argparse
import csv
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
#  Signal-structure (amplitude-phase) transform                               #
#  x: (N, 2, L)  ->  z: (N, 4, L)   [a, cos_phi, sin_phi, delta_phi]          #
#  Non-learnable, differentiable, computed on-device from the raw I/Q frame.  #
# --------------------------------------------------------------------------- #
def ap_transform(x, eps=1e-8):
    I = x[:, 0, :]                                  # (N, L)
    Q = x[:, 1, :]
    a = torch.sqrt(I * I + Q * Q + eps)             # amplitude
    c_phi = I / (a + eps)                            # cos(phase)  (normalized I)
    s_phi = Q / (a + eps)                            # sin(phase)  (normalized Q)
    # instantaneous phase difference via complex-product relationship
    I_p, Q_p = I[:, :-1], Q[:, :-1]                  # previous sample
    I_c, Q_c = I[:, 1:], Q[:, 1:]                    # current sample
    num = I_p * Q_c - Q_p * I_c                       # Im(conj(z_{t-1}) * z_t)
    den = I_p * I_c + Q_p * Q_c                       # Re(conj(z_{t-1}) * z_t)
    dphi = torch.atan2(num, den)                     # (N, L-1)
    dphi = torch.cat([torch.zeros_like(dphi[:, :1]), dphi], dim=1)   # pad t=0
    return torch.stack([a, c_phi, s_phi, dphi], dim=1)               # (N, 4, L)


# --------------------------------------------------------------------------- #
#  Branch building blocks                                                     #
# --------------------------------------------------------------------------- #
class RawIQBranch(nn.Module):
    """Conv1D x2 -> GRU.  Output: temporal feature f_IQ in R^d (last hidden)."""

    def __init__(self, d=128, conv_ch=64, dr=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, conv_ch, kernel_size=7, padding=3),
            nn.BatchNorm1d(conv_ch), nn.ReLU(), nn.MaxPool1d(2),     # L -> L/2
            nn.Dropout(dr),
            nn.Conv1d(conv_ch, conv_ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_ch), nn.ReLU(), nn.MaxPool1d(2),     # L/2 -> L/4
            nn.Dropout(dr),
        )
        self.gru = nn.GRU(conv_ch, d, batch_first=True)

    def forward(self, x):                            # x: (N, 2, L)
        h = self.conv(x)                             # (N, C, L/4)
        h = h.permute(0, 2, 1)                        # (N, L/4, C)
        out, _ = self.gru(h)
        return out[:, -1, :]                          # (N, d)


class SignalStructureBranch(nn.Module):
    """AP transform -> Conv1D x2 -> global pooling.  Output: f_AP in R^d."""

    def __init__(self, d=128, conv_ch=64, dr=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(4, conv_ch, kernel_size=7, padding=3),
            nn.BatchNorm1d(conv_ch), nn.ReLU(), nn.MaxPool1d(2),
            nn.Dropout(dr),
            nn.Conv1d(conv_ch, conv_ch, kernel_size=5, padding=2),
            nn.BatchNorm1d(conv_ch), nn.ReLU(), nn.MaxPool1d(2),
            nn.Dropout(dr),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(conv_ch, d)

    def forward(self, x):                            # x: (N, 2, L)
        z = ap_transform(x)                          # (N, 4, L)
        h = self.conv(z)                             # (N, C, L/4)
        h = self.pool(h).squeeze(-1)                 # (N, C)
        return self.proj(h)                          # (N, d)


# --------------------------------------------------------------------------- #
#  Proposed lightweight gated-fusion network (+ ablation variants)            #
# --------------------------------------------------------------------------- #
class GatedFusionAMC(nn.Module):
    """
    variant:
        "gated"   (A4) -> learnable softmax gate over the two branches  [full]
        "concat"  (A3) -> static concatenation of the two branches
        "iq_only" (A1) -> raw-IQ branch only
        "ap_only" (A2) -> signal-structure branch only
    """

    def __init__(self, n_classes, d=128, conv_ch=64, dr=0.3, variant="gated"):
        super().__init__()
        assert variant in {"gated", "concat", "iq_only", "ap_only"}
        self.variant = variant
        self.d = d

        if variant != "ap_only":
            self.iq_branch = RawIQBranch(d=d, conv_ch=conv_ch, dr=dr)
        if variant != "iq_only":
            self.ap_branch = SignalStructureBranch(d=d, conv_ch=conv_ch, dr=dr)

        if variant == "gated":
            # common-space projections (Eq. 7-8) + softmax gate (Eq. 9)
            self.proj_iq = nn.Linear(d, d)
            self.proj_ap = nn.Linear(d, d)
            self.gate = nn.Linear(2 * d, 2)
            clf_in = d
        elif variant == "concat":
            self.proj_iq = nn.Linear(d, d)
            self.proj_ap = nn.Linear(d, d)
            clf_in = 2 * d
        else:                                        # single-branch ablations
            clf_in = d

        self.classifier = nn.Sequential(
            nn.Linear(clf_in, d), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(d, n_classes),
        )
        self._last_alpha = None                      # cached gate (for analysis)

    def forward(self, x):                            # x: (N, 2, L)
        if self.variant == "iq_only":
            return self.classifier(self.iq_branch(x))
        if self.variant == "ap_only":
            return self.classifier(self.ap_branch(x))

        f_iq = self.proj_iq(self.iq_branch(x))       # (N, d)
        f_ap = self.proj_ap(self.ap_branch(x))       # (N, d)

        if self.variant == "concat":
            return self.classifier(torch.cat([f_iq, f_ap], dim=1))

        # gated fusion (A4)
        alpha = F.softmax(self.gate(torch.cat([f_iq, f_ap], dim=1)), dim=1)  # (N,2)
        self._last_alpha = alpha.detach()
        fused = alpha[:, 0:1] * f_iq + alpha[:, 1:2] * f_ap                  # (N,d)
        return self.classifier(fused)


def _proposed(variant):
    def ctor(n_classes):
        return GatedFusionAMC(n_classes, variant=variant)
    return ctor


# registry mirrors the baseline script's MODELS dict so the driver is identical
MODELS = {
    "Proposed":        _proposed("gated"),     # A4 full model
    "Proposed_Concat": _proposed("concat"),    # A3 static concatenation
    "Proposed_IQ":     _proposed("iq_only"),   # A1 raw-IQ branch only
    "Proposed_AP":     _proposed("ap_only"),   # A2 signal-structure only
}
ABLATION_LABEL = {"Proposed_IQ": "A1", "Proposed_AP": "A2",
                  "Proposed_Concat": "A3", "Proposed": "A4"}


# --------------------------------------------------------------------------- #
#  Data  (identical schema to 02_train_baselines.py)                          #
# --------------------------------------------------------------------------- #
def load_data(path):
    d = np.load(path, allow_pickle=True)
    return (d["X_train"], d["y_train"], d["snr_train"],
            d["X_test"], d["y_test"], d["snr_test"],
            list(d["classes"]), list(d["snrs"]))


def make_loader(X, y, batch_size, shuffle):
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32),
                       torch.as_tensor(y, dtype=torch.long))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, drop_last=False)


# --------------------------------------------------------------------------- #
#  Train / evaluate  (identical protocol to the baseline script)              #
# --------------------------------------------------------------------------- #
def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if train:
                optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            if train:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * xb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            total += xb.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def predict(model, X, device, batch_size=2048):
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        preds.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def mean_gate(model, X, device, batch_size=2048):
    """Average learned gate weights [alpha_IQ, alpha_AP] over a sample set."""
    if getattr(model, "variant", None) != "gated":
        return None
    model.eval()
    acc, n = np.zeros(2, dtype="float64"), 0
    for i in range(0, len(X), batch_size):
        xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32, device=device)
        model(xb)
        a = model._last_alpha.cpu().numpy()          # (b, 2)
        acc += a.sum(0)
        n += a.shape[0]
    a_mean = acc / max(n, 1)
    return {"alpha_IQ": float(a_mean[0]), "alpha_AP": float(a_mean[1])}


def measure_inference_ms(model, device, n_warmup=10, n_runs=100):
    model.eval()
    x = torch.randn(1, 2, 128, device=device)
    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_runs * 1000.0  # ms / sample


def count_flops(model, device):
    """Best-effort FLOPs for one sample. Returns float or None."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.randn(1, 2, 128, device=device)
        model.eval()
        fc = FlopCounterMode(display=False)
        with fc, torch.no_grad():
            model(x)
        total = float(fc.get_total_flops())
        return total if total > 0 else None          # GRU kernels untraced -> None
    except Exception:  # noqa: BLE001
        return None


def evaluate(model, X_test, y_test, snr_test, classes, snrs, device):
    y_pred = predict(model, X_test, device)
    overall = float((y_pred == y_test).mean())

    per_snr = {}
    for s in snrs:
        m = snr_test == s
        per_snr[int(s)] = float((y_pred[m] == y_test[m]).mean()) if m.any() else float("nan")

    n = len(classes)
    per_class = {}
    for c in range(n):
        m = y_test == c
        per_class[classes[c]] = float((y_pred[m] == y_test[m]).mean()) if m.any() else float("nan")

    def confusion(mask):
        cm = np.zeros((n, n), dtype="int64")
        for t, p in zip(y_test[mask], y_pred[mask]):
            cm[t, p] += 1
        return cm

    cm_overall = confusion(np.ones_like(y_test, dtype=bool))
    cm_high = confusion(snr_test >= 0)
    high_acc = float((y_pred[snr_test >= 0] == y_test[snr_test >= 0]).mean())
    return overall, high_acc, per_snr, per_class, cm_overall, cm_high


# --------------------------------------------------------------------------- #
#  Driver  (mirrors 02_train_baselines.py)                                    #
# --------------------------------------------------------------------------- #
def train_one(name, args, data, device, out_dir):
    X_tr, y_tr, snr_tr, X_te, y_te, snr_te, classes, snrs = data
    n_classes = len(classes)

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(X_tr))
    n_val = int(len(X_tr) * args.val_split)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    train_loader = make_loader(X_tr[tr_idx], y_tr[tr_idx], args.batch_size, True)
    val_loader = make_loader(X_tr[val_idx], y_tr[val_idx], args.batch_size, False)

    model = MODELS[name](n_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, args.patience // 2))

    label = ABLATION_LABEL.get(name, "")
    print(f"\n=== {name} {('['+label+']') if label else ''}  ({n_params:,} params) ===")
    history, best_val, best_state, bad, best_epoch = [], float("inf"), None, 0, -1
    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, lr=lr_now))
        print(f"  ep{epoch:03d}  tr_loss {tr_loss:.4f} tr_acc {tr_acc:.4f} | "
              f"val_loss {va_loss:.4f} val_acc {va_acc:.4f} | lr {lr_now:.1e}")
        if va_loss < best_val - 1e-5:
            best_val, best_epoch, bad = va_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  early stopping at epoch {epoch} (best {best_epoch})")
                break
    train_time = time.perf_counter() - t_start

    if best_state is not None:
        model.load_state_dict(best_state)

    overall, high_acc, per_snr, per_class, cm_overall, cm_high = evaluate(
        model, X_te, y_te, snr_te, classes, snrs, device)
    inf_ms = measure_inference_ms(model, device)
    flops = count_flops(model, device)
    gate = mean_gate(model, X_te, device)

    print(f"  >> test acc {overall:.4f} | high-SNR(>=0dB) {high_acc:.4f} | "
          f"{inf_ms:.3f} ms/sample"
          + (f" | {flops/1e6:.1f} MFLOPs" if flops else "")
          + (f" | gate a_IQ={gate['alpha_IQ']:.2f} a_AP={gate['alpha_AP']:.2f}"
             if gate else ""))

    # ---- persist everything (same filenames as the baseline script) ----
    base = os.path.join(out_dir, name)
    with open(base + "_history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    with open(base + "_per_snr.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["snr_db", "accuracy"])
        for s in sorted(per_snr): w.writerow([s, per_snr[s]])
    with open(base + "_per_class.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["modulation", "accuracy"])
        for c in classes: w.writerow([c, per_class[c]])
    np.save(base + "_confusion_overall.npy", cm_overall)
    np.save(base + "_confusion_highsnr.npy", cm_high)
    torch.save(model.state_dict(), base + "_best.pt")
    metrics = dict(model=name, variant=getattr(model, "variant", None),
                   ablation=label, params=n_params, flops=flops,
                   overall_acc=overall, high_snr_acc=high_acc,
                   best_val_loss=best_val, best_epoch=best_epoch,
                   epochs_run=len(history), train_time_s=train_time,
                   inference_ms_per_sample=inf_ms, mean_gate=gate,
                   classes=classes, snrs=[int(s) for s in snrs],
                   per_snr=per_snr, per_class=per_class)
    with open(base + "_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Train the proposed gated-fusion AMC model (PyTorch).")
    ap.add_argument("--data", required=True, help="prepared .npz from script 01")
    ap.add_argument("--models", nargs="+", default=["Proposed"],
                    choices=list(MODELS), help="proposed model and/or ablation variants")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=12, help="early-stopping patience")
    ap.add_argument("--val-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=2016)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out-dir", default="./results")
    ap.add_argument("--quick", action="store_true",
                    help="tiny subset + 3 epochs for a fast pipeline test")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cuda" if args.device == "cuda" else "cpu"))
    print(f"[device] {device}")

    data = load_data(args.data)
    if args.quick:
        X_tr, y_tr, snr_tr, X_te, y_te, snr_te, classes, snrs = data
        k = 8000
        data = (X_tr[:k], y_tr[:k], snr_tr[:k], X_te[:k], y_te[:k], snr_te[:k], classes, snrs)
        args.epochs = 3
        print("[quick] using 8k-sample subset, 3 epochs")

    tag = os.path.splitext(os.path.basename(args.data))[0].replace("radioml_", "")
    out_dir = os.path.join(args.out_dir, tag)
    os.makedirs(out_dir, exist_ok=True)

    summary_path = os.path.join(out_dir, "summary_proposed.csv")
    summary_rows = []
    for name in args.models:
        m = train_one(name, args, data, device, out_dir)
        summary_rows.append(dict(
            model=m["model"], ablation=m["ablation"], params=m["params"],
            flops_M=(round(m["flops"] / 1e6, 2) if m["flops"] else ""),
            overall_acc=round(m["overall_acc"], 4),
            high_snr_acc=round(m["high_snr_acc"], 4),
            inference_ms=round(m["inference_ms_per_sample"], 4),
            train_time_s=round(m["train_time_s"], 1),
            epochs_run=m["epochs_run"], best_epoch=m["best_epoch"],
            alpha_IQ=(round(m["mean_gate"]["alpha_IQ"], 3) if m["mean_gate"] else ""),
            alpha_AP=(round(m["mean_gate"]["alpha_AP"], 3) if m["mean_gate"] else "")))

    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    print(f"\n[done] summary -> {summary_path}")
    for r in summary_rows:
        print("  ", r)


if __name__ == "__main__":
    main()
