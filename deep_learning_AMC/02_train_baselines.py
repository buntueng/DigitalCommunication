#!/usr/bin/env python3
"""
02_train_baselines.py
=====================
Train and evaluate baseline deep-learning models for Automatic Modulation
Classification (AMC) on the RadioML2016.10a / 10b datasets, and record every
result needed for a paper's comparison section.

Baselines (all verified to build on (N, 2, 128) input):
    VTCNN2 : classic O'Shea CNN              (historical floor)
    CLDNN  : CNN + LSTM hybrid               (West & O'Shea)
    LSTM2  : 2-layer LSTM                    (Rajendran et al.)
    GRU2   : 2-layer GRU                     (light recurrent baseline)
    MCLDNN : multi-channel CNN-LSTM-DNN      (Xu et al., must-beat SOTA)

For each model it saves, under  results/<dataset>/<model>_* :
    *_history.csv          per-epoch train/val loss & accuracy + lr
    *_metrics.json         overall/high-SNR accuracy, params, inference time, timing
    *_per_snr.csv          accuracy at each SNR (the key AMC curve)
    *_per_class.csv        recall per modulation
    *_confusion_overall.npy / *_confusion_highsnr.npy
    *_best.pt              best model weights (by val loss)
and appends a one-row summary to  results/<dataset>/summary.csv .

USAGE
-----
    python 02_train_baselines.py --data ./data/radioml_10a.npz
    python 02_train_baselines.py --data ./data/radioml_10a.npz --models VTCNN2 MCLDNN
    python 02_train_baselines.py --data ./data/radioml_10b.npz --epochs 100 --batch-size 1024
    python 02_train_baselines.py --data ./data/radioml_10a.npz --quick   # fast smoke test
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
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore", message=".*padding='same'.*")  # benign MCLDNN conv warning


# --------------------------------------------------------------------------- #
#  Models  (architectures validated by forward-pass before release)
# --------------------------------------------------------------------------- #
class VTCNN2(nn.Module):
    def __init__(self, n_classes, dr=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 256, (1, 3), padding=(0, 1)), nn.ReLU(), nn.Dropout(dr),
            nn.Conv2d(256, 80, (2, 3), padding=(0, 1)), nn.ReLU(), nn.Dropout(dr),
            nn.Flatten(),
            nn.Linear(80 * 1 * 128, 256), nn.ReLU(), nn.Dropout(dr),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):                       # (N,2,128)
        return self.net(x.unsqueeze(1))


class CLDNN(nn.Module):
    def __init__(self, n_classes, dr=0.5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 256, (1, 3), padding=(0, 1)), nn.ReLU(), nn.Dropout(dr),
            nn.Conv2d(256, 256, (1, 3), padding=(0, 1)), nn.ReLU(), nn.Dropout(dr),
            nn.Conv2d(256, 80, (1, 3), padding=(0, 1)), nn.ReLU(), nn.Dropout(dr),
        )
        self.lstm = nn.LSTM(80 * 2, 128, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Dropout(dr),
                                nn.Linear(128, n_classes))

    def forward(self, x):
        x = self.conv(x.unsqueeze(1))                            # (N,80,2,128)
        x = x.permute(0, 3, 1, 2).reshape(x.size(0), 128, 160)   # (N,128,160)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LSTM2(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(2, 128, num_layers=2, batch_first=True)
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x.permute(0, 2, 1))   # (N,128,2)
        return self.fc(out[:, -1, :])


class GRU2(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.gru = nn.GRU(2, 128, num_layers=2, batch_first=True)
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        out, _ = self.gru(x.permute(0, 2, 1))
        return self.fc(out[:, -1, :])


class MCLDNN(nn.Module):
    def __init__(self, n_classes, dr=0.5):
        super().__init__()
        self.c_iq = nn.Conv2d(1, 50, (2, 8), padding="same")
        self.c_i = nn.Conv1d(1, 50, 8, padding="same")
        self.c_q = nn.Conv1d(1, 50, 8, padding="same")
        self.c_23 = nn.Conv2d(50, 50, (1, 8), padding="same")
        self.c_comb = nn.Conv2d(100, 100, (2, 5))          # valid
        self.lstm1 = nn.LSTM(100, 128, batch_first=True)
        self.lstm2 = nn.LSTM(128, 128, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(128, 128), nn.SELU(), nn.Dropout(dr),
            nn.Linear(128, 128), nn.SELU(), nn.Dropout(dr),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):                        # (N,2,128)
        iq = x.unsqueeze(1)
        i, q = x[:, 0:1, :], x[:, 1:2, :]
        x1 = torch.relu(self.c_iq(iq))                       # (N,50,2,128)
        x2 = torch.relu(self.c_i(i)).unsqueeze(2)            # (N,50,1,128)
        x3 = torch.relu(self.c_q(q)).unsqueeze(2)
        x23 = torch.relu(self.c_23(torch.cat([x2, x3], 2)))  # (N,50,2,128)
        x = torch.cat([x1, x23], 1)                          # (N,100,2,128)
        x = torch.relu(self.c_comb(x)).squeeze(2).permute(0, 2, 1)  # (N,124,100)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        return self.fc(x[:, -1, :])


MODELS = {"VTCNN2": VTCNN2, "CLDNN": CLDNN, "LSTM2": LSTM2, "GRU2": GRU2, "MCLDNN": MCLDNN}


# --------------------------------------------------------------------------- #
#  Data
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
#  Train / evaluate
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
        # Fused LSTM/GRU kernels are not traced; report as uncountable, not 0.
        return total if total > 0 else None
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
    cm_high = confusion(snr_test >= 0)          # aggregated high-SNR confusion
    high_acc = float((y_pred[snr_test >= 0] == y_test[snr_test >= 0]).mean())
    return overall, high_acc, per_snr, per_class, cm_overall, cm_high


# --------------------------------------------------------------------------- #
#  Driver
# --------------------------------------------------------------------------- #
def train_one(name, args, data, device, out_dir):
    X_tr, y_tr, snr_tr, X_te, y_te, snr_te, classes, snrs = data
    n_classes = len(classes)

    # carve a validation split off the training set (for early stopping)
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

    print(f"\n=== {name}  ({n_params:,} params) ===")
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

    print(f"  >> test acc {overall:.4f} | high-SNR(>=0dB) {high_acc:.4f} | "
          f"{inf_ms:.3f} ms/sample"
          + (f" | {flops/1e6:.1f} MFLOPs" if flops else ""))

    # ---- persist everything ----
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
    metrics = dict(model=name, params=n_params, flops=flops,
                   overall_acc=overall, high_snr_acc=high_acc,
                   best_val_loss=best_val, best_epoch=best_epoch,
                   epochs_run=len(history), train_time_s=train_time,
                   inference_ms_per_sample=inf_ms,
                   classes=classes, snrs=[int(s) for s in snrs],
                   per_snr=per_snr, per_class=per_class)
    with open(base + "_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Train AMC baseline models (PyTorch).")
    ap.add_argument("--data", required=True, help="prepared .npz from script 01")
    ap.add_argument("--models", nargs="+", default=list(MODELS),
                    choices=list(MODELS), help="subset of models to run")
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

    summary_path = os.path.join(out_dir, "summary.csv")
    summary_rows = []
    for name in args.models:
        m = train_one(name, args, data, device, out_dir)
        summary_rows.append(dict(
            model=m["model"], params=m["params"],
            flops_M=(round(m["flops"] / 1e6, 2) if m["flops"] else ""),
            overall_acc=round(m["overall_acc"], 4),
            high_snr_acc=round(m["high_snr_acc"], 4),
            inference_ms=round(m["inference_ms_per_sample"], 4),
            train_time_s=round(m["train_time_s"], 1),
            epochs_run=m["epochs_run"], best_epoch=m["best_epoch"]))

    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    print(f"\n[done] summary -> {summary_path}")
    for r in summary_rows:
        print("  ", r)


if __name__ == "__main__":
    main()
