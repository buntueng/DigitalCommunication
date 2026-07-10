from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from bpmr.config import load_config
from bpmr.baselines import StaticWeightedFusion, LSVMRefiner, LogisticFusion, MLPModifier
from bpmr.train import train_gate, train_v5_gate
from bpmr.utils import ensure_dir

N_PERBIT_FEATURES = 14  # first 14 columns = per-bit reliability/disagreement set


def main():
    cfg = load_config("config.json")
    ckpt = ensure_dir("results/checkpoints")
    csv_dir = ensure_dir("results/csv")

    df = pd.read_pickle("results/csv/training_samples.pkl")
    feature_cols = sorted(
        [c for c in df.columns if c.startswith("f")],
        key=lambda x: int(x[1:])
    )
    perbit_cols = feature_cols[:N_PERBIT_FEATURES]

    L = df[["L1", "L2", "L3"]].to_numpy(float)
    X_full = df[feature_cols].to_numpy(float)     # per-bit + context
    X_perbit = df[perbit_cols].to_numpy(float)    # per-bit only (fair to v4 baselines)
    y = df["y"].to_numpy(float)

    # ---------------- classical / learned baselines ----------------
    static = StaticWeightedFusion().fit(L, y)
    joblib.dump(static, ckpt / "static_weighted.joblib")

    lsvm = LSVMRefiner(seed=cfg["seed"]).fit(X_perbit, y)
    joblib.dump(lsvm, ckpt / "lsvm.joblib")

    logf = LogisticFusion(seed=cfg["seed"]).fit(X_perbit, y)
    joblib.dump(logf, ckpt / "logistic_fusion.joblib")

    mlp = MLPModifier(seed=cfg["seed"]).fit(X_perbit, y)
    joblib.dump(mlp, ckpt / "mlp_modifier.joblib")

    # Fairness baseline: unconstrained MLP given the SAME context features
    # as the proposed gate.
    mlp_ctx = MLPModifier(seed=cfg["seed"]).fit(X_full, y)
    joblib.dump(mlp_ctx, ckpt / "mlp_modifier_context.joblib")

    # ---------------- v4 gate (ablation reference) ----------------
    v4 = train_gate(
        X_perbit, L, y,
        input_dim=X_perbit.shape[1],
        hidden_dim=cfg["gate_hidden"],
        epochs=min(cfg["epochs"], 30),
        batch_size=cfg["batch_size"],
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        seed=cfg["seed"]
    )
    torch.save({
        "state_dict": v4.model.state_dict(),
        "input_dim": X_perbit.shape[1],
        "hidden_dim": cfg["gate_hidden"]
    }, ckpt / "gate_v4.pt")

    # ---------------- v5 proposed model ----------------
    v5 = train_v5_gate(
        X_full, L, y,
        input_dim=X_full.shape[1],
        hidden_dim=cfg["gate_hidden"],
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
        seed=cfg["seed"],
        resid_scale=cfg["resid_scale"],
        use_calibration=True,
        resid_l1=cfg["resid_l1"],
        val_frac=cfg["val_frac"],
        patience=cfg["early_stop_patience"],
    )
    torch.save({
        "state_dict": v5.model.state_dict(),
        "input_dim": X_full.shape[1],
        "hidden_dim": cfg["gate_hidden"],
        "resid_scale": cfg["resid_scale"],
        "use_calibration": True,
    }, ckpt / "gate_v5.pt")

    v5.history.to_csv(csv_dir / "history_gate_v5.csv", index=False)
    pd.DataFrame({"feature": feature_cols}).to_csv(
        csv_dir / "gate_feature_columns.csv", index=False
    )
    print("Saved trained models (baselines, v4 gate, v5 gate).")


if __name__ == "__main__":
    main()
