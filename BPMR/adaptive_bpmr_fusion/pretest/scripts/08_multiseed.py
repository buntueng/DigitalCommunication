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
from bpmr.pipeline import simulate_condition
from bpmr.features import reliability_disagreement_features, v5_gate_features
from bpmr.baselines import MLPModifier
from bpmr.train import train_v5_gate, predict_v5_gate
from bpmr.metrics import error_count
from bpmr.soft_detector import aligned_target_bits

N_PERBIT_FEATURES = 14


def main():
    """
    Retrain the proposed CRR gate and the strongest baseline (MLP modifier,
    per-bit features) with multiple seeds and report mean +/- std BER at
    representative operating points. This supports statistical claims in
    the manuscript (seed sensitivity of training, not of the channel).
    """
    cfg = load_config("config.json")
    df = pd.read_pickle("results/csv/training_samples.pkl")
    feature_cols = sorted([c for c in df.columns if c.startswith("f")],
                          key=lambda x: int(x[1:]))
    perbit_cols = feature_cols[:N_PERBIT_FEATURES]

    L = df[["L1", "L2", "L3"]].to_numpy(float)
    X_full = df[feature_cols].to_numpy(float)
    X_perbit = df[perbit_cols].to_numpy(float)
    y = df["y"].to_numpy(float)

    ctx_r = cfg["gate_context_radius"]
    eq = np.load("results/csv/equalizer_weights.npy")
    bank = joblib.load("results/checkpoints/diversified_detector_bank.joblib")
    r = bank.common_radius
    device = "cuda" if torch.cuda.is_available() else "cpu"

    test_conditions = [(6, 0), (8, 10), (10, 15)]
    # Pre-simulate test sets once so seed variation reflects training only.
    tests = []
    for idx, (snr, tmr) in enumerate(test_conditions):
        bits, _, equalized, _, _ = simulate_condition(
            cfg, cfg["n_bits_test"], snr, tmr, 0,
            seed=cfg["seed"] + 15000 + idx, equalizer_weights=eq)
        tests.append((snr, tmr, bits, bank.transform(equalized)))

    rows = []
    for seed in cfg["seeds"]:
        v5 = train_v5_gate(
            X_full, L, y, input_dim=X_full.shape[1],
            hidden_dim=cfg["gate_hidden"], epochs=cfg["epochs"],
            batch_size=cfg["batch_size"], lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"], seed=seed,
            resid_scale=cfg["resid_scale"], use_calibration=True,
            resid_l1=cfg["resid_l1"], val_frac=cfg["val_frac"],
            patience=cfg["early_stop_patience"])
        mlp = MLPModifier(seed=seed).fit(X_perbit, y)

        for snr, tmr, bits, sources in tests:
            for track in sorted(sources):
                Lt = sources[track]
                yfull = aligned_target_bits(bits, track, r)[:len(Lt)]
                Xc, Lc = v5_gate_features(Lt, radius=ctx_r)
                yc = yfull[ctx_r:-ctx_r] if ctx_r > 0 else yfull
                fused, _, _ = predict_v5_gate(v5.model, Xc, Lc, device=device)
                Xp = reliability_disagreement_features(Lt)
                rows.append({"seed": seed, "snr_db": snr, "tmr_pct": tmr,
                             "track": track, "method": "Proposed CRR gate",
                             "ber": error_count(yc, fused) / len(yc)})
                sc = mlp.decision_function(Xp)
                rows.append({"seed": seed, "snr_db": snr, "tmr_pct": tmr,
                             "track": track, "method": "MLP modifier",
                             "ber": error_count(yfull, sc) / len(yfull)})

    out = pd.DataFrame(rows)
    out.to_csv("results/csv/multiseed.csv", index=False)
    summary = (out.groupby(["method", "snr_db", "tmr_pct"])["ber"]
               .agg(["mean", "std"]).reset_index())
    summary.to_csv("results/csv/multiseed_summary.csv", index=False)
    print(summary.to_string(index=False))
    print("Saved multiseed.csv and multiseed_summary.csv")


if __name__ == "__main__":
    main()
