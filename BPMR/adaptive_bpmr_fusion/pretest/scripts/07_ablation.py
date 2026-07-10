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
from bpmr.train import train_v5_gate, predict_v5_gate
from bpmr.metrics import error_count
from bpmr.soft_detector import aligned_target_bits

N_PERBIT_FEATURES = 14


def main():
    """
    Component ablation of the proposed CRR gate:

      Full            = calibration + context + residual
      No residual     = calibration + context
      No context      = calibration + residual, per-bit features only
      No calibration  = context + residual
      v4-equivalent   = per-bit features, no calibration, no residual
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
    common = dict(hidden_dim=cfg["gate_hidden"], epochs=cfg["epochs"],
                  batch_size=cfg["batch_size"], lr=cfg["learning_rate"],
                  weight_decay=cfg["weight_decay"], seed=cfg["seed"],
                  resid_l1=cfg["resid_l1"], val_frac=cfg["val_frac"],
                  patience=cfg["early_stop_patience"])

    variants = {
        "Full (proposed)": dict(X=X_full, ctx=True,
                                resid_scale=cfg["resid_scale"], calib=True),
        "No residual": dict(X=X_full, ctx=True, resid_scale=0.0, calib=True),
        "No context": dict(X=X_perbit, ctx=False,
                           resid_scale=cfg["resid_scale"], calib=True),
        "No calibration": dict(X=X_full, ctx=True,
                               resid_scale=cfg["resid_scale"], calib=False),
        "v4-equivalent": dict(X=X_perbit, ctx=False, resid_scale=0.0, calib=False),
    }

    eq = np.load("results/csv/equalizer_weights.npy")
    bank = joblib.load("results/checkpoints/diversified_detector_bank.joblib")
    r = bank.common_radius
    device = "cuda" if torch.cuda.is_available() else "cpu"

    test_conditions = [(6, 0), (8, 10), (10, 15)]
    rows = []

    for name, spec in variants.items():
        res = train_v5_gate(spec["X"], L, y, input_dim=spec["X"].shape[1],
                            resid_scale=spec["resid_scale"],
                            use_calibration=spec["calib"], **common)

        for idx, (snr, tmr) in enumerate(test_conditions):
            bits, _, equalized, _, _ = simulate_condition(
                cfg, cfg["n_bits_test"], snr, tmr, 0,
                seed=cfg["seed"] + 12000 + idx,
                equalizer_weights=eq
            )
            sources = bank.transform(equalized)
            for track in sorted(sources):
                Ltest = sources[track]
                yfull = aligned_target_bits(bits, track, r)[:len(Ltest)]
                if spec["ctx"]:
                    Xt, Lt = v5_gate_features(Ltest, radius=ctx_r)
                    yt = yfull[ctx_r:-ctx_r] if ctx_r > 0 else yfull
                else:
                    Xt, Lt, yt = reliability_disagreement_features(Ltest), Ltest, yfull
                fused, alpha, resid = predict_v5_gate(res.model, Xt, Lt, device=device)
                e = error_count(yt, fused)
                rows.append({
                    "variant": name, "snr_db": snr, "tmr_pct": tmr,
                    "track": track, "ber": e / len(yt),
                    "alpha1_mean": alpha[:, 0].mean(),
                    "alpha2_mean": alpha[:, 1].mean(),
                    "alpha3_mean": alpha[:, 2].mean(),
                    "resid_abs_mean": float(np.abs(resid).mean()),
                })

    pd.DataFrame(rows).to_csv("results/csv/ablation.csv", index=False)
    print("Saved ablation.csv")


if __name__ == "__main__":
    main()
