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
from bpmr.models import ReliabilityGate, CalibratedResidualReliabilityGate
from bpmr.train import predict_gate, predict_v5_gate
from bpmr.metrics import error_count, wilson_interval
from bpmr.baselines import equal_sum, magnitude_weighted, max_confidence
from bpmr.soft_detector import aligned_target_bits


def main():
    cfg = load_config("config.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx_r = cfg["gate_context_radius"]
    eq = np.load("results/csv/equalizer_weights.npy")
    bank = joblib.load("results/checkpoints/diversified_detector_bank.joblib")
    lsvm = joblib.load("results/checkpoints/lsvm.joblib")
    mlp = joblib.load("results/checkpoints/mlp_modifier.joblib")
    mlp_ctx = joblib.load("results/checkpoints/mlp_modifier_context.joblib")

    ck4 = torch.load("results/checkpoints/gate_v4.pt", map_location=device)
    v4 = ReliabilityGate(ck4["input_dim"], ck4["hidden_dim"])
    v4.load_state_dict(ck4["state_dict"])

    ck5 = torch.load("results/checkpoints/gate_v5.pt", map_location=device)
    v5 = CalibratedResidualReliabilityGate(
        ck5["input_dim"], ck5["hidden_dim"],
        resid_scale=ck5["resid_scale"], use_calibration=ck5["use_calibration"])
    v5.load_state_dict(ck5["state_dict"])

    rows, idx = [], 0
    r = bank.common_radius

    for snr in cfg["unseen_snrs_db"]:
        for tmr in cfg["unseen_tmrs_pct"]:
            bits, _, equalized, _, _ = simulate_condition(
                cfg, cfg["n_bits_test"], snr, tmr, 0,
                seed=cfg["seed"] + 9000 + idx,
                equalizer_weights=eq
            )
            idx += 1
            sources = bank.transform(equalized)

            for track in sorted(sources):
                L = sources[track]
                y = aligned_target_bits(bits, track, r)[:len(L)]
                X_perbit = reliability_disagreement_features(L)
                Xc, Lc = v5_gate_features(L, radius=ctx_r)
                yc = y[ctx_r:-ctx_r] if ctx_r > 0 else y

                gfused, _, _ = predict_v5_gate(v5, Xc, Lc, device=device)
                v4fused, _ = predict_gate(v4, X_perbit, L, device=device)

                scores = {
                    "Upper-ITI source": (L[:, 0], y),
                    "Along-ISI source": (L[:, 1], y),
                    "Lower-ITI source": (L[:, 2], y),
                    "Equal SIA": (equal_sum(L), y),
                    "Magnitude weighted": (magnitude_weighted(L), y),
                    "Max confidence": (max_confidence(L), y),
                    "LSVM": (lsvm.decision_function(X_perbit), y),
                    "MLP modifier": (mlp.decision_function(X_perbit), y),
                    "MLP modifier (context)": (mlp_ctx.decision_function(Xc), yc),
                    "Reliability gate (v4)": (v4fused, y),
                    "Proposed CRR gate": (gfused, yc),
                }

                for method, (score, yy) in scores.items():
                    e = error_count(yy, score)
                    lo, hi = wilson_interval(e, len(yy))
                    rows.append({
                        "snr_db": snr, "tmr_pct": tmr, "track": track,
                        "method": method, "n_bits": len(yy), "errors": e,
                        "ber": e / len(yy),
                        "ber_ci_low": lo, "ber_ci_high": hi,
                        "condition_type": "unseen"
                    })

    pd.DataFrame(rows).to_csv("results/csv/unseen_conditions.csv", index=False)
    print("Saved unseen-condition results.")


if __name__ == "__main__":
    main()
