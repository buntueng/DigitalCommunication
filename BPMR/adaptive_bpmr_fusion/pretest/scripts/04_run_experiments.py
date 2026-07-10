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
from bpmr.baselines import (
    equal_sum, magnitude_weighted, softmax_magnitude, max_confidence
)
from bpmr.models import ReliabilityGate, CalibratedResidualReliabilityGate
from bpmr.train import predict_gate, predict_v5_gate
from bpmr.metrics import error_count, wilson_interval
from bpmr.soft_detector import aligned_target_bits
from bpmr.utils import ensure_dir

N_PERBIT_FEATURES = 14


def load_v4(path, device):
    ck = torch.load(path, map_location=device)
    m = ReliabilityGate(ck["input_dim"], ck["hidden_dim"])
    m.load_state_dict(ck["state_dict"])
    return m


def load_v5(path, device):
    ck = torch.load(path, map_location=device)
    m = CalibratedResidualReliabilityGate(
        ck["input_dim"], ck["hidden_dim"],
        resid_scale=ck["resid_scale"], use_calibration=ck["use_calibration"]
    )
    m.load_state_dict(ck["state_dict"])
    return m


def main():
    cfg = load_config("config.json")
    csv_dir = ensure_dir("results/csv")
    ckpt = Path("results/checkpoints")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx_r = cfg["gate_context_radius"]

    bank = joblib.load(ckpt / "diversified_detector_bank.joblib")
    static = joblib.load(ckpt / "static_weighted.joblib")
    lsvm = joblib.load(ckpt / "lsvm.joblib")
    logf = joblib.load(ckpt / "logistic_fusion.joblib")
    mlp = joblib.load(ckpt / "mlp_modifier.joblib")
    mlp_ctx = joblib.load(ckpt / "mlp_modifier_context.joblib")
    v4 = load_v4(ckpt / "gate_v4.pt", device)
    v5 = load_v5(ckpt / "gate_v5.pt", device)

    eq = np.load("results/csv/equalizer_weights.npy")
    r = bank.common_radius
    rows, gate_rows, source_rows = [], [], []

    conditions = [
        (snr, tmr, jit)
        for snr in cfg["test_snrs_db"]
        for tmr in cfg["tmr_levels_pct"]
        for jit in cfg["media_jitter_levels_pct"]
    ]

    for cidx, (snr, tmr, jit) in enumerate(conditions):
        bits, _, equalized, _, _ = simulate_condition(
            cfg, n_bits=cfg["n_bits_test"], snr_db=snr,
            tmr_pct=tmr, jitter_pct=jit,
            seed=cfg["seed"] + 1000 + cidx,
            equalizer_weights=eq
        )
        sources = bank.transform(equalized)

        for track in sorted(sources):
            L = sources[track]
            y = aligned_target_bits(bits, track, r)[:len(L)]
            X_perbit = reliability_disagreement_features(L)
            Xc, Lc = v5_gate_features(L, radius=ctx_r)
            yc = y[ctx_r:-ctx_r] if ctx_r > 0 else y

            gfused, alpha, resid = predict_v5_gate(v5, Xc, Lc, device=device)
            v4fused, _ = predict_gate(v4, X_perbit, L, device=device)

            # (score, aligned truth) pairs -- context methods lose ctx_r
            # bits at each segment edge; BER is computed on aligned truth.
            scores = {
                "Upper-ITI source": (L[:, 0], y),
                "Along-ISI source": (L[:, 1], y),
                "Lower-ITI source": (L[:, 2], y),
                "Equal SIA": (equal_sum(L), y),
                "Static weighted": (static.decision_function(L), y),
                "Magnitude weighted": (magnitude_weighted(L), y),
                "Softmax magnitude": (softmax_magnitude(L, beta=1.0), y),
                "Max confidence": (max_confidence(L), y),
                "LSVM": (lsvm.decision_function(X_perbit), y),
                "Logistic fusion": (logf.decision_function(X_perbit), y),
                "MLP modifier": (mlp.decision_function(X_perbit), y),
                "MLP modifier (context)": (mlp_ctx.decision_function(Xc), yc),
                "Reliability gate (v4)": (v4fused, y),
                "Proposed CRR gate": (gfused, yc),
            }

            for method, (score, yy) in scores.items():
                e = error_count(yy, score)
                lo, hi = wilson_interval(e, len(yy))
                rows.append({
                    "snr_db": snr, "tmr_pct": tmr, "jitter_pct": jit,
                    "track": track, "method": method,
                    "n_bits": len(yy), "errors": e, "ber": e / len(yy),
                    "ber_ci_low": lo, "ber_ci_high": hi
                })

            # Source disagreement diagnostics
            signs = np.sign(L)
            agree_all = ((signs[:, 0] == signs[:, 1]) & (signs[:, 1] == signs[:, 2]))
            source_rows.append(pd.DataFrame({
                "snr_db": snr, "tmr_pct": tmr, "jitter_pct": jit, "track": track,
                "agree_all": agree_all.astype(int),
                "std_llr": L.std(axis=1),
                "absdiff_12": np.abs(L[:, 0] - L[:, 1]),
                "absdiff_13": np.abs(L[:, 0] - L[:, 2]),
                "absdiff_23": np.abs(L[:, 1] - L[:, 2]),
            }))

            eq_sia = equal_sum(Lc)
            agree_c = agree_all[ctx_r:-ctx_r] if ctx_r > 0 else agree_all
            conv_part = gfused - resid
            gate_rows.append(pd.DataFrame({
                "snr_db": snr, "tmr_pct": tmr, "jitter_pct": jit, "track": track,
                "alpha1": alpha[:, 0], "alpha2": alpha[:, 1], "alpha3": alpha[:, 2],
                "residual": resid,
                "resid_flips_sign": (np.sign(conv_part) != np.sign(gfused)).astype(int),
                "y": yc,
                "baseline_correct": (np.where(eq_sia >= 0, 1.0, -1.0) == yc).astype(int),
                "source_agree_all": agree_c.astype(int)
            }))

    pd.DataFrame(rows).to_csv(csv_dir / "ber_all_conditions.csv", index=False)
    pd.concat(gate_rows, ignore_index=True).to_pickle(
        csv_dir / "gate_weights_all_conditions.pkl")
    pd.concat(source_rows, ignore_index=True).to_pickle(
        csv_dir / "source_disagreement.pkl")
    print("Saved all v5 experiment results.")


if __name__ == "__main__":
    main()
