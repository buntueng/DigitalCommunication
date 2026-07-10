from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from bpmr.config import load_config
from bpmr.pipeline import simulate_condition
from bpmr.features import reliability_disagreement_features, v5_gate_features
from bpmr.soft_detector import (
    DiversifiedSameTargetSoftDetectorBank,
    aligned_target_bits
)


def main():
    cfg = load_config("config.json")
    out_dir = Path("results/csv")
    ckpt_dir = Path("results/checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Fit a common equalizer at a moderate reference condition.
    bits0, _, eq0, eqw, _ = simulate_condition(
        cfg, n_bits=cfg["n_bits_detector_fit"], snr_db=10,
        tmr_pct=0, jitter_pct=0, seed=cfg["seed"]
    )
    np.save(out_dir / "equalizer_weights.npy", eqw)

    # Fit diversified same-target soft detectors across SNR/TMR conditions.
    fit_eqs, fit_bits = [], []
    combos = [
        (snr, tmr)
        for snr in cfg["training_snrs_db"]
        for tmr in cfg["training_tmrs_pct"]
    ]
    per_fit = max(5000, cfg["n_bits_detector_fit"] // len(combos))

    for i, (snr, tmr) in enumerate(combos):
        bits, _, equalized, _, _ = simulate_condition(
            cfg, n_bits=per_fit, snr_db=snr, tmr_pct=tmr,
            jitter_pct=0, seed=cfg["seed"] + 100 + i,
            equalizer_weights=eqw
        )
        fit_eqs.append(equalized)
        fit_bits.append(bits)

    bank = DiversifiedSameTargetSoftDetectorBank(
        iti_radius=cfg["iti_temporal_radius"],
        isi_radius=cfg["isi_temporal_radius"],
        C=cfg["detector_logistic_C"],
        seed=cfg["seed"]
    ).fit(fit_eqs, fit_bits)
    joblib.dump(bank, ckpt_dir / "diversified_detector_bank.joblib")

    # --------------------------------------------------------------
    # v5: fusion training data across SNR, TMR *and media-jitter*
    # diversity (v4 trained only at jitter = 0 but tested at 5%).
    # Context features are built per contiguous segment so windows
    # never cross track or simulation-block boundaries.
    # --------------------------------------------------------------
    ctx_r = cfg["gate_context_radius"]
    r = bank.common_radius

    train_combos = [
        (snr, tmr, jit)
        for snr in cfg["training_snrs_db"]
        for tmr in cfg["training_tmrs_pct"]
        for jit in cfg["training_jitters_pct"]
    ]
    per_combo = max(6000, cfg["n_bits_train"] // len(train_combos))

    chunks = []
    for i, (snr, tmr, jit) in enumerate(train_combos):
        bits, _, equalized, _, _ = simulate_condition(
            cfg, n_bits=per_combo, snr_db=snr, tmr_pct=tmr,
            jitter_pct=jit, seed=cfg["seed"] + 500 + i,
            equalizer_weights=eqw
        )
        sources = bank.transform(equalized)

        for track in sorted(sources):
            L = sources[track]
            y = aligned_target_bits(bits, track, r)[:len(L)]

            # v5 context features (aligned to L[ctx_r:-ctx_r])
            Xc, Lc = v5_gate_features(L, radius=ctx_r)
            yc = y[ctx_r:-ctx_r] if ctx_r > 0 else y
            n = min(len(Xc), len(yc))

            cols = [f"f{j}" for j in range(Xc.shape[1])]
            df = pd.DataFrame(Xc[:n], columns=cols)
            df["L1"], df["L2"], df["L3"] = Lc[:n, 0], Lc[:n, 1], Lc[:n, 2]
            df["y"] = yc[:n]
            df["track"] = track
            df["snr_db"] = snr
            df["tmr_pct"] = tmr
            df["jitter_pct"] = jit
            chunks.append(df)

    out = pd.concat(chunks, ignore_index=True)
    out.to_pickle(out_dir / "training_samples.pkl")
    print("Training samples:", out.shape)
    print("Feature count:", len([c for c in out.columns if c.startswith('f')]))
    print("Saved diversified detector bank and v5 training samples.")


if __name__ == "__main__":
    main()
