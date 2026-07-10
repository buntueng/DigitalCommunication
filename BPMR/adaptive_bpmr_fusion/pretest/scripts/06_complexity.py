from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import gc
import os
import time
import joblib
import numpy as np
import pandas as pd
import torch

from bpmr.config import load_config
from bpmr.features import reliability_disagreement_features, v5_gate_features
from bpmr.models import ReliabilityGate, CalibratedResidualReliabilityGate
from bpmr.train import predict_gate, predict_v5_gate


def count_torch_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sklearn_param_count(wrapper):
    model = wrapper.model
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    total = 0
    if hasattr(est, "coef_"):
        total += est.coef_.size
    if hasattr(est, "intercept_"):
        total += np.asarray(est.intercept_).size
    if hasattr(est, "coefs_"):
        total += sum(c.size for c in est.coefs_)
        total += sum(b.size for b in est.intercepts_)
    return int(total)


def sklearn_expected_features(wrapper):
    """Return the feature count stored by a fitted sklearn pipeline/model."""
    model = wrapper.model
    n = getattr(model, "n_features_in_", None)
    if n is not None:
        return int(n)
    if hasattr(model, "steps"):
        for _, step in model.steps:
            n = getattr(step, "n_features_in_", None)
            if n is not None:
                return int(n)
    return None


def sync_if_cuda(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def benchmark_repeated(fn, X, n_total, chunk_size, device=None):
    """
    Benchmark exactly n_total predictions while keeping peak memory bounded.

    X contains at most chunk_size rows. The same synthetic benchmark block is
    reused when n_total > len(X); this is appropriate for inference-throughput
    measurement and avoids materializing a 1M x 32 float64 matrix.
    """
    done = 0
    sync_if_cuda(device)
    t0 = time.perf_counter()
    while done < n_total:
        m = min(chunk_size, n_total - done)
        fn(X[:m])
        done += m
    sync_if_cuda(device)
    return time.perf_counter() - t0


def benchmark_gate_repeated(fn, X, L, n_total, chunk_size, device):
    done = 0
    sync_if_cuda(device)
    t0 = time.perf_counter()
    while done < n_total:
        m = min(chunk_size, n_total - done)
        fn(X[:m], L[:m])
        done += m
    sync_if_cuda(device)
    return time.perf_counter() - t0


def main():
    cfg = load_config("config.json")
    rng = np.random.default_rng(0)

    # Default still reports measured time for exactly 1,000,000 predictions,
    # but only one bounded block is resident in memory at a time.
    n_total = int(os.getenv("BPMR_COMPLEXITY_N", "1000000"))
    chunk_size = int(os.getenv("BPMR_COMPLEXITY_CHUNK", "100000"))
    if n_total <= 0 or chunk_size <= 0:
        raise ValueError("BPMR_COMPLEXITY_N and BPMR_COMPLEXITY_CHUNK must be positive")
    chunk_size = min(chunk_size, n_total)

    ctx_r = cfg["gate_context_radius"]

    # float32 substantially reduces memory and is sufficient for throughput
    # measurement. Add 2*radius rows so context features yield chunk_size rows.
    L = rng.normal(size=(chunk_size + 2 * ctx_r, 3)).astype(np.float32)
    X_perbit = reliability_disagreement_features(L)[ctx_r:-ctx_r].astype(
        np.float32, copy=False
    )
    Xc, Lc = v5_gate_features(L, radius=ctx_r)
    Xc = Xc.astype(np.float32, copy=False)
    Lc = Lc.astype(np.float32, copy=False)

    if len(X_perbit) != chunk_size or len(Xc) != chunk_size or len(Lc) != chunk_size:
        raise RuntimeError(
            f"Unexpected benchmark alignment: perbit={len(X_perbit)}, "
            f"context={len(Xc)}, llr={len(Lc)}, expected={chunk_size}"
        )

    rows = []
    classical = [
        ("LSVM", "results/checkpoints/lsvm.joblib", X_perbit),
        ("Logistic fusion", "results/checkpoints/logistic_fusion.joblib", X_perbit),
        ("MLP modifier", "results/checkpoints/mlp_modifier.joblib", X_perbit),
        ("MLP modifier (context)", "results/checkpoints/mlp_modifier_context.joblib", Xc),
    ]

    for name, path, X in classical:
        model = joblib.load(path)
        expected = sklearn_expected_features(model)
        if expected is not None and expected != X.shape[1]:
            raise RuntimeError(
                f"Checkpoint/feature mismatch for {name}: checkpoint expects "
                f"{expected} features but complexity script provides {X.shape[1]}. "
                "This usually means results/checkpoints contains a model from "
                "an older project version. Delete the stale checkpoint(s) and "
                "rerun scripts/02_make_training_data.py and scripts/03_train_models.py."
            )

        dt = benchmark_repeated(
            model.decision_function, X, n_total=n_total, chunk_size=chunk_size
        )
        rows.append({
            "method": name,
            "parameters": sklearn_param_count(model),
            "seconds_per_1M": dt * (1_000_000 / n_total),
            "n_features": X.shape[1],
        })
        del model
        gc.collect()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    ck4 = torch.load("results/checkpoints/gate_v4.pt", map_location=device)
    v4 = ReliabilityGate(ck4["input_dim"], ck4["hidden_dim"])
    v4.load_state_dict(ck4["state_dict"])
    if int(ck4["input_dim"]) != X_perbit.shape[1]:
        raise RuntimeError(
            f"gate_v4.pt expects {ck4['input_dim']} features, but the current "
            f"per-bit representation has {X_perbit.shape[1]}. Retrain v4 checkpoint."
        )
    dt = benchmark_gate_repeated(
        lambda x, l: predict_gate(v4, x, l, device=device),
        X_perbit, Lc, n_total, chunk_size, device
    )
    rows.append({
        "method": "Reliability gate (v4)",
        "parameters": count_torch_params(v4),
        "seconds_per_1M": dt * (1_000_000 / n_total),
        "n_features": X_perbit.shape[1],
    })
    del v4, ck4
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    ck5 = torch.load("results/checkpoints/gate_v5.pt", map_location=device)
    v5 = CalibratedResidualReliabilityGate(
        ck5["input_dim"], ck5["hidden_dim"],
        resid_scale=ck5["resid_scale"],
        use_calibration=ck5["use_calibration"],
    )
    v5.load_state_dict(ck5["state_dict"])
    if int(ck5["input_dim"]) != Xc.shape[1]:
        raise RuntimeError(
            f"gate_v5.pt expects {ck5['input_dim']} features, but the current "
            f"context representation has {Xc.shape[1]}. Retrain v5 checkpoint."
        )
    dt = benchmark_gate_repeated(
        lambda x, l: predict_v5_gate(v5, x, l, device=device),
        Xc, Lc, n_total, chunk_size, device
    )
    rows.append({
        "method": "Proposed CRR gate",
        "parameters": count_torch_params(v5),
        "seconds_per_1M": dt * (1_000_000 / n_total),
        "n_features": Xc.shape[1],
    })

    out = pd.DataFrame(rows)
    Path("results/csv").mkdir(parents=True, exist_ok=True)
    out.to_csv("results/csv/complexity.csv", index=False)
    print(out.to_string(index=False))
    print("Saved complexity.csv")


if __name__ == "__main__":
    main()
