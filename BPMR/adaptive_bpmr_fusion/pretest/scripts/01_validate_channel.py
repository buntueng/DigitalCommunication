from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import matplotlib.pyplot as plt
from bpmr.pipeline import simulate_condition
from bpmr.config import load_config
from bpmr.utils import ensure_dir, set_seed

def main():
    cfg = load_config("config.json")
    set_seed(cfg["seed"])
    out_fig = ensure_dir("results/figures")
    out_csv = ensure_dir("results/csv")

    bits, readback, equalized, eq, meta = simulate_condition(
        cfg, n_bits=4000, snr_db=10, tmr_pct=0, jitter_pct=0, seed=cfg["seed"]
    )
    pd.DataFrame(eq).to_csv(out_csv / "equalizer_weights.csv", index=False)

    plt.figure(figsize=(8,4))
    plt.imshow(meta["kernels"][1], aspect="auto")
    plt.colorbar(label="Normalized amplitude")
    plt.title("2D Gaussian BPMR channel kernel")
    plt.xlabel("Along-track tap"); plt.ylabel("Cross-track tap")
    plt.tight_layout()
    plt.savefig(out_fig/"fig_channel_kernel.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10,4))
    n=250
    plt.plot(readback[1,:n], label="Readback")
    plt.plot(equalized[1,:n], label="Equalized", alpha=0.8)
    plt.legend(); plt.xlabel("Bit index"); plt.ylabel("Amplitude")
    plt.title("Readback and equalized signal")
    plt.tight_layout()
    plt.savefig(out_fig/"fig_readback_equalized.png", dpi=300)
    plt.close()
    print("Saved channel validation outputs.")

if __name__ == "__main__":
    main()
