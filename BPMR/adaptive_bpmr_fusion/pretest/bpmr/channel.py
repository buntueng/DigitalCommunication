\
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.signal import convolve2d

C_PW50 = 1.0 / 2.3548

@dataclass
class BPMRChannelConfig:
    pw_x_nm: float = 19.4
    pw_z_nm: float = 24.8
    bit_period_nm: float = 18.0
    track_pitch_nm: float = 18.0
    half_span_x: int = 1
    half_span_z: int = 1
    amplitude: float = 1.0

def gaussian_pulse(z_nm: np.ndarray, x_nm: np.ndarray, pw_z_nm: float, pw_x_nm: float,
                   delta_z_nm: np.ndarray | float = 0.0,
                   delta_x_nm: np.ndarray | float = 0.0,
                   tmr_offset_nm: float = 0.0,
                   amplitude: float = 1.0) -> np.ndarray:
    return amplitude * np.exp(
        -0.5 / (C_PW50 ** 2) * (
            ((x_nm + delta_x_nm) / pw_x_nm) ** 2 +
            ((z_nm + delta_z_nm + tmr_offset_nm) / pw_z_nm) ** 2
        )
    )

def channel_kernel(cfg: BPMRChannelConfig, tmr_pct: float = 0.0,
                   head_offset_frac: float = 0.0) -> np.ndarray:
    xs = np.arange(-cfg.half_span_x, cfg.half_span_x + 1) * cfg.bit_period_nm
    zs = np.arange(-cfg.half_span_z, cfg.half_span_z + 1) * cfg.track_pitch_nm
    X, Z = np.meshgrid(xs, zs)
    tmr_nm = (tmr_pct / 100.0 + head_offset_frac) * cfg.track_pitch_nm
    h = gaussian_pulse(Z, X, cfg.pw_z_nm, cfg.pw_x_nm,
                       tmr_offset_nm=tmr_nm, amplitude=cfg.amplitude)
    return h / np.max(h)

def generate_bits(n_tracks: int, n_bits: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=(n_tracks, n_bits))

def apply_position_jitter(bits: np.ndarray, cfg: BPMRChannelConfig, jitter_pct: float,
                          rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    # Transparent independent implementation: per-island Gaussian position jitter.
    if jitter_pct <= 0:
        return np.zeros_like(bits), np.zeros_like(bits)
    sx = jitter_pct / 100.0 * cfg.bit_period_nm
    sz = jitter_pct / 100.0 * cfg.track_pitch_nm
    dx = rng.normal(0.0, sx, size=bits.shape)
    dz = rng.normal(0.0, sz, size=bits.shape)
    return dx, dz

def simulate_readback(bits: np.ndarray, cfg: BPMRChannelConfig, snr_db: float,
                      tmr_pct: float = 0.0,
                      head_offsets_frac: list[float] | tuple[float, ...] | None = None,
                      media_jitter_pct: float = 0.0,
                      rng: np.random.Generator | None = None) -> tuple[np.ndarray, dict]:
    """
    Simulate four read heads from a 2D BPMR array.

    Assumption disclosed:
    - Position jitter is implemented as a first-order local amplitude perturbation
      of each written island, followed by 2D convolution. This is a transparent
      independent approximation because the anchor paper does not fully specify
      its jitter generator.
    """
    if rng is None:
        rng = np.random.default_rng(42)
    n_tracks, n_bits = bits.shape
    if head_offsets_frac is None:
        head_offsets_frac = [0.0] * n_tracks
    if len(head_offsets_frac) != n_tracks:
        raise ValueError("head_offsets_frac must match number of tracks")

    dx, dz = apply_position_jitter(bits, cfg, media_jitter_pct, rng)
    perturbed = bits.copy()
    if media_jitter_pct > 0:
        local_gain = np.exp(
            -0.5 / (C_PW50 ** 2) * (
                (dx / cfg.pw_x_nm) ** 2 + (dz / cfg.pw_z_nm) ** 2
            )
        )
        perturbed = perturbed * local_gain

    readback = np.empty_like(bits, dtype=np.float64)
    kernels = []
    for h in range(n_tracks):
        ker = channel_kernel(cfg, tmr_pct=tmr_pct, head_offset_frac=head_offsets_frac[h])
        full = convolve2d(perturbed, ker, mode="same", boundary="symm")
        readback[h] = full[h]
        kernels.append(ker)

    sigma2 = 10.0 ** (-snr_db / 10.0)
    noise = rng.normal(0.0, np.sqrt(sigma2), size=readback.shape)
    noisy = readback + noise
    meta = {
        "snr_db": float(snr_db),
        "sigma2": float(sigma2),
        "tmr_pct": float(tmr_pct),
        "media_jitter_pct": float(media_jitter_pct),
        "kernels": np.stack(kernels),
    }
    return noisy, meta
