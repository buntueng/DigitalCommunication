from __future__ import annotations
import numpy as np
from .channel import BPMRChannelConfig, generate_bits, simulate_readback
from .equalizer import design_2d_mmse_equalizer, apply_2d_equalizer

def build_channel_cfg(cfg: dict) -> BPMRChannelConfig:
    return BPMRChannelConfig(
        pw_x_nm=cfg["pw_x_nm"],
        pw_z_nm=cfg["pw_z_nm"],
        bit_period_nm=cfg["bit_period_nm"],
        track_pitch_nm=cfg["track_pitch_nm"],
        half_span_x=cfg["channel_half_span_x"],
        half_span_z=cfg["channel_half_span_z"],
    )

def simulate_condition(cfg: dict, n_bits: int, snr_db: float, tmr_pct: float,
                       jitter_pct: float, seed: int,
                       equalizer_weights: np.ndarray | None = None):
    rng = np.random.default_rng(seed)
    ch_cfg = build_channel_cfg(cfg)
    bits = generate_bits(cfg["n_tracks"], n_bits, rng)
    readback, meta = simulate_readback(
        bits, ch_cfg, snr_db=snr_db, tmr_pct=tmr_pct,
        head_offsets_frac=cfg["head_offsets_frac_track_pitch"],
        media_jitter_pct=jitter_pct, rng=rng
    )
    if equalizer_weights is None:
        eq = design_2d_mmse_equalizer(bits, readback)
    else:
        eq = equalizer_weights
    equalized = apply_2d_equalizer(readback, eq)
    return bits, readback, equalized, eq, meta
