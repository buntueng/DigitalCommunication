\
from __future__ import annotations
import numpy as np
from scipy.signal import convolve2d

def design_2d_mmse_equalizer(train_bits: np.ndarray, readback: np.ndarray,
                             eq_half_x: int = 1, eq_half_z: int = 1,
                             ridge: float = 1e-3) -> np.ndarray:
    """
    Learn one shared 2D linear equalizer by ridge/MMSE regression.

    This is an explicit independent reconstruction. The anchor paper refers to
    pre-designed 2D equalizers but does not publish all coefficients.
    """
    n_tracks, n_bits = readback.shape
    feats, targets = [], []
    for z in range(eq_half_z, n_tracks - eq_half_z):
        for k in range(eq_half_x, n_bits - eq_half_x):
            patch = readback[z-eq_half_z:z+eq_half_z+1, k-eq_half_x:k+eq_half_x+1]
            feats.append(patch.ravel())
            targets.append(train_bits[z, k])
    X = np.asarray(feats)
    y = np.asarray(targets)
    A = X.T @ X + ridge * np.eye(X.shape[1])
    w = np.linalg.solve(A, X.T @ y)
    return w.reshape(2*eq_half_z+1, 2*eq_half_x+1)

def apply_2d_equalizer(readback: np.ndarray, weights: np.ndarray) -> np.ndarray:
    out = convolve2d(readback, np.flip(weights), mode="same", boundary="symm")
    return out
