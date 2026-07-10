\
from __future__ import annotations
import numpy as np

def hard_bits(score: np.ndarray) -> np.ndarray:
    return np.where(score >= 0.0, 1.0, -1.0)

def ber(y_true: np.ndarray, score: np.ndarray) -> float:
    return float(np.mean(hard_bits(score) != y_true))

def error_count(y_true: np.ndarray, score: np.ndarray) -> int:
    return int(np.sum(hard_bits(score) != y_true))

def wilson_interval(errors: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = errors / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z * np.sqrt((p*(1-p)/n) + z*z/(4*n*n)) / den
    return max(0.0, center-half), min(1.0, center+half)
