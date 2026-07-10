from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def _temporal_patch(signal: np.ndarray, radius: int) -> np.ndarray:
    n = len(signal)
    if n <= 2 * radius:
        raise ValueError("Signal too short for requested radius")
    return np.column_stack(
        [signal[radius+s:n-radius+s] for s in range(-radius, radius+1)]
    )

def _center_aligned(signal: np.ndarray, radius: int) -> np.ndarray:
    return signal[radius:-radius] if radius > 0 else signal

def _common_trim(arr: np.ndarray, from_radius: int, to_radius: int) -> np.ndarray:
    """
    Trim an array already aligned at `from_radius` so it matches a larger
    common radius `to_radius`.
    """
    extra = to_radius - from_radius
    if extra < 0:
        raise ValueError("to_radius must be >= from_radius")
    if extra == 0:
        return arr
    return arr[extra:-extra]

def _diversified_views(
    equalized: np.ndarray,
    target: int,
    iti_radius: int,
    isi_radius: int
) -> tuple[dict[str, np.ndarray], int]:
    """
    Build three physically diversified local views that all estimate x[target,k].

    1) upper_iti:
       upper-neighbor temporal context + target-center sample.
       Emphasizes upper-side ITI.

    2) along_isi:
       longer target-track temporal context only.
       Emphasizes along-track ISI.

    3) lower_iti:
       target-center sample + lower-neighbor temporal context.
       Emphasizes lower-side ITI.

    No view is a strict superset of another.
    """
    if target <= 0 or target >= equalized.shape[0] - 1:
        raise ValueError("Target must be an interior track")

    common_r = max(iti_radius, isi_radius)

    # Upper ITI view
    up_patch = _temporal_patch(equalized[target - 1], iti_radius)
    tgt_center_iti = _center_aligned(equalized[target], iti_radius)[:, None]
    upper = np.concatenate([up_patch, tgt_center_iti], axis=1)
    upper = _common_trim(upper, iti_radius, common_r)

    # Along-track ISI view
    along = _temporal_patch(equalized[target], isi_radius)
    along = _common_trim(along, isi_radius, common_r)

    # Lower ITI view
    tgt_center_iti2 = _center_aligned(equalized[target], iti_radius)[:, None]
    lo_patch = _temporal_patch(equalized[target + 1], iti_radius)
    lower = np.concatenate([tgt_center_iti2, lo_patch], axis=1)
    lower = _common_trim(lower, iti_radius, common_r)

    n = min(len(upper), len(along), len(lower))
    views = {
        "upper_iti": upper[:n],
        "along_isi": along[:n],
        "lower_iti": lower[:n],
    }
    return views, common_r

@dataclass
class DiversifiedSameTargetSoftDetectorBank:
    """
    Three calibrated same-target soft detectors with physically distinct views.

    Each source predicts the same bit x[target,k], but the feature views emphasize:
      - upper-side inter-track interference,
      - along-track inter-symbol interference,
      - lower-side inter-track interference.

    Logistic decision functions are used as LLR-like scores.
    """
    iti_radius: int = 1
    isi_radius: int = 2
    C: float = 10.0
    seed: int = 42

    def __post_init__(self):
        self.models: Dict[Tuple[int, str], object] = {}
        self.common_radius = max(self.iti_radius, self.isi_radius)

    def fit(
        self,
        equalized_list: list[np.ndarray],
        bits_list: list[np.ndarray]
    ) -> "DiversifiedSameTargetSoftDetectorBank":
        if len(equalized_list) != len(bits_list):
            raise ValueError("equalized_list and bits_list must have same length")

        n_tracks = equalized_list[0].shape[0]
        names = ("upper_iti", "along_isi", "lower_iti")

        for target in range(1, n_tracks - 1):
            X_by_view = {name: [] for name in names}
            y_all = []

            for eq, bits in zip(equalized_list, bits_list):
                views, r = _diversified_views(
                    eq, target, self.iti_radius, self.isi_radius
                )
                y = bits[target, r:-r] if r > 0 else bits[target]
                n = min(len(y), *(len(views[name]) for name in names))
                y_all.append(y[:n])
                for name in names:
                    X_by_view[name].append(views[name][:n])

            ycat = np.concatenate(y_all)
            ybin = (ycat > 0).astype(int)

            for name in names:
                Xcat = np.concatenate(X_by_view[name], axis=0)
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=self.C,
                        max_iter=5000,
                        random_state=self.seed,
                        solver="lbfgs"
                    )
                )
                model.fit(Xcat, ybin)
                self.models[(target, name)] = model

        return self

    def transform(self, equalized: np.ndarray) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        names = ("upper_iti", "along_isi", "lower_iti")

        for target in range(1, equalized.shape[0] - 1):
            views, _ = _diversified_views(
                equalized, target, self.iti_radius, self.isi_radius
            )
            scores = [
                np.asarray(
                    self.models[(target, name)].decision_function(views[name]),
                    dtype=float
                )
                for name in names
            ]
            n = min(map(len, scores))
            out[target] = np.column_stack([s[:n] for s in scores])

        return out

def aligned_target_bits(bits: np.ndarray, target: int, radius: int) -> np.ndarray:
    return bits[target, radius:-radius] if radius > 0 else bits[target]

def hard_decision(llr: np.ndarray) -> np.ndarray:
    return np.where(llr >= 0.0, 1.0, -1.0)
