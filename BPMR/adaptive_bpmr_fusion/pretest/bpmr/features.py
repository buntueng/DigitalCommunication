from __future__ import annotations
import numpy as np

def trim_edges(x: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return x
    return x[radius:-radius]

def basic_gate_features(llrs: np.ndarray) -> np.ndarray:
    return np.concatenate([llrs, np.abs(llrs)], axis=1)

def reliability_disagreement_features(llrs: np.ndarray) -> np.ndarray:
    """
    Features designed to expose both confidence and source disagreement.

    Input:
      [L1, L2, L3]

    Output:
      raw LLRs,
      magnitudes,
      pairwise signed differences,
      pairwise absolute differences,
      mean and standard deviation across sources.
    """
    if llrs.shape[1] != 3:
        raise ValueError("Expected exactly three LLR sources")
    L1, L2, L3 = llrs[:, 0], llrs[:, 1], llrs[:, 2]
    raw = llrs
    mag = np.abs(llrs)
    signed_diff = np.column_stack([L1-L2, L1-L3, L2-L3])
    abs_diff = np.abs(signed_diff)
    stats = np.column_stack([llrs.mean(axis=1), llrs.std(axis=1)])
    return np.concatenate([raw, mag, signed_diff, abs_diff, stats], axis=1)

def context_gate_features(llrs: np.ndarray, radius: int = 1) -> tuple[np.ndarray, np.ndarray]:
    if radius < 1:
        return reliability_disagreement_features(llrs), llrs
    rows = []
    for shift in range(-radius, radius + 1):
        rows.append(llrs[radius + shift: len(llrs) - radius + shift])
    raw = np.concatenate(rows, axis=1)
    feats = np.concatenate([raw, np.abs(raw)], axis=1)
    current = llrs[radius:-radius]
    return feats, current


def context_llrs(llrs: np.ndarray, radius: int = 1) -> np.ndarray:
    """
    Stack the LLRs of temporally neighboring bits.

    Input  : (n, 3) LLR matrix for one contiguous track segment.
    Output : (n - 2*radius, 3*(2*radius+1)) matrix aligned to
             llrs[radius:-radius].

    Rationale: in an ISI-dominated channel, detection errors are temporally
    correlated. Neighboring-bit soft values carry information about local
    channel state that per-bit features cannot expose.
    """
    n = len(llrs)
    if n <= 2 * radius:
        raise ValueError("Segment too short for requested context radius")
    cols = [llrs[radius + s: n - radius + s] for s in range(-radius, radius + 1)]
    return np.concatenate(cols, axis=1)


def v5_gate_features(llrs: np.ndarray, radius: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Version-5 gate input: per-bit reliability/disagreement descriptors of the
    current bit plus raw and magnitude context of neighboring-bit LLRs.

    Must be applied per contiguous segment (per track, per simulation block)
    so that context windows never span segment boundaries.

    Returns (features, current_llrs) both aligned to llrs[radius:-radius].
    """
    if radius < 1:
        return reliability_disagreement_features(llrs), llrs
    base = reliability_disagreement_features(llrs)[radius:-radius]
    ctx = context_llrs(llrs, radius)
    feats = np.concatenate([base, ctx, np.abs(ctx)], axis=1)
    return feats, llrs[radius:-radius]
