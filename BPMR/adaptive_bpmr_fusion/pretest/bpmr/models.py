from __future__ import annotations
import torch
from torch import nn


class ReliabilityGate(nn.Module):
    """Version-4 gate kept for backward compatibility and ablation."""

    def __init__(self, input_dim: int, hidden_dim: int = 24, n_sources: int = 3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_sources),
        )

    def forward(self, features: torch.Tensor, llrs: torch.Tensor):
        alpha = torch.softmax(self.gate(features), dim=1)
        fused = torch.sum(alpha * llrs, dim=1)
        return fused, alpha


class CalibratedResidualReliabilityGate(nn.Module):
    """
    Version-5 proposed model.

    L_fused = sum_m alpha_m (a_m L_m + b_m) + gamma * tanh(g(features))

    Components (each individually ablatable):
      1. Per-source affine calibration (a_m > 0, b_m): corrects scale/offset
         miscalibration of the logistic soft detectors. a_m > 0 preserves
         each source's decision direction.
      2. Reliability gate alpha (softmax, sum to 1): interpretable per-bit
         convex source weighting -- the core contribution retained from v4.
      3. Bounded residual correction r = gamma * tanh(.): a small, magnitude-
         limited term that can override the convex combination only when the
         shared trunk detects that all sources are jointly unreliable
         (e.g. unanimous-but-wrong events, which convex fusion cannot fix).

    Setting use_calibration=False and resid_scale=0 recovers the v4 gate.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 24, n_sources: int = 3,
                 resid_scale: float = 4.0, use_calibration: bool = True):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.gate_head = nn.Linear(hidden_dim, n_sources)
        self.resid_head = nn.Linear(hidden_dim, 1)
        # Input standardization statistics (set from training data by
        # train_v5_gate; stored as buffers so they travel with checkpoints).
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))
        self.resid_scale = float(resid_scale)
        self.use_calibration = bool(use_calibration)
        if self.use_calibration:
            self.log_a = nn.Parameter(torch.zeros(n_sources))
            self.b = nn.Parameter(torch.zeros(n_sources))
        else:
            self.register_buffer("log_a", torch.zeros(n_sources))
            self.register_buffer("b", torch.zeros(n_sources))

    def set_input_stats(self, mean, std) -> None:
        with torch.no_grad():
            self.feat_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
            self.feat_std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def forward(self, features: torch.Tensor, llrs: torch.Tensor):
        features = (features - self.feat_mean) / self.feat_std
        h = self.trunk(features)
        alpha = torch.softmax(self.gate_head(h), dim=1)
        calibrated = torch.exp(self.log_a) * llrs + self.b
        fused_convex = torch.sum(alpha * calibrated, dim=1)
        if self.resid_scale > 0:
            resid = self.resid_scale * torch.tanh(self.resid_head(h)).squeeze(1)
        else:
            resid = torch.zeros_like(fused_convex)
        return fused_convex + resid, alpha, resid
