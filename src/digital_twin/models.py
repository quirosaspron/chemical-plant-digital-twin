"""Multi-step Conditional Quantile GRU (Seq2Seq) with non-crossing intervals & conformal calibration."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn import functional as F


class Seq2SeqQuantileGRU(nn.Module):
    """Encoder-Decoder GRU forecasting [q10, q50, q90] across a multi-step horizon.

    - Encoder ingests the past `lookback` window of all 8 process/actuator channels.
    - Decoder unrolls `horizon` steps conditioned on planned/future valve commands
      `(stripper_liquid_valve, stripper_steam_valve)`, enabling both open-loop
      forecasting (constant valves) and multi-step MPC trajectory optimization.
    - Outputs non-crossing quantiles `(q10 <= q50 <= q90)` via Softplus offsets.
    """

    def __init__(
        self,
        n_features: int = 8,
        n_actuators: int = 2,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_actuators = n_actuators
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.encoder = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.GRU(
            input_size=n_actuators + 1,  # [liquid_valve, steam_valve, horizon_step_frac]
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 3),  # [raw_lo_delta, q50, raw_hi_delta]
        )

    def forward(self, x_hist: torch.Tensor, u_future: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_hist: (B, L, n_features) scaled past measurements & commands
            u_future: (B, H, 2) scaled planned/future liquid & steam valves

        Returns:
            quantiles: (B, H, 3) ordered [q10, q50, q90] in scaled target units
        """
        batch_size, horizon, _ = u_future.shape
        _, h_enc = self.encoder(x_hist)
        h_dec_init = h_enc[-1:].contiguous()  # top encoder layer -> decoder initial state

        step_pos = torch.linspace(
            1.0 / horizon, 1.0, steps=horizon, device=u_future.device, dtype=u_future.dtype
        )
        step_feat = step_pos.view(1, horizon, 1).expand(batch_size, horizon, 1)
        dec_in = torch.cat([u_future, step_feat], dim=-1)

        dec_out, _ = self.decoder(dec_in, h_dec_init)
        raw = self.head(dec_out)  # (B, H, 3)

        q50 = raw[:, :, 1]
        lo_delta = F.softplus(raw[:, :, 0]) + 1e-4
        hi_delta = F.softplus(raw[:, :, 2]) + 1e-4
        q10 = q50 - lo_delta
        q90 = q50 + hi_delta

        return torch.stack([q10, q50, q90], dim=-1)


def pinball_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    quantiles: tuple[float, float, float] = (0.10, 0.50, 0.90),
) -> torch.Tensor:
    """Multi-horizon pinball (quantile) loss over (B, H, 3) predictions and (B, H) targets."""
    q_tensor = torch.tensor(quantiles, device=preds.device, dtype=preds.dtype).view(1, 1, -1)
    diff = targets.unsqueeze(-1) - preds
    loss = torch.maximum(q_tensor * diff, (q_tensor - 1.0) * diff)
    return loss.mean()


def compute_conformal_offsets(
    y_val_c: np.ndarray,
    q_val_c: np.ndarray,
    alpha: float = 0.20,
) -> np.ndarray:
    """Split-Conformal Quantile Regression (CQR) per-horizon calibration offsets in degC.

    Args:
        y_val_c: (N, H) true temperatures in degC
        q_val_c: (N, H, 3) predicted [q10, q50, q90] in degC
        alpha: target miscoverage rate (0.20 => 80% calibrated coverage)

    Returns:
        offsets: (H,) non-negative conformal adjustment added to [q10 - off, q90 + off]
    """
    n, horizon = y_val_c.shape
    offsets = np.zeros(horizon, dtype=np.float64)
    level = min(1.0, (1.0 - alpha) * (1.0 + 1.0 / n))
    for h in range(horizon):
        scores = np.maximum(q_val_c[:, h, 0] - y_val_c[:, h], y_val_c[:, h] - q_val_c[:, h, 2])
        offsets[h] = float(np.quantile(scores, level))
    return offsets


def fit_multistep_ridge(
    X_train: np.ndarray,
    U_train: np.ndarray,
    y_train: np.ndarray,
    alpha: float = 25.0,
) -> Ridge:
    """Multi-output linear baseline over flattened history + future valves."""
    n = X_train.shape[0]
    feats = np.hstack([X_train.reshape(n, -1), U_train.reshape(n, -1)])
    return Ridge(alpha=alpha).fit(feats, y_train)
