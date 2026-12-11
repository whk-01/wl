"""Pose-conditioned future-frame prediction for DARES.

The predictor receives the current RGB frame and one 6-DoF camera motion for
each requested future step.  A shared image encoder produces the appearance
feature and a FiLM block injects the motion embedding before decoding each
future frame.  This keeps the memory cost independent of the number of
future steps apart from the output tensor.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PoseConditionedVideoPredictor(nn.Module):
    """Predict ``F`` future RGB frames from one RGB frame and ``F`` poses."""

    def __init__(self, pose_dim: int = 6, base_channels: int = 64):
        super().__init__()
        channels = base_channels * 4
        self.encoder = nn.Sequential(
            _ConvBlock(3, base_channels),
            _ConvBlock(base_channels, base_channels * 2),
            _ConvBlock(base_channels * 2, channels),
        )
        self.pose_mlp = nn.Sequential(
            nn.Linear(pose_dim, channels),
            nn.SiLU(inplace=True),
            nn.Linear(channels, channels * 2),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(channels, base_channels * 2, 4, stride=2, padding=1),
            nn.GroupNorm(8, base_channels * 2),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(base_channels * 2, base_channels, 4, stride=2, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(base_channels, 3, 4, stride=2, padding=1),
        )
        self.pose_dim = pose_dim

    def forward(self, current: torch.Tensor, poses: torch.Tensor) -> torch.Tensor:
        if current.ndim != 4 or current.shape[1] != 3:
            raise ValueError("current must have shape (B, 3, H, W)")
        if poses.ndim != 3 or poses.shape[2] != self.pose_dim:
            raise ValueError("poses must have shape (B, future_steps, 6)")

        feature = self.encoder(current)
        batch, steps = poses.shape[:2]
        feature = feature[:, None].expand(batch, steps, *feature.shape[1:])
        gamma, beta = self.pose_mlp(poses).chunk(2, dim=-1)
        feature = feature * (1.0 + 0.1 * torch.tanh(gamma[..., None, None]))
        feature = feature + 0.1 * torch.tanh(beta[..., None, None])
        prediction = self.decoder(feature.reshape(batch * steps, *feature.shape[2:]))
        prediction = F.interpolate(
            prediction, size=current.shape[-2:], mode="bilinear", align_corners=False
        )
        residual = 0.25 * torch.tanh(prediction)
        base = current[:, None].expand(batch, steps, *current.shape[1:])
        return (base + residual.view(batch, steps, 3, *current.shape[-2:])).clamp(0.0, 1.0)

