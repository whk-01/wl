"""Shared data, pose and loss helpers for future-frame prediction."""

from __future__ import annotations

import os
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader

import datasets
import networks


def load_state_dict(module: nn.Module, path: str) -> None:
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint {path} does not contain a state dict")
    state = {
        key[7:] if key.startswith("module.") else key: value for key, value in state.items()
    }
    module.load_state_dict(state, strict=True)


def build_pose_networks(checkpoint_dir: str, num_layers: int, device: torch.device):
    encoder = networks.ResnetEncoder(num_layers, False, num_input_images=2).to(device)
    pose = networks.PoseDecoder(
        encoder.num_ch_enc, num_input_features=1, num_frames_to_predict_for=2
    ).to(device)
    load_state_dict(encoder, os.path.join(checkpoint_dir, "pose_encoder.pth"))
    load_state_dict(pose, os.path.join(checkpoint_dir, "pose.pth"))
    encoder.eval()
    pose.eval()
    for module in (encoder, pose):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return encoder, pose


@torch.no_grad()
def estimate_future_poses(
    current: torch.Tensor,
    future_frames: torch.Tensor,
    pose_encoder: nn.Module,
    pose_decoder: nn.Module,
) -> torch.Tensor:
    """Estimate one current-to-future pose for every target frame."""
    if future_frames.ndim != 5:
        raise ValueError("future_frames must have shape (B, F, 3, H, W)")
    batch, steps = future_frames.shape[:2]
    pose_values = []
    for step in range(steps):
        pair = torch.cat((future_frames[:, step], current), dim=1)
        features = pose_encoder(pair)
        axisangle, translation = pose_decoder([features])
        pose_values.append(torch.cat((axisangle[:, 0, 0], translation[:, 0, 0]), dim=-1))
    return torch.stack(pose_values, dim=1)


def stack_frames(inputs: dict, frame_ids: Iterable[int], key: str = "color") -> torch.Tensor:
    return torch.stack([inputs[(key, frame_id, 0)] for frame_id in frame_ids], dim=1)


def prediction_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Photometric loss with a small edge term that preserves mucosal detail."""
    l1 = (predicted - target).abs().mean()
    pred_dx = predicted[..., :, 1:] - predicted[..., :, :-1]
    pred_dy = predicted[..., 1:, :] - predicted[..., :-1, :]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    edge = (pred_dx - target_dx).abs().mean() + (pred_dy - target_dy).abs().mean()
    return l1 + 0.1 * edge


def build_loaders(opt):
    dataset = datasets.SCAREDRAWDataset
    frame_ids = list(range(opt.future_steps + 1))
    split_dir = os.path.join(os.path.dirname(__file__), "splits", opt.split)
    with open(os.path.join(split_dir, "train_files.txt"), encoding="utf-8") as file:
        train_files = [line.strip() for line in file if line.strip()]
    with open(os.path.join(split_dir, "val_files.txt"), encoding="utf-8") as file:
        val_files = [line.strip() for line in file if line.strip()]

    def has_future_frames(lines):
        valid = []
        for line in lines:
            fields = line.split()
            if len(fields) != 3:
                continue
            folder, frame, side = fields[0], int(fields[1]), fields[2]
            paths = [
                os.path.join(
                    opt.data_path,
                    folder,
                    "image_0{}/data".format({"2": 2, "3": 3, "l": 2, "r": 3}[side]),
                    f"{frame + step:010d}.png",
                )
                for step in frame_ids
            ]
            if all(os.path.isfile(path) for path in paths):
                valid.append(line)
        return valid

    train_files = has_future_frames(train_files)
    val_files = has_future_frames(val_files)
    if not train_files or not val_files:
        raise RuntimeError(
            "no complete future-frame windows found. Check --data_path and --future_steps"
        )
    train_dataset = dataset(
        opt.data_path, train_files, opt.height, opt.width, frame_ids, 1, is_train=True, img_ext=".png"
    )
    val_dataset = dataset(
        opt.data_path, val_files, opt.height, opt.width, frame_ids, 1, is_train=False, img_ext=".png"
    )
    common = dict(num_workers=opt.num_workers, pin_memory=True)
    train_loader = DataLoader(
        train_dataset, opt.batch_size, shuffle=True, drop_last=True, **common
    )
    val_loader = DataLoader(val_dataset, opt.batch_size, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader

