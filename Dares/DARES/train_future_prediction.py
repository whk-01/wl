"""Train the DARES pose-conditioned future-frame predictor.

Example
-------
python train_future_prediction.py --data_path /data/endovis --future_steps 3 \
    --pose_checkpoint_dir af_sfmlearner_weights --batch_size 4
"""

from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch

from future_prediction_common import (
    build_loaders,
    build_pose_networks,
    estimate_future_poses,
    prediction_loss,
    stack_frames,
)
from networks import PoseConditionedVideoPredictor


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--pose_checkpoint_dir", default="af_sfmlearner_weights")
    parser.add_argument("--output_dir", default="./future_prediction_runs/dares")
    parser.add_argument("--split", default="endovis")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--future_steps", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--num_layers", type=int, default=18, choices=[18, 34, 50, 101, 152])
    parser.add_argument("--base_channels", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--pose_scale", type=float, default=100.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--no_amp", action="store_true")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, pose_encoder, pose_decoder, loader, optimizer, device, opt, scaler, train):
    model.train(train)
    total = 0.0
    batches = 0
    for inputs in loader:
        current = inputs[("color_aug", 0, 0)].to(device, non_blocking=True)
        target = stack_frames(inputs, range(1, opt.future_steps + 1)).to(device, non_blocking=True)
        with torch.no_grad():
            poses = estimate_future_poses(current, target, pose_encoder, pose_decoder)
        poses = poses * opt.pose_scale
        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                prediction = model(current, poses)
                loss = prediction_loss(prediction, target)
            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
        total += float(loss.detach())
        batches += 1
    return total / max(1, batches)


def main():
    opt = parse_args()
    if opt.future_steps < 1:
        raise ValueError("--future_steps must be positive")
    if opt.height % 8 or opt.width % 8:
        raise ValueError("--height and --width must be divisible by 8")
    set_seed(opt.seed)
    os.makedirs(opt.output_dir, exist_ok=True)
    with open(os.path.join(opt.output_dir, "args.json"), "w", encoding="utf-8") as file:
        json.dump(vars(opt), file, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = build_loaders(opt)
    pose_encoder, pose_decoder = build_pose_networks(opt.pose_checkpoint_dir, opt.num_layers, device)
    model = PoseConditionedVideoPredictor(base_channels=opt.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt.learning_rate, weight_decay=opt.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, opt.epochs)
    use_amp = device.type == "cuda" and not opt.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    start_epoch = 0
    best_val = float("inf")
    if opt.resume:
        checkpoint = torch.load(opt.resume, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val = float(checkpoint.get("best_val", best_val))

    print(f"device={device} train={len(train_loader.dataset)} val={len(val_loader.dataset)}")
    for epoch in range(start_epoch, opt.epochs):
        train_loss = run_epoch(model, pose_encoder, pose_decoder, train_loader, optimizer, device, opt, scaler, True)
        with torch.no_grad():
            val_loss = run_epoch(model, pose_encoder, pose_decoder, val_loader, optimizer, device, opt, scaler, False)
        scheduler.step()
        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val": min(best_val, val_loss),
            "args": vars(opt),
        }
        torch.save(checkpoint, os.path.join(opt.output_dir, "latest.pt"))
        if val_loss <= best_val:
            best_val = val_loss
            checkpoint["best_val"] = best_val
            torch.save(checkpoint, os.path.join(opt.output_dir, "best.pt"))
        print(f"epoch {epoch + 1:03d}/{opt.epochs:03d} train={train_loss:.5f} val={val_loss:.5f}")


if __name__ == "__main__":
    main()

