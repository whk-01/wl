"""Validate a trained DARES pose-conditioned future-frame predictor."""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
from PIL import Image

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
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--pose_checkpoint_dir", default="af_sfmlearner_weights")
    parser.add_argument("--split", default="endovis")
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--future_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--pose_file", default=None, help="optional .npy array shaped (N, F, 6)")
    parser.add_argument("--output_dir", default="./future_prediction_eval")
    parser.add_argument("--save_examples", type=int, default=8)
    return parser.parse_args()


def main():
    cli = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(cli.checkpoint, map_location=device)
    saved = checkpoint.get("args", {})
    for name in ("height", "width", "future_steps", "base_channels", "num_layers", "pose_scale"):
        if getattr(cli, name, None) is None and name in saved:
            setattr(cli, name, saved[name])
    if cli.height is None:
        cli.height, cli.width = 256, 320
    model = PoseConditionedVideoPredictor(base_channels=saved.get("base_channels", 64)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    train_loader, val_loader = build_loaders(cli)
    del train_loader
    pose_encoder, pose_decoder = build_pose_networks(cli.pose_checkpoint_dir, saved.get("num_layers", 18), device)

    supplied_poses = None
    if cli.pose_file:
        supplied_poses = torch.from_numpy(np.load(cli.pose_file).astype(np.float32))
        if supplied_poses.ndim != 3 or supplied_poses.shape[1:] != (cli.future_steps, 6):
            raise ValueError("--pose_file must have shape (N, future_steps, 6)")

    os.makedirs(cli.output_dir, exist_ok=True)
    losses = []
    predictions = []
    offset = 0
    with torch.no_grad():
        for inputs in val_loader:
            current = inputs[("color", 0, 0)].to(device, non_blocking=True)
            target = stack_frames(inputs, range(1, cli.future_steps + 1)).to(device, non_blocking=True)
            if supplied_poses is None:
                poses = estimate_future_poses(current, target, pose_encoder, pose_decoder)
            else:
                poses = supplied_poses[offset : offset + len(current)].to(device)
            prediction = model(current, poses * saved.get("pose_scale", 100.0))
            losses.append(float(prediction_loss(prediction, target)))
            predictions.append(prediction.cpu())
            for batch_index in range(min(len(current), max(0, cli.save_examples - offset))):
                image = (prediction[batch_index, 0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                Image.fromarray(image).save(os.path.join(cli.output_dir, f"sample_{offset + batch_index:05d}.png"))
            offset += len(current)
    predictions = torch.cat(predictions).numpy()
    np.save(os.path.join(cli.output_dir, "predictions.npy"), predictions)
    print(f"validation_samples={offset} photometric_loss={np.mean(losses):.6f}")
    print(f"saved_predictions={os.path.join(cli.output_dir, 'predictions.npy')}")


if __name__ == "__main__":
    main()

