"""
Evaluate a trained DiffCR / DiffCR+SAR model on the AllClear test set.

Metrics are computed directly on the model output in reflectance space (0..1),
not on the saved PNGs (those are contrast-stretched per image for viewing).

Usage (from the project folder):
    python evaluate_allclear.py -c config/exp_baseline.json --ckpt <experiments>/baseline/checkpoint/best
    python evaluate_allclear.py -c config/exp_crossattn.json --ckpt <experiments>/crossattn/checkpoint/last --steps 5

--ckpt is the checkpoint path WITHOUT the "_Network_ema.pth" ending (e.g. .../checkpoint/best or .../checkpoint/25).
Results go to <model folder>/eval_<tag>_steps<N>/ : metrics.json (averages) and per_sample.csv.
Metrics: PSNR, SSIM, MAE, RMSE, SAM (on RGB in [0, 1]) and LPIPS (AlexNet, lower is better).
Needs: pip install scikit-image lpips
"""
import argparse
import csv
import json
import os
import sys
import time

import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.dataset import AllClearDiffCR                     # noqa: E402
from models.network_x0_dpm_solver import Network            # noqa: E402


def sam_degrees(pred, gt, eps=1e-8):
    """Spectral angle per pixel, averaged. pred/gt: C x H x W in [0, 1]."""
    dot = (pred * gt).sum(0)
    norm = np.linalg.norm(pred, axis=0) * np.linalg.norm(gt, axis=0)
    cos = np.clip(dot / (norm + eps), -1, 1)
    return float(np.degrees(np.arccos(cos)).mean())


def metrics(pred, gt):
    """pred/gt: C x H x W numpy arrays in [0, 1]."""
    diff = pred - gt
    mse = float((diff ** 2).mean())
    return {
        "PSNR": float(10 * np.log10(1.0 / max(mse, 1e-12))),
        "SSIM": float(structural_similarity(gt, pred, data_range=1.0, channel_axis=0)),
        "MAE": float(np.abs(diff).mean()),
        "RMSE": float(np.sqrt(mse)),
        "SAM": sam_degrees(pred, gt),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", required=True)
    ap.add_argument("--ckpt", required=True, help="e.g. experiments/train_x_.../checkpoint/200 (no _Network_ema.pth)")
    ap.add_argument("--steps", type=int, default=1, help="sampling steps (paper uses 1)")
    ap.add_argument("--no-ema", action="store_true", help="use the raw weights instead of the EMA weights")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0, help="fixes the starting noise so runs are repeatable")
    ap.add_argument("--crop", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    with open(args.config) as f:
        opt = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    # ---- data ----
    ds_args = dict(opt["datasets"]["test"]["which_dataset"]["args"])
    ds_args["mode"] = "test"
    if args.max_samples:
        ds_args["max_samples"] = args.max_samples
    if args.crop:
        ds_args["crop_size"] = args.crop
    dataset = AllClearDiffCR(**ds_args)

    # ---- model ----
    net_args = dict(opt["model"]["which_networks"][0]["args"])
    net = Network(unet=net_args["unet"], beta_schedule=net_args["beta_schedule"],
                  module_name=net_args["module_name"], init_type=net_args.get("init_type", "kaiming"))
    weights = f"{args.ckpt}_Network.pth" if args.no_ema else f"{args.ckpt}_Network_ema.pth"
    state = torch.load(weights, map_location="cpu")
    state = {k: v for k, v in state.items() if k.startswith("denoise_fn.")}   # schedule buffers are rebuilt below
    missing, unexpected = net.load_state_dict(state, strict=False)
    missing = [k for k in missing if k.startswith("denoise_fn.")]
    if missing or unexpected:
        sys.exit(f"Checkpoint does not match the config's network.\n missing: {missing[:5]}\n unexpected: {unexpected[:5]}")
    print(f"loaded {weights}")
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    net.set_new_noise_schedule(device=device, phase="test")
    net.to(device).eval()

    # ---- run ----
    run_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.ckpt)))
    tag = os.path.basename(os.path.normpath(args.ckpt))                  # "best", "last" or an epoch number
    epoch = tag
    if os.path.exists(f"{args.ckpt}.state"):                              # which epoch "best"/"last" is
        epoch = torch.load(f"{args.ckpt}.state", map_location="cpu").get("epoch", tag)
    out_dir = os.path.join(run_dir, f"eval_{tag}_steps{args.steps}{'_noema' if args.no_ema else ''}")
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    rows = []
    t0 = time.time()
    for i in range(len(dataset)):
        item = dataset[i]
        cond = item["cond_image"].unsqueeze(0).to(device)
        gt = item["gt_image"].unsqueeze(0).to(device)
        with torch.no_grad():
            pred, _ = net.restoration(cond, y_0=torch.zeros_like(gt), steps=args.steps)
        to01 = lambda x: ((x.squeeze(0).float().cpu().numpy() + 1) / 2).clip(0, 1)
        m = metrics(to01(pred), to01(gt))
        with torch.no_grad():                                             # LPIPS wants RGB in [-1, 1]
            m["LPIPS"] = float(lpips_fn(pred.clamp(-1, 1).float(), gt.float()).item())
        m["sample"] = item["path"]
        m["n_s1_present"] = item["n_s1_present"]
        rows.append(m)
        if (i + 1) % 10 == 0 or i + 1 == len(dataset):
            avg = np.mean([r["PSNR"] for r in rows])
            print(f"  {i + 1}/{len(dataset)}  running PSNR {avg:.2f} dB  ({time.time() - t0:.0f}s)")

    keys = ["PSNR", "SSIM", "MAE", "RMSE", "SAM", "LPIPS"]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    summary.update({"n_samples": len(rows), "epoch": epoch, "checkpoint_tag": tag, "steps": args.steps, "ema": not args.no_ema,
                    "config": args.config, "checkpoint": weights})

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(out_dir, "per_sample.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample", "n_s1_present"] + keys)
        w.writeheader()
        w.writerows(rows)

    print("\n==== results ====")
    for k in keys:
        print(f"{k:5s}: {summary[k]:.4f}")
    print(f"\nsaved to {out_dir}")


if __name__ == "__main__":
    main()
