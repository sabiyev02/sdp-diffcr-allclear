"""Run DiffCR on an AllClear subset and save the predictions as .npy files.

Each output is a float16 array of shape (3, 256, 256) with reflectance in [0, 1]
(R, G, B), named like the dataset sample: 00012_roi123456.npy

Example:
    python infer.py --weights pretrained/diffcr_new.pth \
        --json /content/drive/MyDrive/sdp_allclear/test_subset.json \
        --out /content/drive/MyDrive/sdp_allclear/predictions/zeroshot_1step --steps 1
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.allclear_dataset import AllClearDiffCR
from models.network_x0_dpm_solver import Network


def build_network(config_path, weights_path, device):
    cfg = json.load(open(config_path))["model"]["which_networks"][0]["args"]
    net = Network(unet=cfg["unet"], beta_schedule=cfg["beta_schedule"], module_name=cfg["module_name"])
    state = torch.load(weights_path, map_location="cpu")
    result = net.load_state_dict(state, strict=False)
    if result.missing_keys:
        raise RuntimeError(f"{len(result.missing_keys)} weights missing, e.g. {result.missing_keys[:3]}")
    net.set_new_noise_schedule(device=device, phase="test")
    return net.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/allclear_finetune.json")
    ap.add_argument("--weights", required=True, help="a .pth file, e.g. pretrained/diffcr_new.pth or .../checkpoint/30_Network.pth")
    ap.add_argument("--json", required=True, help="test_subset.json")
    ap.add_argument("--out", required=True, help="folder for the .npy predictions")
    ap.add_argument("--steps", type=int, default=1, help="sampling steps (paper: 1; official code default: 20)")
    ap.add_argument("--time_input", choices=["t1000", "gamma"], default="t1000",
                    help="t1000 = official code; gamma = noise level passed the same way as in training")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N samples (for quick tests)")
    ap.add_argument("--data_root", default=None, help="only if the images are not in /content/allclear_subset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    torch.manual_seed(args.seed)
    net = build_network(args.config, args.weights, device)
    dataset = AllClearDiffCR(args.json, mode="test", limit=args.limit, data_root=args.data_root)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=2)
    os.makedirs(args.out, exist_ok=True)

    start, done = time.time(), 0
    with torch.no_grad():
        for batch in loader:
            names = [p[:-4] for p in batch["path"]]
            todo = [i for i, n in enumerate(names) if not os.path.exists(f"{args.out}/{n}.npy")]
            if not todo:
                done += len(names)
                continue
            cond = batch["cond_image"][todo].to(device)
            noise = torch.randn(len(todo), 3, cond.shape[2], cond.shape[3], device=device)
            out, _ = net.restoration(cond, y_t=noise, steps=args.steps, time_input=args.time_input)
            out = ((out.clamp(-1, 1) + 1) / 2).cpu().numpy().astype(np.float16)
            for j, i in enumerate(todo):
                np.save(f"{args.out}/{names[i]}.npy", out[j])
            done += len(names)
            print(f"{done}/{len(dataset)} done ({time.time() - start:.0f}s)", flush=True)

    with open(f"{args.out}/run_info.json", "w") as f:
        json.dump(vars(args), f, indent=1)
    print("saved predictions to", args.out)


if __name__ == "__main__":
    main()
