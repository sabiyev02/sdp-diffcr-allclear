"""Evaluate cloud-removal predictions on the AllClear test subset.

Compares any number of prediction folders (made by infer.py) with two simple
AllClear baselines computed on the fly:
    least_cloudy - the input image with the fewest cloud/shadow pixels
    mosaicing    - per pixel, the average of the inputs that are clear there

Metrics follow AllClear's benchmark code: MAE, RMSE, PSNR, SAM (degrees), SSIM,
computed only on target pixels that are not cloud/shadow. Here they use the
R, G, B bands only, so they are NOT directly comparable with AllClear's
13-band numbers; compare methods with each other within this script.

Example:
    python evaluate.py --json /content/drive/MyDrive/sdp_allclear/test_subset.json \
        --pred zeroshot=/content/drive/MyDrive/sdp_allclear/predictions/zeroshot_1step \
        --out /content/drive/MyDrive/sdp_allclear/results/zeroshot
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

from data.allclear_dataset import AllClearDiffCR, mask_path, read_cloud_mask, read_s2, sample_paths

METRICS = ["MAE", "RMSE", "PSNR", "SAM", "SSIM"]


def _gaussian_window(channels, size=11, sigma=1.5):
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    return (g.view(1, -1) * g.view(-1, 1)).expand(channels, 1, size, size).contiguous()


def masked_metrics(out, tgt, valid):
    """out, tgt: (C, H, W) in [0, 1]; valid: (H, W) bool. Formulas as in AllClear's Metrics class."""
    if valid.sum() == 0:
        return {m: float("nan") for m in METRICS}
    out_t, tgt_t = torch.from_numpy(out).float(), torch.from_numpy(tgt).float()
    m = torch.from_numpy(valid).float().unsqueeze(0).expand_as(out_t)
    n = m.sum()
    mae = ((out_t - tgt_t).abs() * m).sum() / n
    mse = (((out_t - tgt_t) ** 2) * m).sum() / n
    rmse = mse.sqrt()
    psnr = 20 * torch.log10(1.0 / rmse) if mse > 0 else torch.tensor(float("inf"))
    cos = (F.normalize(out_t, dim=0) * F.normalize(tgt_t, dim=0)).sum(0).clamp(-1, 1)
    sam = (torch.rad2deg(torch.acos(cos)) * m[0]).sum() / m[0].sum()
    # SSIM (masked, Gaussian window 11, as in AllClear)
    c = out_t.shape[0]
    w = _gaussian_window(c)
    x, y, mb = out_t.unsqueeze(0), tgt_t.unsqueeze(0), (m > 0.5).unsqueeze(0).float()
    conv = lambda z: F.conv2d(z, w, padding=5, groups=c)
    mu_x, mu_y = conv(x * mb), conv(y * mb)
    s_x, s_y, s_xy = conv(x ** 2 * mb) - mu_x ** 2, conv(y ** 2 * mb) - mu_y ** 2, conv(x * y * mb) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * s_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (s_x + s_y + c2))
    ssim = ssim_map[mb > 0].mean()
    return {"MAE": mae.item(), "RMSE": rmse.item(), "PSNR": psnr.item(), "SAM": sam.item(), "SSIM": ssim.item()}


def baselines(inputs, masks):
    """inputs: (T, C, H, W); masks: (T, H, W) with 1 = cloud/shadow."""
    least = inputs[int(masks.sum(axis=(1, 2)).argmin())]
    clear = 1 - masks[:, None]
    count = clear.sum(0)
    mosaic = np.where(count > 0, (inputs * clear).sum(0) / np.maximum(count, 1), 0.5)
    return {"least_cloudy": least, "mosaicing": mosaic.astype(np.float32)}


def to_display(img, scale):
    return np.clip(img.transpose(1, 2, 0) * scale, 0, 1)


def save_grid(rows, method_names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["input 1", "input 2", "input 3", "target"] + method_names
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.2 * len(cols), 2.2 * len(rows)), squeeze=False)
    for r, (name, images, scale) in enumerate(rows):
        for c, (col, img) in enumerate(zip(cols, images)):
            ax = axes[r][c]
            ax.imshow(to_display(img, scale))
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_title(col, fontsize=9)
            if c == 0:
                ax.set_ylabel(name, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="test_subset.json")
    ap.add_argument("--pred", action="append", default=[], help="name=folder with .npy predictions (repeatable)")
    ap.add_argument("--out", required=True, help="folder for results")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n_vis", type=int, default=8, help="samples to show in the picture grid")
    ap.add_argument("--data_root", default=None)
    args = ap.parse_args()

    preds = dict(p.split("=", 1) for p in args.pred)
    dataset = AllClearDiffCR(args.json, mode="test", limit=args.limit, data_root=args.data_root)
    methods = ["least_cloudy", "mosaicing"] + list(preds)
    os.makedirs(args.out, exist_ok=True)

    rows, vis_rows, skipped = [], [], 0
    vis_ids = set(np.linspace(0, len(dataset) - 1, min(args.n_vis, len(dataset))).astype(int).tolist())
    for i, sample in enumerate(dataset.samples):
        name = dataset.name(i)
        if any(not os.path.exists(f"{folder}/{name}.npy") for folder in preds.values()):
            skipped += 1
            continue
        input_paths, target_path = sample_paths(sample, args.data_root)
        inputs = np.stack([read_s2(p) for p in input_paths])
        masks = np.stack([read_cloud_mask(mask_path(p)) for p in input_paths])
        target = read_s2(target_path)
        valid = read_cloud_mask(mask_path(target_path)) == 0

        outputs = baselines(inputs, masks)
        for m, folder in preds.items():
            outputs[m] = np.load(f"{folder}/{name}.npy").astype(np.float32)

        row = {"sample": name, "input_cloud_pct": round(100 * float(masks.mean()), 1),
               "target_valid_pct": round(100 * float(valid.mean()), 1)}
        for m in methods:
            for k, v in masked_metrics(outputs[m], target, valid).items():
                row[f"{m}_{k}"] = v
        rows.append(row)

        if i in vis_ids:
            scale = 1.0 / max(np.percentile(target, 98), 1e-3)
            vis_rows.append((name, list(inputs) + [target] + [outputs[m] for m in methods], scale))

    if not rows:
        raise SystemExit("No samples evaluated - check the prediction folders.")

    with open(f"{args.out}/per_sample.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for m in methods:
        line = {"method": m}
        for k in METRICS:
            vals = np.array([r[f"{m}_{k}"] for r in rows], dtype=float)
            line[k] = float(np.nanmean(vals[np.isfinite(vals)]))
        summary.append(line)
    with open(f"{args.out}/summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method"] + METRICS)
        writer.writeheader()
        writer.writerows(summary)

    save_grid(vis_rows, methods, f"{args.out}/examples.png")

    print(f"Evaluated {len(rows)} samples ({skipped} skipped: missing predictions). RGB only, cloudy target pixels ignored.")
    print(f"{'method':<16}" + "".join(f"{k:>9}" for k in METRICS))
    for line in summary:
        print(f"{line['method']:<16}" + "".join(f"{line[k]:>9.4f}" for k in METRICS))
    print("Lower is better for MAE, RMSE, SAM; higher is better for PSNR, SSIM.")
    print("Saved:", f"{args.out}/summary.csv, per_sample.csv, examples.png")


if __name__ == "__main__":
    main()
