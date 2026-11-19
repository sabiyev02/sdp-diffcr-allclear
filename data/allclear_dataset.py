"""AllClear -> DiffCR adapter.

Reads the subset JSON made by download_subset.py and returns samples in the
format DiffCR expects:
    cond_image: 9 x 256 x 256  (date1 R,G,B, date2 R,G,B, date3 R,G,B), range [-1, 1]
    gt_image:   3 x 256 x 256  (target R,G,B), range [-1, 1]
    path:       a file name used when DiffCR saves preview images
"""
import json
import random

import numpy as np
import rasterio
import torch
import torch.utils.data as data

# Sentinel-2 bands in AllClear files (1-based, as rasterio counts them):
# 1 B1, 2 B2 (blue), 3 B3 (green), 4 B4 (red), 5 B5, 6 B6, 7 B7, 8 B8, 9 B8A, 10 B9, 11 B10, 12 B11, 13 B12
RGB_BANDS = (4, 3, 2)
# Cloud/shadow mask files have 5 bands; AllClear uses band 2 (cloud) and band 5 (shadow).
MASK_BANDS = (2, 5)
DEFAULT_ROOT = "/content/allclear_subset"


def load_samples(json_path):
    with open(json_path) as f:
        meta = json.load(f)
    return [meta[k] for k in sorted(meta, key=int)]


def fix_path(path, data_root=None):
    if data_root and path.startswith(DEFAULT_ROOT):
        return data_root.rstrip("/") + path[len(DEFAULT_ROOT):]
    return path


def read_s2(path, bands=RGB_BANDS):
    """Read Sentinel-2 bands as float32 reflectance in [0, 1] (same scaling as AllClear)."""
    with rasterio.open(path) as f:
        img = f.read(list(bands)).astype(np.float32)
    img = np.clip(img, 0, 10000) / 10000.0
    return np.nan_to_num(img, nan=0.0)


def read_cloud_mask(path):
    """1 where the pixel is cloud or shadow, else 0. Missing values count as cloudy (as in AllClear)."""
    with rasterio.open(path) as f:
        m = f.read(list(MASK_BANDS)).astype(np.float32)
    m = np.nan_to_num(m, nan=1.0)
    return (m.sum(0) > 0).astype(np.float32)


def sample_paths(sample, data_root=None):
    """Input paths sorted by date, plus the target path."""
    inputs = [fix_path(p, data_root) for _, p in sorted(sample["s2_toa"], key=lambda x: x[0])]
    target = fix_path(sample["target"][0][1], data_root)
    return inputs, target


def mask_path(s2_path):
    return s2_path.replace("s2_toa", "cld_shdw")


class AllClearDiffCR(data.Dataset):
    """mode: 'train' (all but the last `holdout` samples, with flips/rotations),
             'val'   (the last `holdout` training samples),
             'test'  (all samples of the given JSON)."""

    def __init__(self, json_path, mode="train", holdout=50, limit=None,
                 bands=RGB_BANDS, data_root=None, augment=None):
        samples = load_samples(json_path)
        if mode == "train" and holdout:
            samples = samples[:-holdout]
        elif mode == "val":
            samples = samples[-holdout:]
        if limit:
            samples = samples[:limit]
        self.samples = samples
        self.mode = mode
        self.bands = tuple(bands)
        self.data_root = data_root
        self.augment = (mode == "train") if augment is None else augment

    def __len__(self):
        return len(self.samples)

    def name(self, index):
        return f"{index:05d}_{self.samples[index]['roi'][0]}"

    def __getitem__(self, index):
        sample = self.samples[index]
        input_paths, target_path = sample_paths(sample, self.data_root)
        inputs = [read_s2(p, self.bands) for p in input_paths]
        target = read_s2(target_path, self.bands)

        cond = np.concatenate(inputs, axis=0)  # dates stay grouped: (date1 RGB, date2 RGB, date3 RGB)
        if self.augment:
            k = random.randint(0, 3)
            flip = random.random() < 0.5
            cond, target = np.rot90(cond, k, (1, 2)), np.rot90(target, k, (1, 2))
            if flip:
                cond, target = cond[:, :, ::-1], target[:, :, ::-1]

        cond = torch.from_numpy(cond.copy()) * 2 - 1
        target = torch.from_numpy(target.copy()) * 2 - 1
        return {"cond_image": cond, "gt_image": target, "path": self.name(index) + ".png"}
