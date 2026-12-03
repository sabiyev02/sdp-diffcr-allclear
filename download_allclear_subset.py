"""
Download a size-limited subset of AllClear (Sentinel-2 + Sentinel-1 only).

AllClear's own download.py downloads every ROI (the whole dataset). This script:
  1. downloads AllClear's metadata (small),
  2. picks ROIs that actually appear in the train / val / test JSONs used by the DiffCR configs,
  3. downloads ROIs one by one until each split reaches its share of the size budget,
  4. deletes the Landsat folders after extracting (you exclude Landsat), so they don't count.
It can be stopped and re-run: ROIs already on disk are kept and counted.

Usage (from a terminal, e.g. VS Code):
    python download_allclear_subset.py --out C:/Users/suley/allclear --budget-gb 10

Then in both configs:
    data_root     = <out>/data
    metadata_json = <out>/metadata/datasets/<file>.json
"""
import argparse
import json
import os
import random
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

BASE_URL = "http://allclear.cs.cornell.edu/dataset/allclear"

SPLIT_JSONS = {
    "train": "train_tx3_s2-s1_100pct.json",
    "val": "val_tx3_s2-s1-landsat_100pct.json",
    "test": "test_tx3_s2-s1_100pct_1proi.json",
}
DROP_DIRS = {"landsat8", "landsat9"}


def human(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def download(url, dest, retries=3):
    """Download url -> dest. Returns True on success, False if missing (404) or failed."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length", 0))
                done = 0
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r    {dest.name}: {human(done)} / {human(total)}", end="", flush=True)
            print()
            tmp.replace(dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"    not on server: {url}")
                return False
            print(f"    HTTP {e.code}, attempt {attempt}/{retries}")
        except Exception as e:  # network hiccup
            print(f"\n    error: {e}, attempt {attempt}/{retries}")
        if tmp.exists():
            tmp.unlink()
        time.sleep(3 * attempt)
    return False


def extract(archive, into):
    with tarfile.open(archive, "r:gz") as tar:
        try:
            tar.extractall(path=into, filter="data")   # Python 3.12+: safe extraction
        except TypeError:
            tar.extractall(path=into)


def folder_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def drop_landsat(roi_dir):
    for root, dirs, _ in os.walk(roi_dir, topdown=True):
        for d in list(dirs):
            if d in DROP_DIRS:
                shutil.rmtree(os.path.join(root, d), ignore_errors=True)
                dirs.remove(d)


def get_metadata(out, base_url):
    meta_dir = out / "metadata"
    if (meta_dir / "datasets").exists():
        print(f"Metadata already present in {meta_dir}")
        return meta_dir
    meta_dir.mkdir(parents=True, exist_ok=True)
    archive = meta_dir / "metadata.tar.gz"
    print("Downloading metadata ...")
    if not download(f"{base_url}/metadata.tar.gz", archive):
        sys.exit("Could not download metadata.tar.gz")
    extract(archive, meta_dir)
    archive.unlink()
    nested = meta_dir / "metadata"          # the archive contains a top-level metadata/ folder
    if nested.is_dir():
        for item in nested.iterdir():
            shutil.move(str(item), str(meta_dir))
        nested.rmdir()
    return meta_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder to put metadata/ and data/ in")
    ap.add_argument("--budget-gb", type=float, default=10.0, help="total size on disk, after dropping Landsat")
    ap.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1], metavar=("TRAIN", "VAL", "TEST"),
                    help="share of the budget per split (default 0.8 0.1 0.1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-landsat", action="store_true", help="do not delete Landsat folders")
    ap.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)
    args = ap.parse_args()

    base_url = args.base_url.rstrip("/")
    out = Path(args.out)
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = get_metadata(out, base_url)
    rng = random.Random(args.seed)
    budget = args.budget_gb * 1024 ** 3
    used_rois = set()
    summary = {}

    for (split, json_name), share in zip(SPLIT_JSONS.items(), args.split):
        jpath = meta_dir / "datasets" / json_name
        if not jpath.exists():
            sys.exit(f"Missing {jpath}. Is the metadata complete?")
        with open(jpath) as f:
            meta = json.load(f)
        counts = {}
        for s in meta.values():
            counts[s["roi"][0]] = counts.get(s["roi"][0], 0) + 1
        rois = sorted(r for r in counts if r not in used_rois)   # a ROI goes to one split only
        rng.shuffle(rois)

        split_budget = budget * share
        size, n_rois, n_samples = 0, 0, 0
        print(f"\n=== {split}: {len(rois)} candidate ROIs, budget {human(split_budget)} ===")
        for roi in rois:
            if size >= split_budget:
                break
            roi_dir = data_dir / roi
            if not roi_dir.exists():
                archive = data_dir / f"{roi}.tar.gz"
                print(f"[{split}] {roi}  ({human(size)} / {human(split_budget)})")
                if not download(f"{base_url}/data/{roi}.tar.gz", archive):
                    continue
                try:
                    extract(archive, data_dir)
                except Exception as e:
                    print(f"    could not extract {archive.name}: {e}")
                    shutil.rmtree(roi_dir, ignore_errors=True)
                    continue
                finally:
                    if archive.exists():
                        archive.unlink()
                if not roi_dir.exists():
                    print(f"    warning: archive did not create {roi_dir}")
                    continue
            if not args.keep_landsat:
                drop_landsat(roi_dir)
            size += folder_size(roi_dir)
            used_rois.add(roi)
            n_rois += 1
            n_samples += counts[roi]
        summary[split] = (n_rois, n_samples, size)

    print("\n================ done ================")
    for split, (r, s, b) in summary.items():
        print(f"{split:5s}: {r:5d} ROIs, ~{s:6d} samples in the JSON, {human(b)}")
    print(f"\nIn both configs set:")
    print(f'  "data_root": "{(out / "data").as_posix()}"')
    for split, name in SPLIT_JSONS.items():
        print(f'  {split:5s} "metadata_json": "{(meta_dir / "datasets" / name).as_posix()}"')


if __name__ == "__main__":
    main()
