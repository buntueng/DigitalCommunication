#!/usr/bin/env python3
"""
01_data_preparation.py
======================
Prepare the RadioML2016.10a / 10b datasets into compact .npz files ready for
model training.

Two ways to supply the data:

  (A) LOCAL ZIP(S) you already downloaded  [recommended if Kaggle download fails]
        python 01_data_preparation.py --dataset both \
               --zip /path/to/RML2016.10a.zip /path/to/RML2016.10b.zip
        # a single zip that contains both datasets also works:
        python 01_data_preparation.py --dataset both --zip /path/to/radioml.zip

  (B) DOWNLOAD FROM KAGGLE (needs ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)
        python 01_data_preparation.py --dataset both

Pipeline (either way):
  1. Extract local zip(s) and/or any nested .tar.bz2 archives.
  2. Locate the data pickle (.pkl / .dat, any sub-folder, case-insensitive).
  3. Build X (N, 2, 128) float32 arrays + modulation/SNR labels.
  4. Make a reproducible train/test split (seed=2016, 50/50 by default).
  5. Save everything to ./data/radioml_<ds>.npz .

The .npz layout is exactly what 02_train_baselines.py expects.
"""
import argparse
import os
import pickle
import shutil
import subprocess
import sys
import tarfile
import zipfile

import numpy as np

KAGGLE_SLUGS = {
    "10a": "nolasthitnotomorrow/radioml2016-deepsigcom",
    "10b": "marwanabudeeb/rml201610b",
}
_SKIP_EXT = (".zip", ".tar", ".bz2", ".gz", ".md", ".txt", ".csv", ".json", ".py", ".ipynb")


# --------------------------------------------------------------------------- #
#  Extraction helpers
# --------------------------------------------------------------------------- #
def extract_zip(zip_path, dest):
    if not os.path.isfile(zip_path):
        print(f"[zip] NOT FOUND: {zip_path}")
        return False
    print(f"[zip] extracting {zip_path} -> {dest}")
    os.makedirs(dest, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    return True


def extract_nested_archives(root):
    """Extract any .tar.bz2 / .tar.gz / .tar found after unzipping."""
    found = False
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.endswith((".tar.bz2", ".tar.gz", ".tar")):
                path = os.path.join(dirpath, fn)
                mode = "r:bz2" if fn.endswith("bz2") else ("r:gz" if fn.endswith("gz") else "r:")
                print(f"[extract] {path}")
                try:
                    with tarfile.open(path, mode) as tar:
                        tar.extractall(dirpath)
                    found = True
                except tarfile.TarError as e:
                    print(f"[extract] skip {path}: {e}")
    return found


def find_pickle(root, dataset):
    """Recursively find the extracted data file for a dataset (case-insensitive)."""
    tag = dataset.lower()
    candidates = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            low = fn.lower()
            if low.endswith(_SKIP_EXT):
                continue
            if tag in low or low.endswith(".pkl") or low.endswith(".dat"):
                candidates.append(os.path.join(dirpath, fn))
    tagged = [c for c in candidates if tag in os.path.basename(c).lower()]
    pool = tagged or candidates
    return pool[0] if pool else None


def download_from_kaggle(dataset, data_dir, slug):
    existing = find_pickle(data_dir, dataset)
    if existing:
        print(f"[skip] dataset already present: {existing}")
        return True
    os.makedirs(data_dir, exist_ok=True)
    print(f"[kaggle] downloading '{slug}' -> {data_dir}")
    if shutil.which("kaggle"):
        try:
            subprocess.run(["kaggle", "datasets", "download", "-d", slug,
                            "-p", data_dir, "--unzip"], check=True)
            extract_nested_archives(data_dir)
            return find_pickle(data_dir, dataset) is not None
        except subprocess.CalledProcessError as e:
            print(f"[kaggle] CLI failed ({e}); trying Python API ...")
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi(); api.authenticate()
        api.dataset_download_files(slug, path=data_dir, unzip=True, quiet=False)
        extract_nested_archives(data_dir)
        return find_pickle(data_dir, dataset) is not None
    except Exception as e:  # noqa: BLE001
        print(f"[kaggle] Python API failed: {e}")
    return False


# --------------------------------------------------------------------------- #
#  Load / build / split
# --------------------------------------------------------------------------- #
def load_radioml_pickle(pkl_path):
    print(f"[load] {pkl_path}")
    with open(pkl_path, "rb") as f:
        try:
            return pickle.load(f, encoding="latin1")
        except TypeError:
            f.seek(0)
            return pickle.load(f)


def build_arrays(data_dict):
    mods = sorted({k[0] for k in data_dict})
    snrs = sorted({k[1] for k in data_dict})
    mod_to_idx = {m: i for i, m in enumerate(mods)}
    X, y, snr = [], [], []
    for m in mods:
        for s in snrs:
            block = np.asarray(data_dict[(m, s)])
            X.append(block)
            y.extend([mod_to_idx[m]] * block.shape[0])
            snr.extend([s] * block.shape[0])
    X = np.vstack(X).astype("float32")
    return X, np.asarray(y, "int64"), np.asarray(snr, "int64"), mods, snrs


def split_and_save(X, y, snr, mods, snrs, out_path, test_size, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(X.shape[0])
    n_test = int(X.shape[0] * test_size)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    np.savez_compressed(
        out_path,
        X_train=X[train_idx], y_train=y[train_idx], snr_train=snr[train_idx],
        X_test=X[test_idx],   y_test=y[test_idx],   snr_test=snr[test_idx],
        classes=np.array(mods), snrs=np.array(snrs), seed=seed,
    )
    print(f"[save] {out_path}")
    print(f"       train={len(train_idx):,}  test={len(test_idx):,}  "
          f"classes={len(mods)}  snrs={snrs[0]}..{snrs[-1]} dB")


def process_dataset(dataset, data_dir, out_dir, test_size, seed, slug, allow_download):
    os.makedirs(out_dir, exist_ok=True)
    pkl = find_pickle(data_dir, dataset)
    if pkl is None and allow_download:
        if not download_from_kaggle(dataset, data_dir, slug):
            pkl = None
        else:
            pkl = find_pickle(data_dir, dataset)
    if pkl is None:
        print(f"\n[ERROR] No data file for '{dataset}' found in {data_dir}.")
        print("        If you have a local zip, pass it with --zip <path>.")
        print("        Expected something like RML2016.10a_dict.pkl / RML2016.10b.dat\n")
        return False

    data_dict = load_radioml_pickle(pkl)
    X, y, snr, mods, snrs = build_arrays(data_dict)
    print(f"[info] {dataset}: X={X.shape}  classes={len(mods)}  mods={mods}")
    out_path = os.path.join(out_dir, f"radioml_{dataset}.npz")
    split_and_save(X, y, snr, mods, snrs, out_path, test_size, seed)
    return True


def main():
    ap = argparse.ArgumentParser(description="Prepare RadioML2016.10a/10b datasets.")
    ap.add_argument("--dataset", choices=["10a", "10b", "both"], default="both")
    ap.add_argument("--zip", nargs="+", default=None,
                    help="path(s) to local zip file(s) you already downloaded")
    ap.add_argument("--data-dir", default="./data", help="extraction / search folder")
    ap.add_argument("--out-dir", default="./data", help="processed .npz output")
    ap.add_argument("--test-size", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=2016)
    ap.add_argument("--no-download", action="store_true",
                    help="do not fall back to Kaggle download")
    ap.add_argument("--slug-10a", default=KAGGLE_SLUGS["10a"])
    ap.add_argument("--slug-10b", default=KAGGLE_SLUGS["10b"])
    args = ap.parse_args()

    os.makedirs(args.data_dir, exist_ok=True)

    # 1) Extract any local zips the user supplied, plus any nested tar archives.
    if args.zip:
        for zp in args.zip:
            extract_zip(zp, args.data_dir)
        extract_nested_archives(args.data_dir)

    allow_download = not args.no_download and not args.zip  # zips => offline by default
    slugs = {"10a": args.slug_10a, "10b": args.slug_10b}
    targets = ["10a", "10b"] if args.dataset == "both" else [args.dataset]

    ok = True
    for ds in targets:
        ok &= process_dataset(ds, args.data_dir, args.out_dir,
                              args.test_size, args.seed, slugs[ds], allow_download)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
