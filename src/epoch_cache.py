"""
Build the epoch-level cache that notebook 04 and `src/multiscale_features.py` start from.

Source signal: the dataset's own preprocessed recordings (`Data/derivatives/`, published by the
ds004504 authors), NOT the output of the Notch/Butterworth/CAR/FastICA chain of notebook 02.

Per subject: resample 500 -> 250 Hz, 4 s windows with 50% overlap, reject windows with
peak-to-peak > 300 uV (`src.dsp_pipeline.resample_and_epoch`), then 275 DSP features per epoch
(`src.features.extract_epoch_features`).

Writes to `results/`:
  - epochs_250hz_f16.npy         (33258, 19, 1000) float16, uV
  - features_275_epochs.parquet  (33258, 275) float32
  - epochs_metadata.csv          participant_id, y, Group, MMSE (one row per epoch)

Command line:  python -m src.epoch_cache [--data-dir Data] [--results-dir results] [--rebuild]
"""

import argparse
import os
import time

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.dsp_pipeline import STD_CHANNELS, resample_and_epoch
from src.features import extract_epoch_features, get_feature_names

EPOCHS_FILE = "epochs_250hz_f16.npy"
FEATURES_FILE = "features_275_epochs.parquet"
METADATA_FILE = "epochs_metadata.csv"

GROUP_TO_ID = {"A": 0, "F": 1, "C": 2}
GROUP_TO_NAME = {"A": "AD", "F": "FTD", "C": "CN"}


def load_participants(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "participants.tsv"), sep="\t", dtype=str)
    for col in df.columns:
        df[col] = df[col].str.strip()
    df["MMSE"] = pd.to_numeric(df["MMSE"], errors="coerce").astype(float)
    return df


def _process_subject(set_path):
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
    raw.pick(STD_CHANNELS)
    if raw.ch_names != STD_CHANNELS:
        raw.reorder_channels(STD_CHANNELS)
    epochs = resample_and_epoch(raw.get_data() * 1e6, fs=raw.info["sfreq"])
    return epochs.astype(np.float16), extract_epoch_features(epochs)


def build_epoch_cache(data_dir, results_dir, rebuild=False, n_jobs=2, verbose=True):
    """Create the three cache files if any is missing (or always with rebuild=True)."""
    paths = {k: os.path.join(results_dir, k) for k in (EPOCHS_FILE, FEATURES_FILE, METADATA_FILE)}
    if not rebuild and all(os.path.exists(p) for p in paths.values()):
        return paths

    df = load_participants(data_dir)
    set_paths = [
        os.path.join(data_dir, "derivatives", sid, "eeg", f"{sid}_task-eyesclosed_eeg.set")
        for sid in df["participant_id"]
    ]
    missing = [p for p in set_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)}/{len(set_paths)} derivatives recordings are missing, e.g. {missing[0]}. "
            "Download ds004504 into the data directory first (see README, section 3)."
        )

    t0 = time.time()
    os.makedirs(results_dir, exist_ok=True)
    parts = Parallel(n_jobs=n_jobs)(delayed(_process_subject)(p) for p in set_paths)
    counts = [len(ep) for ep, _ in parts]

    meta = pd.DataFrame({
        "participant_id": np.repeat(df["participant_id"].values, counts),
        "y": np.repeat(df["Group"].map(GROUP_TO_ID).values, counts),
        "Group": np.repeat(df["Group"].map(GROUP_TO_NAME).values, counts),
        "MMSE": np.repeat(df["MMSE"].values, counts),
    })
    if os.path.exists(paths[METADATA_FILE]):
        old = pd.read_csv(paths[METADATA_FILE])
        if not np.array_equal(old["participant_id"].values.astype(str), meta["participant_id"].values.astype(str)):
            print(f"[Epoch cache] WARNING: epoch layout differs from the existing {METADATA_FILE} "
                  f"({len(old):,} -> {len(meta):,} epochs); overwriting it.")

    features = np.concatenate([f for _, f in parts])
    pd.DataFrame(features, columns=get_feature_names()).to_parquet(paths[FEATURES_FILE], index=False)
    meta.to_csv(paths[METADATA_FILE], index=False, lineterminator="\n")

    # Written last and one subject at a time, to keep peak memory near the size of the array itself.
    out = np.lib.format.open_memmap(
        paths[EPOCHS_FILE], mode="w+", dtype=np.float16, shape=(sum(counts),) + parts[0][0].shape[1:]
    )
    start = 0
    for i, n in enumerate(counts):
        out[start:start + n] = parts[i][0]
        parts[i] = None
        start += n
    out.flush()

    if verbose:
        print(f"[Epoch cache] {len(df)} subjects, {len(meta):,} epochs, "
              f"{features.shape[1]} features -> {results_dir} ({time.time() - t0:.1f}s)")
    return paths


def main():
    ap = argparse.ArgumentParser(description="Build the epoch cache used by notebook 04.")
    ap.add_argument("--data-dir", default=os.environ.get("DSP_DATA_DIR", "Data"))
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    build_epoch_cache(a.data_dir, a.results_dir, rebuild=a.rebuild, n_jobs=a.jobs)


if __name__ == "__main__":
    main()
