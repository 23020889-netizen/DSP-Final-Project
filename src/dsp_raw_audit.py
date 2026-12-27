"""
Head-to-head verification: Self-Filtered Raw DSP Pipeline vs. Official OpenNeuro Derivatives.

Runs our exact Part 2 DSP preprocessing chain (`src.dsp_pipeline.preprocess_raw_eeg`:
  Notch 50 Hz Q=30 -> 4th-order Butterworth 0.5-45 Hz SOS -> CAR -> Auto FastICA EOG)
on all 88 raw recordings in `Data/sub-0XX/eeg/`, builds a separate epoch & multiscale cache
under `results/raw_dsp_cache/`, and evaluates all 4 models (Logistic Regression, SVM-RBF,
Random Forest, and HyperBrainNet) on the exact same subject-independent Stratified Group 5-Fold
splits used in Notebook 04 (3-Class AD/FTD/CN + Binary AD vs CN).

Writes `results/dsp_raw_vs_derivatives_benchmark.json`.

Command line:  python -m src.dsp_raw_audit [--jobs 6] [--device cuda]
"""

import argparse
import json
import os
import time
import warnings

import mne
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.dsp_pipeline import STD_CHANNELS, preprocess_raw_eeg, resample_and_epoch
from src.epoch_cache import (
    EPOCHS_FILE,
    FEATURES_FILE,
    GROUP_TO_ID,
    GROUP_TO_NAME,
    METADATA_FILE,
    load_participants,
)
from src.features import extract_epoch_features, get_feature_names
from src.hyperbrainnet import (
    chain_exact_3class,
    train_pillar1_fold,
    train_pillar2_axis_fold,
)
from src.multiscale_features import extract_or_load_hyperbrainnet_features

OUT_FILE = "dsp_raw_vs_derivatives_benchmark.json"
SEED = 42


def _preprocess_one_raw_subject(set_path, use_car=True, use_ica=True):
    raw = mne.io.read_raw_eeglab(set_path, preload=True, verbose="ERROR")
    raw.pick(STD_CHANNELS)
    if raw.ch_names != STD_CHANNELS:
        raw.reorder_channels(STD_CHANNELS)
    fs = float(raw.info["sfreq"])
    data_uv = raw.get_data() * 1e6
    clean_uv = preprocess_raw_eeg(
        data_uv, ch_names=STD_CHANNELS, fs=fs, use_car=use_car, use_ica=use_ica
    )
    epochs = resample_and_epoch(clean_uv, fs=fs, target_fs=250.0, epoch_sec=4.0, overlap=0.5, ptp_thresh_uv=300.0)
    feats = extract_epoch_features(epochs)
    return epochs.astype(np.float16), feats


def build_raw_dsp_cache(data_dir, cache_dir, rebuild=False, n_jobs=6, use_car=True, use_ica=True):
    paths = {k: os.path.join(cache_dir, k) for k in (EPOCHS_FILE, FEATURES_FILE, METADATA_FILE)}
    if not rebuild and all(os.path.exists(p) for p in paths.values()):
        print(f"[Raw-DSP Cache] Reusing existing cache in {cache_dir}")
        return paths

    df = load_participants(data_dir)
    set_paths = [
        os.path.join(data_dir, sid, "eeg", f"{sid}_task-eyesclosed_eeg.set")
        for sid in df["participant_id"]
    ]
    missing = [p for p in set_paths if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)}/88 raw EEG recordings, e.g. {missing[0]}")

    t0 = time.time()
    os.makedirs(cache_dir, exist_ok=True)
    print(f"[Raw-DSP Cache] Filtering 88 Raw EEG recordings (Notch+BP+CAR={use_car}+FastICA={use_ica}, n_jobs={n_jobs})...")
    parts = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_preprocess_one_raw_subject)(p, use_car=use_car, use_ica=use_ica) for p in set_paths
    )
    counts = [len(ep) for ep, _ in parts]
    meta = pd.DataFrame({
        "participant_id": np.repeat(df["participant_id"].values, counts),
        "y": np.repeat(df["Group"].map(GROUP_TO_ID).values, counts),
        "Group": np.repeat(df["Group"].map(GROUP_TO_NAME).values, counts),
        "MMSE": np.repeat(df["MMSE"].values, counts),
    })
    features = np.concatenate([f for _, f in parts])
    pd.DataFrame(features, columns=get_feature_names()).to_parquet(paths[FEATURES_FILE], index=False)
    meta.to_csv(paths[METADATA_FILE], index=False, lineterminator="\n")

    out = np.lib.format.open_memmap(
        paths[EPOCHS_FILE], mode="w+", dtype=np.float16, shape=(sum(counts),) + parts[0][0].shape[1:]
    )
    start = 0
    for i, n in enumerate(counts):
        out[start : start + n] = parts[i][0]
        parts[i] = None
        start += n
    out.flush()
    print(f"[Raw-DSP Cache] Built {len(meta):,} epochs across 88 subjects in {time.time() - t0:.1f}s")
    return paths


def _make_baselines():
    return {
        "Logistic Regression": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=SEED)
        ),
        "SVM (RBF)": lambda: make_pipeline(
            StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, cache_size=500, random_state=SEED)
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=180, max_depth=12, min_samples_leaf=8, class_weight="balanced_subsample", n_jobs=1, random_state=SEED
        ),
    }


def _metrics_3c(y_true, probs):
    pred = probs.argmax(axis=1)
    rec = recall_score(y_true, pred, labels=[0, 1, 2], average=None) * 100.0
    return {
        "acc": round(float(accuracy_score(y_true, pred) * 100.0), 2),
        "bal_acc": round(float(balanced_accuracy_score(y_true, pred) * 100.0), 2),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro") * 100.0), 2),
        "macro_auc": round(float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")), 4),
        "recall_ad": round(float(rec[0]), 1),
        "recall_ftd": round(float(rec[1]), 1),
        "recall_cn": round(float(rec[2]), 1),
    }


def _metrics_bin(y_true, p_pos):
    pred = (p_pos >= 0.5).astype(int)
    return {
        "acc": round(float(accuracy_score(y_true, pred) * 100.0), 2),
        "bal_acc": round(float(balanced_accuracy_score(y_true, pred) * 100.0), 2),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro") * 100.0), 2),
        "roc_auc": round(float(roc_auc_score(y_true, p_pos)), 4),
    }


def _fit_one_baseline_fold(name, X, y_ep, grp, tr_s, te_s, is_binary=False):
    tr_i = np.where(np.isin(grp, tr_s))[0]
    te_i = np.where(np.isin(grp, te_s))[0]
    if name == "SVM (RBF)":
        tr_i = tr_i[::8]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        probs = _make_baselines()[name]().fit(X[tr_i], y_ep[tr_i]).predict_proba(X[te_i])
    subj_probs = np.stack([probs[grp[te_i] == s].mean(axis=0) for s in te_s])
    return subj_probs[:, 1] if is_binary else subj_probs


def evaluate_4_models_on_cache(cache_dir, subj_folds_3c_ids, subj_folds_ac_ids, device, n_jobs=5):
    meta = pd.read_csv(os.path.join(cache_dir, METADATA_FILE))
    X = pd.read_parquet(os.path.join(cache_dir, FEATURES_FILE)).values.astype(np.float32)
    feat = extract_or_load_hyperbrainnet_features(cache_dir, rebuild=False, verbose=True, n_jobs=n_jobs)

    subjs = feat["subjs"]
    s2i = {s: i for i, s in enumerate(subjs)}
    subj_y = feat["subj_y"]
    n_subj = len(subjs)
    grp = meta["participant_id"].values
    y_ep = meta["y"].values

    res_3c, res_ac, res_dem = {}, {}, {}

    # 1. 3 Baselines (3-class + Dem vs CN derived + AD vs CN binary)
    ac_mask_ep = (y_ep == 0) | (y_ep == 2)
    X_ac = X[ac_mask_ep]
    y_ep_ac = (y_ep[ac_mask_ep] == 0).astype(int)
    grp_ac = grp[ac_mask_ep]
    ac_subj_mask = (subj_y == 0) | (subj_y == 2)
    y_subj_ac = (subj_y[ac_subj_mask] == 0).astype(int)

    for name in ("Logistic Regression", "SVM (RBF)", "Random Forest"):
        t0 = time.time()
        fold_out_3c = Parallel(n_jobs=n_jobs)(
            delayed(_fit_one_baseline_fold)(name, X, y_ep, grp, tr_s, te_s, False)
            for tr_s, te_s in subj_folds_3c_ids
        )
        oof_3c = np.zeros((n_subj, 3), dtype=np.float32)
        for (_, te_s), p in zip(subj_folds_3c_ids, fold_out_3c):
            for idx_k, sid in enumerate(te_s):
                oof_3c[s2i[sid]] = p[idx_k]
        res_3c[name] = _metrics_3c(subj_y, oof_3c)
        res_dem[name] = _metrics_bin((subj_y != 2).astype(int), 1.0 - oof_3c[:, 2])

        fold_out_ac = Parallel(n_jobs=n_jobs)(
            delayed(_fit_one_baseline_fold)(name, X_ac, y_ep_ac, grp_ac, tr_s, te_s, True)
            for tr_s, te_s in subj_folds_ac_ids
        )
        oof_ac = np.zeros(n_subj, dtype=np.float32)
        for (_, te_s), p in zip(subj_folds_ac_ids, fold_out_ac):
            for idx_k, sid in enumerate(te_s):
                oof_ac[s2i[sid]] = p[idx_k]
        res_ac[name] = _metrics_bin(y_subj_ac, oof_ac[ac_subj_mask])
        print(f"  [{name:20s}] ({time.time()-t0:.1f}s) | 3C Acc={res_3c[name]['acc']:.2f}%, AUC={res_3c[name]['macro_auc']:.4f} | AD-CN Acc={res_ac[name]['acc']:.2f}%, AUC={res_ac[name]['roc_auc']:.4f}")

    # 2. HyperBrainNet (3-class + AD vs CN)
    t0 = time.time()
    oo_p1 = np.zeros((n_subj, 3), dtype=np.float32)
    oo_p2 = np.zeros((n_subj, 3), dtype=np.float32)
    for fi, (tr_s, te_s) in enumerate(subj_folds_3c_ids):
        tr = np.array(sorted(s2i[s] for s in tr_s))
        te = np.array(sorted(s2i[s] for s in te_s))
        ytr = subj_y[tr]
        dm_tr = ytr != 2
        oo_p1[te] = train_pillar1_fold(
            feat, tr, te, n_out=3, n_seeds=3, epochs=45, seed_base=42 + fi * 100, device=device, collect_logs=False
        )[0]
        pd_te = train_pillar2_axis_fold(
            feat["dem_branches"], tr, (ytr != 2).astype(np.float32), te,
            mode="bayes_2to1", n_seeds=5, epochs=110, seed_base=42 + fi * 100, device=device, collect_logs=False
        )[0]
        pa_te = train_pillar2_axis_fold(
            feat["af_branches"], tr[dm_tr], (ytr[dm_tr] == 0).astype(np.float32), te,
            mode="pos_weight", n_seeds=5, epochs=110, seed_base=542 + fi * 100, device=device, collect_logs=False
        )[0]
        oo_p2[te] = chain_exact_3class(pd_te, pa_te)

    oo_fused = 0.5 * oo_p1 + 0.5 * oo_p2
    res_3c["Pillar I (BrainNetCNN)"] = _metrics_3c(subj_y, oo_p1)
    res_3c["Pillar II (MS-RDCNet-CSD)"] = _metrics_3c(subj_y, oo_p2)
    res_3c["HyperBrainNet (DL)"] = _metrics_3c(subj_y, oo_fused)
    res_dem["HyperBrainNet (DL)"] = _metrics_bin((subj_y != 2).astype(int), 1.0 - oo_fused[:, 2])

    crop_y_ac = (feat["crop_y"] == 0).astype(np.float32)
    oo_p1_ac = np.zeros(n_subj, dtype=np.float32)
    oo_p2_ac = np.zeros(n_subj, dtype=np.float32)
    for fi, (tr_s, te_s) in enumerate(subj_folds_ac_ids):
        tr = np.array(sorted(s2i[s] for s in tr_s))
        te = np.array(sorted(s2i[s] for s in te_s))
        oo_p1_ac[te] = train_pillar1_fold(
            feat, tr, te, n_out=1, y_crop_override=crop_y_ac,
            n_seeds=3, epochs=45, seed_base=900 + fi * 100, device=device, collect_logs=False
        )[0]
        oo_p2_ac[te] = train_pillar2_axis_fold(
            feat["dem_branches"], tr, (subj_y[tr] == 0).astype(np.float32), te,
            mode="pos_weight", n_seeds=5, epochs=110, seed_base=900 + fi * 100, device=device, collect_logs=False
        )[0]
    oo_fused_ac = 0.5 * oo_p1_ac + 0.5 * oo_p2_ac
    res_ac["Pillar I (BrainNetCNN)"] = _metrics_bin(y_subj_ac, oo_p1_ac[ac_subj_mask])
    res_ac["Pillar II (MS-RDCNet-CSD)"] = _metrics_bin(y_subj_ac, oo_p2_ac[ac_subj_mask])
    res_ac["HyperBrainNet (DL)"] = _metrics_bin(y_subj_ac, oo_fused_ac[ac_subj_mask])
    print(f"  [{'HyperBrainNet (DL)':20s}] ({time.time()-t0:.1f}s) | 3C Acc={res_3c['HyperBrainNet (DL)']['acc']:.2f}%, AUC={res_3c['HyperBrainNet (DL)']['macro_auc']:.4f} | AD-CN Acc={res_ac['HyperBrainNet (DL)']['acc']:.2f}%, AUC={res_ac['HyperBrainNet (DL)']['roc_auc']:.4f}")

    return {
        "n_epochs": int(len(meta)),
        "three_class_88": res_3c,
        "ad_vs_cn_65": res_ac,
        "dem_vs_cn_88": res_dem,
    }


def main():
    ap = argparse.ArgumentParser(description="Benchmark Self-Filtered Raw DSP vs Official Derivatives across all 4 models.")
    ap.add_argument("--data-dir", default=os.environ.get("DSP_DATA_DIR", "Data"))
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()

    device = torch.device(a.device) if a.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_cache = os.path.join(a.results_dir, "raw_dsp_cache")

    # 1. Derive exact same subject splits as Notebook 04 (from official derivatives metadata)
    deriv_meta = pd.read_csv(os.path.join(a.results_dir, METADATA_FILE))
    sgkf = StratifiedGroupKFold(n_splits=5)
    y_d = deriv_meta["y"].values
    g_d = deriv_meta["participant_id"].values
    folds_3c_ids = [
        (sorted(set(g_d[tr])), sorted(set(g_d[te])))
        for tr, te in sgkf.split(np.zeros((len(y_d), 1)), y_d, groups=g_d)
    ]
    ac_m = (y_d == 0) | (y_d == 2)
    y_dac = (y_d[ac_m] == 0).astype(int)
    g_dac = g_d[ac_m]
    folds_ac_ids = [
        (sorted(set(g_dac[tr])), sorted(set(g_dac[te])))
        for tr, te in StratifiedGroupKFold(n_splits=5).split(np.zeros((len(y_dac), 1)), y_dac, groups=g_dac)
    ]

    # 2. Build Raw-DSP cache (Notch 50Hz + Butterworth 0.5-45Hz + CAR + Auto FastICA on all 88 Raw files)
    build_raw_dsp_cache(a.data_dir, raw_cache, rebuild=a.rebuild, n_jobs=a.jobs, use_car=True, use_ica=True)
    extract_or_load_hyperbrainnet_features(raw_cache, rebuild=a.rebuild, verbose=True, n_jobs=a.jobs)

    # 3. Evaluate all 4 models identically on BOTH datasets using the EXACT same 5-fold subject splits
    print("\n=== [A] Evaluating 4 models on SELF-FILTERED RAW DSP (Notch + BP + CAR + FastICA) ===")
    raw_res = evaluate_4_models_on_cache(raw_cache, folds_3c_ids, folds_ac_ids, device=device, n_jobs=min(a.jobs, 5))

    print("\n=== [B] Evaluating 4 models on OFFICIAL OPENNEURO DERIVATIVES (for exact paired comparison) ===")
    deriv_res = evaluate_4_models_on_cache(a.results_dir, folds_3c_ids, folds_ac_ids, device=device, n_jobs=min(a.jobs, 5))

    report = {
        "protocol": "Exact paired Stratified Group 5-Fold CV (identical subject splits for Raw-DSP and Derivatives; 0% subject leakage)",
        "raw_dsp_pipeline": "Data/sub-0XX/eeg/*.set -> Notch 50 Hz (Q=30) -> Butterworth 4th-order 0.5-45 Hz SOS -> CAR -> Auto FastICA (15 comp, |r|>=0.65 vs Fp1/Fp2, max 2) -> Resample 250 Hz + 4s 50% epoching (PTP<=300 uV)",
        "derivatives_pipeline": "Data/derivatives/sub-0XX/eeg/*.set (Miltiadous et al. 2023: Butterworth 0.5-45 Hz + A1-A2 re-ref + ASR + RunICA/ICLabel) -> Resample 250 Hz + 4s 50% epoching (PTP<=300 uV)",
        "device": device.type,
        "self_filtered_raw_dsp": raw_res,
        "official_derivatives": deriv_res,
    }
    out_path = os.path.join(a.results_dir, OUT_FILE)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"\nSaved paired Raw-DSP vs Derivatives audit to {out_path}")


if __name__ == "__main__":
    main()
