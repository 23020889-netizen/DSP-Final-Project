"""
Multi-protocol check of the 4 models on the 3-class task (AD / FTD / CN, 88 subjects):

  - repeated 5-fold CV: subject-level StratifiedKFold(5, shuffle=True, random_state=r), r = 0..4,
    for the 3 baselines, both HyperBrainNet pillars and their 50/50 fusion, all on the same splits;
  - LOSO-88: Pillar II (default), plus Pillar I and the fused HyperBrainNet with --loso-full.

Same hyper-parameters as notebook 04 (keep BASELINES in sync with its section 4.3).
Writes results/multiprotocol_audit.json, which notebook 04 copies into ml_dl_stats_summary.json.
Finished jobs are kept in results/multiprotocol_cache/, so an interrupted run resumes.

Command line:  python -m src.multiprotocol [--jobs 4] [--loso-full]
CPU, 3 workers: about 45 minutes without --loso-full, which trains 88 more Pillar I folds.
"""

import argparse
import hashlib
import json
import os
import platform
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.epoch_cache import FEATURES_FILE, METADATA_FILE, build_epoch_cache
from src.hyperbrainnet import chain_exact_3class, train_pillar1_fold, train_pillar2_axis_fold
from src.multiscale_features import extract_or_load_hyperbrainnet_features

AUDIT_FILE = "multiprotocol_audit.json"
SEED = 42
N_REPEATS, N_SPLITS = 5, 5
N_SEEDS_P1, N_SEEDS_P2 = 3, 5
P1_EPOCHS, P2_EPOCHS = 45, 110
HBN, PILLAR1, PILLAR2 = "HyperBrainNet (DL)", "Pillar I (BrainNetCNN)", "Pillar II (MS-RDCNet-CSD)"

BASELINES = {
    "Logistic Regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=SEED)),
    "SVM (RBF)": lambda: make_pipeline(
        StandardScaler(), SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True,
                              cache_size=500, random_state=SEED)),
    "Random Forest": lambda: RandomForestClassifier(
        n_estimators=180, max_depth=12, min_samples_leaf=8, class_weight="balanced_subsample",
        n_jobs=1, random_state=SEED),
}
EPOCH_STEP = {"SVM (RBF)": 8}  # the SVM is fitted on every 8th training epoch


def load_multiprotocol_audit(results_dir):
    """Return the saved audit, or None (with a hint) if the protocols have not been run."""
    path = os.path.join(results_dir, AUDIT_FILE)
    if not os.path.exists(path):
        print(f"[Multi-protocol] {AUDIT_FILE} not found: run `python -m src.multiprotocol` to create it.")
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def subject_metrics(y, probs):
    pred = probs.argmax(axis=1)
    recall = recall_score(y, pred, labels=[0, 1, 2], average=None) * 100.0
    return {
        "acc": accuracy_score(y, pred) * 100.0,
        "bal_acc": balanced_accuracy_score(y, pred) * 100.0,
        "macro_f1": f1_score(y, pred, average="macro") * 100.0,
        "macro_auc": roc_auc_score(y, probs, multi_class="ovr", average="macro"),
        "recall_ad": recall[0], "recall_ftd": recall[1], "recall_cn": recall[2],
    }


def _rounded(metrics):
    return {k: round(float(v), 4 if "auc" in k else 2) for k, v in metrics.items()}


def summarize_repeats(y, probs_per_repeat):
    per_repeat = [subject_metrics(y, p) for p in probs_per_repeat]
    return {
        "mean": _rounded({k: np.mean([m[k] for m in per_repeat]) for k in per_repeat[0]}),
        "sd": _rounded({k: np.std([m[k] for m in per_repeat], ddof=1) for k in per_repeat[0]}),
        "per_repeat": [_rounded(m) for m in per_repeat],
    }


# ── One job = one model on one train/test split; returns subject-level test probabilities ──────────
def _fit_baseline(name, X, y_epoch, epoch_subj, te):
    is_te = np.isin(epoch_subj, te)
    tr_i, te_i = np.where(~is_te)[0][::EPOCH_STEP.get(name, 1)], np.where(is_te)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        probs = BASELINES[name]().fit(X[tr_i], y_epoch[tr_i]).predict_proba(X[te_i])
    return np.stack([probs[epoch_subj[te_i] == s].mean(axis=0) for s in te])


def _fit_pillar1(feat, tr, te, seed_base, device):
    return train_pillar1_fold(feat, tr, te, n_out=3, n_seeds=N_SEEDS_P1, epochs=P1_EPOCHS,
                              seed_base=seed_base, device=device, collect_logs=False)[0]


def _fit_pillar2(feat, tr, te, seed_base, device):
    y = feat["subj_y"]
    dem = tr[y[tr] != 2]
    common = dict(n_seeds=N_SEEDS_P2, epochs=P2_EPOCHS, device=device, collect_logs=False)
    p_dem = train_pillar2_axis_fold(feat["dem_branches"], tr, (y[tr] != 2).astype(np.float32), te,
                                    mode="bayes_2to1", seed_base=seed_base, **common)[0]
    p_af = train_pillar2_axis_fold(feat["af_branches"], dem, (y[dem] == 0).astype(np.float32), te,
                                   mode="pos_weight", seed_base=seed_base + 500, **common)[0]
    return chain_exact_3class(p_dem, p_af)


def _run_job(path, model, tr, te, seed_base, feat, X, y_epoch, epoch_subj, device, single_thread):
    if os.path.exists(path):
        return
    if single_thread:
        torch.set_num_threads(1)
    if model == PILLAR1:
        probs = _fit_pillar1(feat, tr, te, seed_base, device)
    elif model == PILLAR2:
        probs = _fit_pillar2(feat, tr, te, seed_base, device)
    else:
        probs = _fit_baseline(model, X, y_epoch, epoch_subj, te)
    tmp = path + ".tmp.npy"
    np.save(tmp, probs)
    os.replace(tmp, path)  # an interrupted run never leaves a half-written result


def _slug(model):
    return "".join(c if c.isalnum() else "_" for c in model.lower())


def run_protocols(results_dir, n_jobs=1, loso_full=False, device=None, gpu_jobs=3):
    t0 = time.time()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feat = extract_or_load_hyperbrainnet_features(results_dir)
    X = pd.read_parquet(os.path.join(results_dir, FEATURES_FILE)).values.astype(np.float32)
    meta = pd.read_csv(os.path.join(results_dir, METADATA_FILE))
    y = feat["subj_y"]
    n_subj = len(y)
    epoch_subj = meta["participant_id"].map({s: i for i, s in enumerate(feat["subjs"])}).values

    config = {
        "n_repeats": N_REPEATS, "n_splits": N_SPLITS, "split_random_states": list(range(N_REPEATS)),
        "n_seeds_pillar1": N_SEEDS_P1, "n_seeds_pillar2": N_SEEDS_P2,
        "epochs_pillar1": P1_EPOCHS, "epochs_pillar2": P2_EPOCHS, "svm_epoch_step": EPOCH_STEP["SVM (RBF)"],
        "device": device.type, "torch": torch.__version__, "scikit_learn": sklearn.__version__,
        "python": platform.python_version(),
    }
    # Results are only reused for the same data, settings and library versions.
    digest = hashlib.sha1(json.dumps(config, sort_keys=True).encode())
    for arr in (X, feat["M_conn"], *(V for _, V in feat["dem_branches"] + feat["af_branches"])):
        digest.update(np.ascontiguousarray(arr).tobytes())
    cache = os.path.join(results_dir, "multiprotocol_cache", digest.hexdigest()[:12])
    os.makedirs(cache, exist_ok=True)

    splits = {f"rep{r}_fold{k}": (tr, te, SEED + k * 100)
              for r in range(N_REPEATS)
              for k, (tr, te) in enumerate(StratifiedKFold(N_SPLITS, shuffle=True, random_state=r).split(y, y))}
    loso = {f"loso_{i:02d}": (np.delete(np.arange(n_subj), i), np.array([i]), SEED) for i in range(n_subj)}
    loso_models = [PILLAR1, PILLAR2] if loso_full else [PILLAR2]

    def path_of(model, split):
        return os.path.join(cache, f"{_slug(model)}__{split}.npy")

    jobs = [(m, s, v) for m in (PILLAR1, PILLAR2, *BASELINES) for s, v in splits.items()]
    jobs += [(m, s, v) for m in loso_models for s, v in loso.items()]
    todo = [j for j in jobs if not os.path.exists(path_of(j[0], j[1]))]
    print(f"[Multi-protocol] device={device}, {len(todo)}/{len(jobs)} jobs to run, cache: {cache}", flush=True)

    def launch(batch, workers):
        Parallel(n_jobs=workers, batch_size=1, verbose=5)(
            delayed(_run_job)(path_of(m, s), m, tr, te, seed_base, feat, X, y[epoch_subj], epoch_subj,
                              device, workers > 1)
            for m, s, (tr, te, seed_base) in batch
        )

    # Several tiny-network workers (default 3) keep a laptop GPU in P0 boost without exceeding VRAM.
    nn_workers = max(1, gpu_jobs) if device.type == "cuda" else n_jobs
    launch([j for j in todo if j[0] not in BASELINES], nn_workers)
    launch([j for j in todo if j[0] in BASELINES], n_jobs)

    def collect(model, split_names, split_map):
        probs = np.zeros((n_subj, 3))
        for s in split_names:
            probs[split_map[s][1]] = np.load(path_of(model, s))
        return probs / probs.sum(axis=1, keepdims=True)

    rep = {m: [collect(m, [f"rep{r}_fold{k}" for k in range(N_SPLITS)], splits) for r in range(N_REPEATS)]
           for m in (*BASELINES, PILLAR1, PILLAR2)}
    rep[HBN] = [0.5 * a + 0.5 * b for a, b in zip(rep[PILLAR1], rep[PILLAR2])]
    lo = {m: collect(m, list(loso), loso) for m in loso_models}
    if loso_full:
        lo[HBN] = 0.5 * lo[PILLAR1] + 0.5 * lo[PILLAR2]

    audit = {
        "config": config,
        "repeated_5x5_cv": {m: summarize_repeats(y, p) for m, p in rep.items()},
        "loso_88": {m: _rounded(subject_metrics(y, p)) for m, p in lo.items()},
    }
    out = os.path.join(results_dir, AUDIT_FILE)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(f"\n5x5 repeated CV (mean ± SD over {N_REPEATS} repeats)")
    for m, res in audit["repeated_5x5_cv"].items():
        a, s = res["mean"], res["sd"]
        print(f"  {m:26s} Acc {a['acc']:.2f} ± {s['acc']:.2f}% | BalAcc {a['bal_acc']:.2f}% | "
              f"F1 {a['macro_f1']:.2f}% | AUC {a['macro_auc']:.4f} ± {s['macro_auc']:.4f} | FTD {a['recall_ftd']:.1f}%")
    print("LOSO-88")
    for m, a in audit["loso_88"].items():
        print(f"  {m:26s} Acc {a['acc']:.2f}% | BalAcc {a['bal_acc']:.2f}% | F1 {a['macro_f1']:.2f}% | "
              f"AUC {a['macro_auc']:.4f} | FTD {a['recall_ftd']:.1f}%")
    print(f"Saved {out} ({(time.time() - t0) / 60:.1f} min)")
    return audit


def main():
    ap = argparse.ArgumentParser(description="Repeated 5-fold CV and LOSO for the 4 models.")
    ap.add_argument("--data-dir", default=os.environ.get("DSP_DATA_DIR", "Data"))
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--gpu-jobs", type=int, default=3, help="concurrent workers sharing one CUDA device")
    ap.add_argument("--loso-full", action="store_true", help="also run LOSO for Pillar I and the fused model")
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    a = ap.parse_args()
    build_epoch_cache(a.data_dir, a.results_dir)
    run_protocols(a.results_dir, n_jobs=a.jobs, loso_full=a.loso_full,
                  device=torch.device(a.device) if a.device else None, gpu_jobs=a.gpu_jobs)


if __name__ == "__main__":
    main()
