"""
Load the per-fold HyperBrainNet checkpoints in `models/` and predict subject-level probabilities.

    from src.inference import load_checkpoint, predict_3class
    ckpt = load_checkpoint("models/hyperbrainnet_3class_fold0.pt")
    p1, p2, fused = predict_3class(ckpt, feat_dict, subject_indices)

Checkpoints written before all seeds were saved hold only the first seed ("state_dict"); they still
load, but their predictions differ from the reported 3-seed / 5-seed ensembles (see `n_seeds`).
"""

import numpy as np
import torch
import torch.nn.functional as F

from src.hyperbrainnet import (
    BrainNetRDCModel, _agg_tta_probs, _compute_electrode_saliency, chain_exact_3class, unpack_axis_state,
)


def load_checkpoint(path):
    """Read a checkpoint on CPU without executing arbitrary pickled code."""
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:  # numpy < 2
        from numpy.core.multiarray import _reconstruct
    # Older checkpoints store the scalers as numpy arrays, which weights_only=True rejects by default.
    legacy_types = [
        (_reconstruct, "numpy._core.multiarray._reconstruct"),
        (_reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray, np.dtype, type(np.dtype(np.float32)), type(np.dtype(np.float64)),
    ]
    with torch.serialization.safe_globals(legacy_types):
        return torch.load(path, map_location="cpu", weights_only=True)


def _states(part):
    return part["state_dicts"] if "state_dicts" in part else [part["state_dict"]]


def n_seeds(part):
    """Number of ensemble members stored for one pillar/axis of a checkpoint."""
    return len(_states(part))


def _scaled(values, mean, std, scale=1.0):
    mean, std = np.asarray(mean), np.asarray(std)
    return torch.tensor(np.clip((values - mean) / std, -5, 5) / scale, dtype=torch.float32)


def _pillar1_inputs(part, feat_dict, rows):
    M, vs, vd = (feat_dict[k][rows] for k in ("M_conn", "v_stat", "v_dyn"))
    return (
        _scaled(M, part["mu_m"], part["sd_m"]),
        _scaled(vs, part["mu_s"], part["sd_s"], np.sqrt(vs.shape[1])),
        _scaled(vd, part["mu_d"], part["sd_d"], np.sqrt(vd.shape[1])),
    )


def _pillar1_models(part, inputs, n_out):
    for state in _states(part):
        model = BrainNetRDCModel(*(t.shape[1] for t in inputs), n_out=n_out)
        model.load_state_dict(state)
        yield model.eval()


def _axis_input(part, branches, subj_idx):
    return torch.cat([
        _scaled(np.nan_to_num(V, nan=0.0, posinf=0.0, neginf=0.0)[subj_idx], mu, sd, np.sqrt(V.shape[1]))
        for (_, V), (mu, sd) in zip(branches, part["scalers"])
    ], dim=1)


@torch.no_grad()
def predict_pillar1(part, feat_dict, subj_idx, n_out=3):
    """Pillar I: average over seeds, then 50/50 full recording vs. 9 crops (as in training)."""
    subj_idx = np.asarray(subj_idx)
    rows = np.isin(feat_dict["crop_sidx"], subj_idx)
    inputs = _pillar1_inputs(part, feat_dict, rows)
    preds = []
    for model in _pillar1_models(part, inputs, n_out):
        out = model(*inputs)
        preds.append((F.softmax(out, dim=-1) if n_out == 3 else out.squeeze(-1)).numpy())
    return _agg_tta_probs(
        np.mean(preds, axis=0), subj_idx, feat_dict["crop_sidx"][rows], feat_dict["crop_is_full"][rows],
        is_binary=(n_out == 1),
    )


@torch.no_grad()
def predict_pillar2_axis(part, branches, subj_idx):
    """Pillar II, one binary axis: sigmoid of the seed-averaged logit."""
    x = _axis_input(part, branches, subj_idx)
    logits = [unpack_axis_state(state, part["dims"])(x).numpy() for state in _states(part)]
    return (1.0 / (1.0 + np.exp(-np.mean(logits, axis=0)))).astype(np.float32)


def predict_3class(ckpt, feat_dict, subj_idx):
    """Return (pillar1, pillar2, fused) probabilities, columns AD / FTD / CN."""
    p1 = predict_pillar1(ckpt["pillar1"], feat_dict, subj_idx, n_out=3)
    p2 = chain_exact_3class(
        predict_pillar2_axis(ckpt["pillar2_dem"], feat_dict["dem_branches"], subj_idx),
        predict_pillar2_axis(ckpt["pillar2_af"], feat_dict["af_branches"], subj_idx),
    )
    return p1, p2, 0.5 * p1 + 0.5 * p2


def predict_ad_cn(ckpt, feat_dict, subj_idx):
    """Return (pillar1, pillar2, fused) P(AD) for the AD vs CN checkpoints."""
    p1 = predict_pillar1(ckpt["pillar1"], feat_dict, subj_idx, n_out=1)
    p2 = predict_pillar2_axis(ckpt["pillar2"], feat_dict["dem_branches"], subj_idx)
    return p1, p2, 0.5 * p1 + 0.5 * p2


def explain_pillar1(part, feat_dict, subj_idx, n_out=3):
    """
    Electrode saliency of Pillar I on the full recordings of `subj_idx` (Gradient x Input on the 19x19
    connectivity tensor, the method of the report). Returns (n_seeds, n_out, 19) in STD_CHANNELS order,
    each map scaled to a maximum of 1. The report uses the first seed only; the spread over seeds shows
    how stable a map is.
    """
    rows = np.isin(feat_dict["crop_sidx"], np.asarray(subj_idx)) & (feat_dict["crop_is_full"] == 1)
    inputs = _pillar1_inputs(part, feat_dict, rows)
    targets = range(n_out) if n_out > 1 else [None]
    with torch.enable_grad():
        return np.stack([
            [_compute_electrode_saliency(model, *inputs, target_class=c) for c in targets]
            for model in _pillar1_models(part, inputs, n_out)
        ])


@torch.no_grad()
def explain_pillar2_axis(part, branches, subj_idx):
    """Branch attention of one Pillar II axis, averaged over seeds and subjects: {branch name: weight}."""
    x = _axis_input(part, branches, subj_idx)
    weights = [
        unpack_axis_state(state, part["dims"])(x, return_attn=True)[1].mean(0).numpy() for state in _states(part)
    ]
    return {name: float(w) for (name, _), w in zip(branches, np.mean(weights, axis=0))}


def explain_3class(ckpt, feat_dict, subj_idx):
    """XAI of a 3-class checkpoint: saliency per class (AD / FTD / CN) and attention of both axes."""
    return {
        "saliency": explain_pillar1(ckpt["pillar1"], feat_dict, subj_idx, n_out=3),
        "attention": {
            "Dem vs CN": explain_pillar2_axis(ckpt["pillar2_dem"], feat_dict["dem_branches"], subj_idx),
            "AD vs FTD": explain_pillar2_axis(ckpt["pillar2_af"], feat_dict["af_branches"], subj_idx),
        },
    }


def explain_ad_cn(ckpt, feat_dict, subj_idx):
    """XAI of an AD vs CN checkpoint: one saliency map (AD logit) and the attention of its axis."""
    return {
        "saliency": explain_pillar1(ckpt["pillar1"], feat_dict, subj_idx, n_out=1),
        "attention": {"AD vs CN": explain_pillar2_axis(ckpt["pillar2"], feat_dict["dem_branches"], subj_idx)},
    }
