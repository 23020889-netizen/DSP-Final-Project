"""
Zero-Leakage Multi-Scale Neurophysiological EEG Feature & Brain-Connectome Extractor
for HyperBrainNet (OpenNeuro ds004504, 88 subjects, 19 channels 10-20 @ 250 Hz).

Every single operation is strictly per-subject independent (0% cross-subject normalization,
0% clinical metadata such as MMSE/Age/Gender), ensuring mathematically 0% data leakage.

Extracts and caches to `results/hyperbrainnet_features_cache.npz`:
  1. Pillar I (Mesoscale Multi-Crop BrainNetCNN, 880 views = 88 subj x [1 full + 9 55%-crops]):
     - M_conn (880, 28, 19, 19): 7 A1-A2 Log-Euc SPD + 5 Surface Laplacian CSD Log-Euc SPD
       + 6 Coherence + 3 slow A1-A2 AEC + 3 slow CSD AEC + 4 slow dFC Edge-Coh MAD
     - v_stat (880, 427): Epoch-275 Median (275) + Surface Laplacian CSD RelBP Median (152)
     - v_dyn  (880, 1267): Epoch-275 MAD (275) + CSD RelBP MAD (152) + 34s dFC Graph MAD (840)
  2. Pillar II (Macroscale Dual-Axis MS-RDCNet-CSD, 88 subjects):
     - Axis 1 (Dem vs CN — 6 branches): A1-A2 SPD (7B), CSD-Laplacian SPD (7B), CAR Microstates (222),
       Coherence (6B), AEC+Copula (6B), Static Spec+Dist+Comp+CSD
     - Axis 2 (AD vs FTD — 5 branches): 16s & 34s dFC Graph Metastability (MAD/IQR),
       Slow-Band dFC Edge Metastability (Coh/AEC MAD), Spectral+Complexity MAD,
       Slow Riemannian SPD (Delta+Broad), Slow Copula+AEC+Coh (Delta+Theta)
"""

import os
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import eigh

STD_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]
CH_IDX = {c: i for i, c in enumerate(STD_CHANNELS)}

LOBES = {
    "Frontal":   [CH_IDX[c] for c in ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"]],
    "Temporal":  [CH_IDX[c] for c in ["T3", "T4", "T5", "T6"]],
    "Central":   [CH_IDX[c] for c in ["C3", "C4", "Cz"]],
    "Parietal":  [CH_IDX[c] for c in ["P3", "P4", "Pz"]],
    "Occipital": [CH_IDX[c] for c in ["O1", "O2"]],
    "Left":      [CH_IDX[c] for c in ["Fp1", "F3", "F7", "C3", "T3", "P3", "T5", "O1"]],
    "Right":     [CH_IDX[c] for c in ["Fp2", "F4", "F8", "C4", "T4", "P4", "T6", "O2"]],
}
LOBE_LIST = ["Frontal", "Temporal", "Central", "Parietal", "Occipital"]

BRAINNET_CH_NAMES = [
    "A1A2-SPD Delta", "A1A2-SPD Theta1", "A1A2-SPD Theta2", "A1A2-SPD Alpha1",
    "A1A2-SPD Alpha2", "A1A2-SPD Beta1", "A1A2-SPD Broad",
    "CSD-SPD Delta", "CSD-SPD Theta1", "CSD-SPD Alpha2", "CSD-SPD Beta1", "CSD-SPD Broad",
    "Coh Delta", "Coh Theta1", "Coh Theta2", "Coh Alpha1", "Coh Alpha2", "Coh Beta1",
    "A1A2-AEC Delta", "A1A2-AEC Theta1", "A1A2-AEC Theta2",
    "CSD-AEC Delta", "CSD-AEC Theta1", "CSD-AEC Theta2",
    "dFC-Coh-MAD Delta", "dFC-Coh-MAD Theta1", "dFC-Coh-MAD Theta2", "dFC-Coh-MAD Alpha1",
]

SUBBANDS = [
    ("Delta",  0.5,  4.0),  # 0
    ("Theta1", 4.0,  6.0),  # 1
    ("Theta2", 6.0,  8.0),  # 2
    ("Alpha1", 8.0, 10.0),  # 3
    ("Alpha2", 10.0, 13.0), # 4
    ("Beta1",  13.0, 20.0), # 5
    ("Beta2",  20.0, 30.0), # 6
    ("Gamma",  30.0, 45.0), # 7
    ("Broad",  0.5, 45.0),  # 8
]

# Standard 10-20 3D unit-sphere coordinates for Hjorth Surface Laplacian (CSD)
_POS_1020 = {
    "Fp1": (-0.31,  0.95, 0.00), "Fp2": ( 0.31,  0.95, 0.00),
    "F7":  (-0.81,  0.59, 0.00), "F3":  (-0.55,  0.67, 0.50), "Fz": ( 0.00,  0.71, 0.71),
    "F4":  ( 0.55,  0.67, 0.50), "F8":  ( 0.81,  0.59, 0.00),
    "T3":  (-1.00,  0.00, 0.00), "C3":  (-0.71,  0.00, 0.71), "Cz": ( 0.00,  0.00, 1.00),
    "C4":  ( 0.71,  0.00, 0.71), "T4":  ( 1.00,  0.00, 0.00),
    "T5":  (-0.81, -0.59, 0.00), "P3":  (-0.55, -0.67, 0.50), "Pz": ( 0.00, -0.71, 0.71),
    "P4":  ( 0.55, -0.67, 0.50), "T6":  ( 0.81, -0.59, 0.00),
    "O1":  (-0.31, -0.95, 0.00), "O2":  ( 0.31, -0.95, 0.00),
}
_coords = np.array([_POS_1020[c] for c in STD_CHANNELS], dtype=np.float64)
_coords /= np.linalg.norm(_coords, axis=1, keepdims=True)
_dist = np.linalg.norm(_coords[:, None, :] - _coords[None, :, :], axis=-1)

L_CSD = np.eye(19, dtype=np.float32)
for _i in range(19):
    _nbrs = np.argsort(_dist[_i])[1:5]
    _w = 1.0 / (_dist[_i, _nbrs] + 1e-6)
    _w /= _w.sum()
    L_CSD[_i, _nbrs] = -_w.astype(np.float32)

L_CAR = (np.eye(19) - np.ones((19, 19)) / 19.0).astype(np.float32)

# Precomputed vectorized regional graph averaging matrix (16, 361)
_REG_W = np.zeros((16, 19, 19), dtype=np.float32)
_ri = 0
for _i in range(5):
    for _j in range(_i, 5):
        _ii, _jj = LOBES[LOBE_LIST[_i]], LOBES[LOBE_LIST[_j]]
        if _i == _j:
            for _a in range(len(_ii)):
                for _b in range(_a + 1, len(_ii)):
                    _REG_W[_ri, _ii[_a], _ii[_b]] = 1.0
        else:
            for _a in _ii:
                for _b in _jj:
                    _REG_W[_ri, _a, _b] = 1.0
        if _REG_W[_ri].sum() > 0:
            _REG_W[_ri] /= _REG_W[_ri].sum()
        _ri += 1
for _a in LOBES["Left"]:
    for _b in LOBES["Right"]:
        _REG_W[15, _a, _b] = 1.0
_REG_W[15] /= _REG_W[15].sum()
_REG_W_FLAT = _REG_W.reshape(16, 361)

FS = 250.0
N_T = 1000
WIN = np.hanning(N_T).astype(np.float32)
WIN_NORM = float(np.sum(WIN ** 2) * FS)
FREQS = np.fft.rfftfreq(N_T, d=1.0 / FS)
BM9 = [(FREQS >= f0) & (FREQS <= f1) for _, f0, f1 in SUBBANDS]
TOT_M = (FREQS >= 0.5) & (FREQS <= 45.0)
BIN_EDGES = np.arange(0.5, 45.5, 1.0)
TI, TJ = np.triu_indices(19)
SW = np.where(TI == TJ, 1.0, np.sqrt(2.0)).astype(np.float32)
TU = np.triu_indices(19, k=1)
SPD_ORIG_IDX = [0, 1, 2, 3, 4, 5, 8]  # 7 bands
SPD_CSD_IDX = [0, 1, 4, 5, 8]         # 5 bands


def _spd_logm(A):
    w, V = eigh(A)
    w = np.maximum(w, 1e-10)
    return (V * np.log(w)[None, :]) @ V.T


def _logm_batch(C_arr):
    w, V = np.linalg.eigh(C_arr)
    lw = np.log(np.maximum(w, 1e-8))
    return np.matmul(V * lw[:, None, :], np.swapaxes(V, -1, -2)).astype(np.float32)


def _graph_sum(M_8x19x19):
    diag = np.diagonal(M_8x19x19, axis1=1, axis2=2)
    ns = (M_8x19x19.sum(axis=2) - diag) / 18.0
    rc = M_8x19x19.reshape(8, 361) @ _REG_W_FLAT.T
    return np.concatenate([ns, rc], axis=1).ravel().astype(np.float32)


def _higuchi_fd(x, k_max=8):
    K, C, N = x.shape
    log_k = np.log(1.0 / np.arange(1, k_max + 1, dtype=np.float64))
    log_L = np.zeros((K, C, k_max), dtype=np.float64)
    for k in range(1, k_max + 1):
        Lk_sum = np.zeros((K, C), dtype=np.float64)
        for m in range(k):
            sub = x[:, :, m::k]
            n_pts = sub.shape[-1]
            if n_pts < 2:
                continue
            diffs = np.abs(np.diff(sub, axis=-1)).sum(axis=-1)
            norm = (N - 1.0) / (((n_pts - 1) * k) * k)
            Lk_sum += diffs * norm
        log_L[:, :, k - 1] = np.log(Lk_sum / k + 1e-12)
    xm = log_k.mean()
    dx = log_k - xm
    ym = log_L.mean(axis=-1, keepdims=True)
    return (np.sum((log_L - ym) * dx[None, None, :], axis=-1) / (np.sum(dx ** 2) + 1e-12)).astype(np.float32)


def _katz_fd(x):
    N = x.shape[-1] - 1
    L = np.sum(np.abs(np.diff(x, axis=-1)), axis=-1) + 1e-12
    d = np.max(np.abs(x - x[:, :, :1]), axis=-1) + 1e-12
    logN = np.log10(float(N))
    return (logN / (logN + np.log10(d / L) + 1e-12)).astype(np.float32)


def _perm_ent_m3(x):
    c01 = (x[:, :, :-2] < x[:, :, 1:-1]).astype(np.int8)
    c12 = (x[:, :, 1:-1] < x[:, :, 2:]).astype(np.int8)
    c02 = (x[:, :, :-2] < x[:, :, 2:]).astype(np.int8)
    code = (c01 << 2) | (c12 << 1) | c02
    n_v = float(code.shape[-1])
    ent = np.zeros(x.shape[:2], dtype=np.float64)
    for k in range(8):
        p = np.sum(code == k, axis=-1) / n_v
        m = p > 0
        ent[m] -= p[m] * np.log2(p[m])
    return (ent / np.log2(6.0)).astype(np.float32)


def _dispersion_entropy(x, c=5):
    mu = x.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True) + 1e-8
    z = (x - mu) / sd
    u = 1.0 / (1.0 + np.exp(-1.702 * np.clip(z, -6.0, 6.0)))
    sym = np.clip((u * c).astype(np.int8), 0, c - 1)
    pat = sym[:, :, :-1] * c + sym[:, :, 1:]
    n_v = float(pat.shape[-1])
    ent = np.zeros(x.shape[:2], dtype=np.float64)
    for k in range(c * c):
        p = np.sum(pat == k, axis=-1) / n_v
        m = p > 0
        ent[m] -= p[m] * np.log2(p[m])
    return (ent / np.log2(float(c * c))).astype(np.float32)


def _compute_microstate_dynamics(ep_car):
    """Polarity-invariant CAR Microstate GFP-peak spatial covariance (190) + switching dynamics (32)."""
    K = ep_car.shape[0]
    pick = np.linspace(0, K - 1, min(K, 60), dtype=int)
    x = ep_car[pick, :, ::2]  # (Ks, 19, 500) @ 125 Hz
    gfp = np.std(x, axis=1)
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    is_pk = (gfp[:, 1:-1] > gfp[:, :-2]) & (gfp[:, 1:-1] > gfp[:, 2:])
    pk_maps = np.transpose(xn[:, :, 1:-1], (0, 2, 1))[is_pk]
    if len(pk_maps) > 10:
        C_ms = (pk_maps.T @ pk_maps) / float(len(pk_maps))
        ms_cov_vec = C_ms[TI, TJ].astype(np.float32)
        dots = np.abs(np.sum(pk_maps[:-1] * pk_maps[1:], axis=-1))
        pk_diss = np.sqrt(np.maximum(2.0 - 2.0 * np.clip(dots, 0.0, 1.0), 0.0))
        pk_rate = is_pk.sum(axis=-1) / 4.0
        eig_ms = np.sort(np.linalg.eigvalsh(C_ms))[::-1][:8]
    else:
        ms_cov_vec = np.zeros(190, dtype=np.float32)
        pk_diss = np.array([0.0])
        pk_rate = np.array([0.0])
        eig_ms = np.zeros(8)

    stats = []
    for lag in (1, 4, 12):
        d_l = np.sqrt(np.maximum(
            2.0 - 2.0 * np.clip(np.abs(np.sum(xn[:, :, :-lag] * xn[:, :, lag:], axis=1)), 0.0, 1.0), 0.0
        ))
        stats.extend([
            float(np.median(d_l)), float(np.mean(d_l)),
            float(np.std(d_l)), float(np.percentile(d_l, 75) - np.percentile(d_l, 25)),
        ])
    stats.extend([
        float(np.median(gfp)), float(np.std(gfp)), float(np.percentile(gfp, 75) - np.percentile(gfp, 25)),
        float(np.median(pk_diss)), float(np.std(pk_diss)), float(np.percentile(pk_diss, 75) - np.percentile(pk_diss, 25)),
        float(np.median(pk_rate)), float(np.std(pk_rate)),
        float(eig_ms[:4].sum()),
        float(eig_ms[0] / (eig_ms.sum() + 1e-8)),
        float(eig_ms[1] / (eig_ms.sum() + 1e-8)),
        float(eig_ms[2] / (eig_ms.sum() + 1e-8)),
        *eig_ms.tolist(),
    ])
    return np.concatenate([ms_cov_vec, np.array(stats[:32], dtype=np.float32)])


def _block_connectivity(S_blk, P_blk):
    """Compute Coh, iCoh, AEC, Spearman-Copula (each 8x19x19) from precomputed S_blk (K,8,19,19) & P_blk (K,8,19)."""
    K = S_blk.shape[0]
    eps = 1e-10
    S_mean = S_blk.mean(axis=0)  # (8, 19, 19) complex
    dp = np.maximum(np.real(np.diagonal(S_mean, axis1=1, axis2=2)), eps)
    den = np.sqrt(dp[:, :, None] * dp[:, None, :]) + eps
    coh = np.clip((np.abs(S_mean) ** 2) / (dp[:, :, None] * dp[:, None, :] + eps), 0.0, 1.0).astype(np.float32)
    icoh = np.clip(np.abs(np.imag(S_mean)) / den, 0.0, 1.0).astype(np.float32)

    aec = np.zeros((8, 19, 19), dtype=np.float32)
    cop = np.zeros((8, 19, 19), dtype=np.float32)
    for b in range(8):
        np.fill_diagonal(coh[b], 1.0)
        np.fill_diagonal(icoh[b], 0.0)
        bp = np.log(P_blk[:, b, :] + eps)
        if K >= 4:
            bc = bp - bp.mean(axis=0, keepdims=True)
            bs = np.sqrt(np.sum(bc ** 2, axis=0, keepdims=True)) + eps
            corr = np.clip((bc.T @ bc) / (bs.T @ bs), -1.0, 1.0)
            rk = np.argsort(np.argsort(bp, axis=0), axis=0).astype(np.float32)
            rc = rk - rk.mean(axis=0, keepdims=True)
            rs = np.sqrt(np.sum(rc ** 2, axis=0, keepdims=True)) + eps
            scorr = np.clip((rc.T @ rc) / (rs.T @ rs), -1.0, 1.0)
        else:
            corr = np.eye(19)
            scorr = np.eye(19)
        np.fill_diagonal(corr, 1.0)
        np.fill_diagonal(scorr, 1.0)
        aec[b] = corr
        cop[b] = scorr
    return coh, icoh, aec, cop


def _extract_crop_tensors(S_orig, P_orig, S_csd, P_csd, f275_crop):
    """Fast per-crop extraction of M_conn (28,19,19), v_stat (427), v_dyn (1267)."""
    K = S_orig.shape[0]
    eps = 1e-10

    C_orig_m = np.real(S_orig[:, SPD_ORIG_IDX].mean(axis=0)).astype(np.float64)
    C_orig_m = 0.5 * (C_orig_m + np.swapaxes(C_orig_m, -1, -2))
    C_orig_m = 0.98 * (C_orig_m / (np.trace(C_orig_m, axis1=-2, axis2=-1)[:, None, None] + eps)) + 0.02 * (np.eye(19)[None] / 19.0)
    L_orig = _logm_batch(C_orig_m)

    C_csd_m = np.real(S_csd[:, SPD_CSD_IDX].mean(axis=0)).astype(np.float64)
    C_csd_m = 0.5 * (C_csd_m + np.swapaxes(C_csd_m, -1, -2))
    C_csd_m = 0.98 * (C_csd_m / (np.trace(C_csd_m, axis1=-2, axis2=-1)[:, None, None] + eps)) + 0.02 * (np.eye(19)[None] / 19.0)
    L_csd = _logm_batch(C_csd_m)

    S_m6 = S_orig[:, :6].mean(axis=0)
    dp6 = np.maximum(np.real(np.diagonal(S_m6, axis1=1, axis2=2)), eps)
    coh6 = np.clip((np.abs(S_m6) ** 2) / (dp6[:, :, None] * dp6[:, None, :] + eps), 0.0, 1.0).astype(np.float32)

    def _aec_bands(P_k8c, bands):
        out = np.zeros((len(bands), 19, 19), dtype=np.float32)
        for ib, b in enumerate(bands):
            lp = np.log(P_k8c[:, b, :] + eps)
            lc = lp - lp.mean(axis=0, keepdims=True)
            ls = np.sqrt(np.sum(lc ** 2, axis=0, keepdims=True)) + eps
            out[ib] = np.clip((lc.T @ lc) / (ls.T @ ls), -1.0, 1.0)
        return out

    aec_o3 = _aec_bands(P_orig, [0, 1, 2])
    aec_c3 = _aec_bands(P_csd, [0, 1, 2])

    blk_coh, blk_graph = [], []
    for st in range(0, max(1, K - 16 + 1), 8):
        ed = min(st + 16, K)
        if ed - st < 6:
            continue
        Sm = S_orig[st:ed, :8].mean(axis=0)
        dp = np.maximum(np.real(np.diagonal(Sm, axis1=1, axis2=2)), eps)
        cm = np.clip((np.abs(Sm) ** 2) / (dp[:, :, None] * dp[:, None, :] + eps), 0.0, 1.0)
        icm = np.clip(np.abs(np.imag(Sm)) / (np.sqrt(dp[:, :, None] * dp[:, None, :]) + eps), 0.0, 1.0)
        am = _aec_bands(P_orig[st:ed], list(range(8)))
        blk_coh.append(cm[:4])
        blk_graph.append(np.concatenate([_graph_sum(cm), _graph_sum(icm), _graph_sum(am)]))

    BC = np.stack(blk_coh, axis=0)
    dfc_edge_mad4 = np.median(np.abs(BC - np.median(BC, axis=0, keepdims=True)), axis=0).astype(np.float32)
    BG = np.stack(blk_graph, axis=0)
    dfc_graph_mad = np.median(np.abs(BG - np.median(BG, axis=0, keepdims=True)), axis=0).astype(np.float32)

    M_conn = np.concatenate([L_orig, L_csd, coh6, aec_o3, aec_c3, dfc_edge_mad4], axis=0).astype(np.float32)

    rb_c = P_csd / (np.sum(P_csd, axis=1, keepdims=True) + eps)
    rb_c_med = np.median(rb_c, axis=0).ravel()
    rb_c_mad = np.median(np.abs(rb_c - np.median(rb_c, axis=0, keepdims=True)), axis=0).ravel()
    f_med = np.median(f275_crop, axis=0)
    f_mad = np.median(np.abs(f275_crop - f_med[None, :]), axis=0)

    v_stat = np.concatenate([f_med, rb_c_med]).astype(np.float32)
    v_dyn = np.concatenate([f_mad, rb_c_mad, dfc_graph_mad]).astype(np.float32)
    return M_conn, v_stat, v_dyn


def build_branch_views(data_dict):
    """Assemble exact Pillar II named branch tuples for Axis 1 (Dem vs CN) & Axis 2 (AD vs FTD)."""
    le_orig = data_dict["le_orig"]
    le_csd = data_dict["le_csd"]
    coh6 = data_dict["coh6"]
    aec6 = data_dict["aec6"]
    cop6 = data_dict["cop6"]
    n_subj = len(data_dict["subjs"])

    dem_branches = [
        ("A1-A2 Riemannian SPD (7B)",  le_orig[:, [0, 1, 2, 3, 4, 5, 8]].reshape(n_subj, -1)),
        ("CSD Surface Laplacian SPD",  le_csd[:, [0, 1, 2, 3, 4, 5, 8]].reshape(n_subj, -1)),
        ("CAR Microstate Dynamics",    data_dict["micro_dyn"]),
        ("Static Coherence (6B)",      coh6.reshape(n_subj, -1)),
        ("Static AEC + Copula (6B)",   np.hstack([aec6.reshape(n_subj, -1), cop6.reshape(n_subj, -1)])),
        ("Spectral + Comp + CSD BP",   np.hstack([
            data_dict["ep275_mean"], data_dict["ep275_med"],
            data_dict["ep275_q10"], data_dict["ep275_q90"],
            data_dict["log_psd_1hz"][:, :, :30].reshape(n_subj, -1),
            data_dict["csd_rb_med"], data_dict["comp_med"],
        ])),
    ]

    af_branches = [
        ("dFC Graph Metastab (16/34s)", np.hstack([
            data_dict["dfc34_mad"], data_dict["dfc34_iqr"],
            data_dict["dfc16_mad"], data_dict["dfc16_iqr"],
        ])),
        ("dFC Slow-Edge Metastab",      np.hstack([data_dict["dfc_edge_coh_mad"], data_dict["dfc_edge_aec_mad"]])),
        ("Spectral + Comp Metastab",    np.hstack([data_dict["ep275_mad"], data_dict["comp_mad"]])),
        ("Slow Riemannian SPD",         np.hstack([le_orig[:, 0], le_orig[:, 8]])),
        ("Slow Copula + AEC + Coh",     np.hstack([
            cop6[:, :3].reshape(n_subj, -1),
            aec6[:, :3].reshape(n_subj, -1),
            coh6[:, :3].reshape(n_subj, -1),
        ])),
    ]
    return dem_branches, af_branches


def _extract_subject_features(si, sid, idxs, y_s, mmse_s, epochs_path, f275_s):
    """Strictly per-subject independent extraction (worker-safe for joblib.Parallel)."""
    ep_mmap = np.load(epochs_path, mmap_mode="r")
    if len(idxs) > 0 and (idxs[-1] - idxs[0] + 1 == len(idxs)):
        ep_o = np.array(ep_mmap[idxs[0] : idxs[-1] + 1], dtype=np.float32)
    else:
        ep_o = ep_mmap[idxs].astype(np.float32)

    ep_c = np.einsum("ij,kjt->kit", L_CSD, ep_o)
    ep_car = np.einsum("ij,kjt->kit", L_CAR, ep_o)
    K = ep_o.shape[0]
    eps = 1e-10
    N_CROPS = 9

    # 1. Epoch-275 distributional + temporal MAD stats
    e275_mean = np.mean(f275_s, axis=0)
    med_275 = np.median(f275_s, axis=0)
    e275_q10 = np.percentile(f275_s, 10, axis=0)
    e275_q90 = np.percentile(f275_s, 90, axis=0)
    e275_mad = np.median(np.abs(f275_s - med_275[None, :]), axis=0)

    # 2. Multi-scale nonlinear complexity (HFD, KFD, MPE tau=1/2/4, DE, LL, Kurtosis)
    ep_sub = ep_o[::2] if K > 220 else ep_o
    x2 = ep_sub[:, :, : (ep_sub.shape[-1] // 2) * 2].reshape(ep_sub.shape[0], 19, -1, 2).mean(axis=-1)
    x4 = ep_sub[:, :, : (ep_sub.shape[-1] // 4) * 4].reshape(ep_sub.shape[0], 19, -1, 4).mean(axis=-1)
    xc = ep_sub - ep_sub.mean(axis=-1, keepdims=True)
    kurt = np.mean(xc ** 4, axis=-1) / (np.mean(xc ** 2, axis=-1) ** 2 + 1e-8)
    c_mat = np.concatenate([
        _higuchi_fd(ep_sub, 8), _katz_fd(ep_sub),
        _perm_ent_m3(ep_sub), _perm_ent_m3(x2), _perm_ent_m3(x4),
        _dispersion_entropy(ep_sub, 5),
        np.mean(np.abs(np.diff(ep_sub, axis=-1)), axis=-1),
        np.log1p(np.maximum(kurt, 0.0)),
    ], axis=1)
    c_med = np.median(c_mat, axis=0)
    c_mad = np.median(np.abs(c_mat - c_med[None, :]), axis=0)

    # 3. CAR Microstates
    m_dyn = _compute_microstate_dynamics(ep_car)

    # 4. Single-pass FFT & cross-spectra for both A1-A2 and Surface Laplacian CSD
    Xf_o = np.fft.rfft(ep_o * WIN[None, None, :], axis=-1)
    Xf_c = np.fft.rfft(ep_c * WIN[None, None, :], axis=-1)
    P_full_o = (np.abs(Xf_o) ** 2) / WIN_NORM
    P_full_c = (np.abs(Xf_c) ** 2) / WIN_NORM

    # Fine 1-Hz log relative PSD (19 x 44)
    l_psd_1hz = np.zeros((19, 44), dtype=np.float32)
    psd_mean = np.mean(P_full_o, axis=0)
    tot_p = np.sum(psd_mean[:, TOT_M], axis=-1) + 1e-12
    for k in range(44):
        mk = (FREQS >= BIN_EDGES[k]) & (FREQS < BIN_EDGES[k + 1])
        l_psd_1hz[:, k] = np.log10(np.sum(psd_mean[:, mk], axis=-1) / tot_p + 1e-8)

    P_o = np.zeros((K, 8, 19), dtype=np.float32)
    P_c = np.zeros((K, 8, 19), dtype=np.float32)
    S_o = np.zeros((K, 9, 19, 19), dtype=np.complex64)
    S_c = np.zeros((K, 9, 19, 19), dtype=np.complex64)
    tot_c_ep = np.sum(P_full_c[:, :, TOT_M], axis=-1) + 1e-12
    rb_c_ep = np.zeros((K, 19, 8), dtype=np.float32)

    for bi, bm in enumerate(BM9):
        nb = float(max(int(bm.sum()), 1))
        Xbo, Xbc = Xf_o[:, :, bm], Xf_c[:, :, bm]
        S_o[:, bi] = np.matmul(Xbo, np.swapaxes(np.conj(Xbo), -1, -2)) / nb
        S_c[:, bi] = np.matmul(Xbc, np.swapaxes(np.conj(Xbc), -1, -2)) / nb
        if bi < 8:
            P_o[:, bi] = np.sum(P_full_o[:, :, bm], axis=-1)
            P_c[:, bi] = np.sum(P_full_c[:, :, bm], axis=-1)
            rb_c_ep[:, :, bi] = P_c[:, bi] / tot_c_ep

    s_csd_rb_med = np.median(rb_c_ep, axis=0).ravel()

    # Whole-recording Log-Euclidean SPD (9 bands x 190) for both A1-A2 and CSD
    s_le_orig = np.zeros((9, 190), dtype=np.float32)
    s_le_csd = np.zeros((9, 190), dtype=np.float32)
    for bi in range(9):
        for arr_S, dst in ((S_o[:, bi], s_le_orig), (S_c[:, bi], s_le_csd)):
            C = np.real(arr_S.mean(axis=0)).astype(np.float64)
            C = 0.5 * (C + C.T)
            C = 0.98 * (C / (np.trace(C) + eps)) + 0.02 * (np.eye(19) / 19.0)
            dst[bi] = (_spd_logm(C)[TI, TJ] * SW).astype(np.float32)

    # Whole-recording static Coh, AEC, Spearman Copula (top 6 bands)
    c_all, _, a_all, cp_all = _block_connectivity(S_o[:, :8], P_o)
    s_coh6 = c_all[:6, TU[0], TU[1]]
    s_aec6 = a_all[:6, TU[0], TU[1]]
    s_cop6 = cp_all[:6, TU[0], TU[1]]

    # Multi-scale dFC Brain-Graph Metastability (16s blocks & 34s blocks)
    s_dfc16_mad = np.zeros(1120, dtype=np.float32)
    s_dfc16_iqr = np.zeros(1120, dtype=np.float32)
    g16 = []
    for st in range(0, max(1, K - 8 + 1), 8):
        ed = min(st + 8, K)
        if ed - st < 4:
            continue
        c1, ic1, a1, cp1 = _block_connectivity(S_o[st:ed, :8], P_o[st:ed])
        g16.append(np.concatenate([_graph_sum(c1), _graph_sum(ic1), _graph_sum(a1), _graph_sum(cp1)]))
    if g16:
        G16 = np.stack(g16, axis=0)
        s_dfc16_mad = np.median(np.abs(G16 - np.median(G16, axis=0, keepdims=True)), axis=0)
        s_dfc16_iqr = np.percentile(G16, 75, axis=0) - np.percentile(G16, 25, axis=0)

    s_dfc34_mad = np.zeros(1120, dtype=np.float32)
    s_dfc34_iqr = np.zeros(1120, dtype=np.float32)
    s_dfc_edge_coh_mad = np.zeros(3 * 171, dtype=np.float32)
    s_dfc_edge_aec_mad = np.zeros(3 * 171, dtype=np.float32)
    g34, ec34, ea34 = [], [], []
    for st in range(0, max(1, K - 16 + 1), 8):
        ed = min(st + 16, K)
        if ed - st < 6:
            continue
        c2, ic2, a2, cp2 = _block_connectivity(S_o[st:ed, :8], P_o[st:ed])
        g34.append(np.concatenate([_graph_sum(c2), _graph_sum(ic2), _graph_sum(a2), _graph_sum(cp2)]))
        ec34.append(c2[:3, TU[0], TU[1]].ravel())
        ea34.append(a2[:3, TU[0], TU[1]].ravel())
    if g34:
        G34 = np.stack(g34, axis=0)
        s_dfc34_mad = np.median(np.abs(G34 - np.median(G34, axis=0, keepdims=True)), axis=0)
        s_dfc34_iqr = np.percentile(G34, 75, axis=0) - np.percentile(G34, 25, axis=0)
        EC34 = np.stack(ec34, axis=0)
        EA34 = np.stack(ea34, axis=0)
        s_dfc_edge_coh_mad = np.median(np.abs(EC34 - np.median(EC34, axis=0, keepdims=True)), axis=0)
        s_dfc_edge_aec_mad = np.median(np.abs(EA34 - np.median(EA34, axis=0, keepdims=True)), axis=0)

    # 5. Multi-Crop BrainNetCNN Tensors (1 full + 9 overlapping 55% contiguous sub-recordings)
    sub_M, sub_vs, sub_vd, sub_sidx, sub_full, sub_y = [], [], [], [], [], []
    M0, vs0, vd0 = _extract_crop_tensors(S_o, P_o, S_c, P_c, f275_s)
    sub_M.append(M0); sub_vs.append(vs0); sub_vd.append(vd0)
    sub_sidx.append(si); sub_full.append(1); sub_y.append(y_s)

    crop_len = max(60, int(0.55 * K))
    starts = np.linspace(0, max(0, K - crop_len), N_CROPS, dtype=int)
    for st in starts:
        ed = min(st + crop_len, K)
        Mc, vsc, vdc = _extract_crop_tensors(S_o[st:ed], P_o[st:ed], S_c[st:ed], P_c[st:ed], f275_s[st:ed])
        sub_M.append(Mc); sub_vs.append(vsc); sub_vd.append(vdc)
        sub_sidx.append(si); sub_full.append(0); sub_y.append(y_s)

    return {
        "si": si, "y_s": y_s, "mmse_s": mmse_s,
        "le_orig": s_le_orig, "le_csd": s_le_csd, "coh6": s_coh6, "aec6": s_aec6, "cop6": s_cop6,
        "log_psd_1hz": l_psd_1hz,
        "ep275_mean": e275_mean, "ep275_med": med_275, "ep275_q10": e275_q10,
        "ep275_q90": e275_q90, "ep275_mad": e275_mad,
        "csd_rb_med": s_csd_rb_med, "comp_med": c_med, "comp_mad": c_mad, "micro_dyn": m_dyn,
        "dfc16_mad": s_dfc16_mad, "dfc16_iqr": s_dfc16_iqr, "dfc34_mad": s_dfc34_mad, "dfc34_iqr": s_dfc34_iqr,
        "dfc_edge_coh_mad": s_dfc_edge_coh_mad, "dfc_edge_aec_mad": s_dfc_edge_aec_mad,
        "M_list": sub_M, "vs_list": sub_vs, "vd_list": sub_vd,
        "sidx_list": sub_sidx, "full_list": sub_full, "y_list": sub_y,
    }


def extract_or_load_hyperbrainnet_features(results_dir, rebuild=False, verbose=True, n_jobs=None):
    """
    Load cached HyperBrainNet multi-scale features from `results/hyperbrainnet_features_cache.npz`
    or extract them in a single clean per-subject pass from `epochs_250hz_f16.npy` + `features_275_epochs.parquet`.
    """
    cache_path = os.path.join(results_dir, "hyperbrainnet_features_cache.npz")
    if (not rebuild) and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        out = {k: z[k] for k in z.files}
        out["M_conn"] = np.nan_to_num(out["M_conn"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        out["v_stat"] = np.nan_to_num(out["v_stat"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        out["v_dyn"] = np.nan_to_num(out["v_dyn"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        out["dem_branches"], out["af_branches"] = build_branch_views(out)
        if verbose:
            print(f"[HyperBrainNet Features] Loaded cache ({os.path.getsize(cache_path)/1e6:.1f} MB) | "
                  f"Subjects={len(out['subjs'])}, MultiCrops={out['M_conn'].shape}")
        return out

    t0 = time.time()
    meta = pd.read_csv(os.path.join(results_dir, "epochs_metadata.csv"))
    X_ep275 = pd.read_parquet(os.path.join(results_dir, "features_275_epochs.parquet")).values.astype(np.float32)
    epochs_path = os.path.join(results_dir, "epochs_250hz_f16.npy")

    subjs = pd.unique(meta["participant_id"].values)
    n_subj = len(subjs)
    if n_jobs is None:
        n_jobs = min(6, max(1, (os.cpu_count() or 2) - 1))

    part_ids = meta["participant_id"].values
    y_col = meta["y"].values
    mmse_col = meta["MMSE"].values
    tasks = []
    for si, sid in enumerate(subjs):
        idxs = np.where(part_ids == sid)[0]
        tasks.append((si, sid, idxs, int(y_col[idxs[0]]), float(mmse_col[idxs[0]]), X_ep275[idxs]))

    if verbose:
        print(f"[HyperBrainNet Features] Extracting {n_subj} subjects with n_jobs={n_jobs}...")
    res_list = Parallel(n_jobs=n_jobs)(
        delayed(_extract_subject_features)(si, sid, idxs, y_s, mmse_s, epochs_path, f275_s)
        for si, sid, idxs, y_s, mmse_s, f275_s in tasks
    )

    subj_y = np.array([r["y_s"] for r in res_list], dtype=np.int64)
    subj_mmse = np.array([r["mmse_s"] for r in res_list], dtype=np.float32)
    le_orig = np.stack([r["le_orig"] for r in res_list], axis=0)
    le_csd = np.stack([r["le_csd"] for r in res_list], axis=0)
    coh6 = np.stack([r["coh6"] for r in res_list], axis=0)
    aec6 = np.stack([r["aec6"] for r in res_list], axis=0)
    cop6 = np.stack([r["cop6"] for r in res_list], axis=0)
    log_psd_1hz = np.stack([r["log_psd_1hz"] for r in res_list], axis=0)
    ep275_mean = np.stack([r["ep275_mean"] for r in res_list], axis=0)
    ep275_med = np.stack([r["ep275_med"] for r in res_list], axis=0)
    ep275_q10 = np.stack([r["ep275_q10"] for r in res_list], axis=0)
    ep275_q90 = np.stack([r["ep275_q90"] for r in res_list], axis=0)
    ep275_mad = np.stack([r["ep275_mad"] for r in res_list], axis=0)
    csd_rb_med = np.stack([r["csd_rb_med"] for r in res_list], axis=0)
    comp_med = np.stack([r["comp_med"] for r in res_list], axis=0)
    comp_mad = np.stack([r["comp_mad"] for r in res_list], axis=0)
    micro_dyn = np.stack([r["micro_dyn"] for r in res_list], axis=0)
    dfc16_mad = np.stack([r["dfc16_mad"] for r in res_list], axis=0)
    dfc16_iqr = np.stack([r["dfc16_iqr"] for r in res_list], axis=0)
    dfc34_mad = np.stack([r["dfc34_mad"] for r in res_list], axis=0)
    dfc34_iqr = np.stack([r["dfc34_iqr"] for r in res_list], axis=0)
    dfc_edge_coh_mad = np.stack([r["dfc_edge_coh_mad"] for r in res_list], axis=0)
    dfc_edge_aec_mad = np.stack([r["dfc_edge_aec_mad"] for r in res_list], axis=0)

    all_M = [x for r in res_list for x in r["M_list"]]
    all_vs = [x for r in res_list for x in r["vs_list"]]
    all_vd = [x for r in res_list for x in r["vd_list"]]
    all_sidx = [x for r in res_list for x in r["sidx_list"]]
    all_full = [x for r in res_list for x in r["full_list"]]
    all_y = [x for r in res_list for x in r["y_list"]]

    M_conn_f16 = np.stack(all_M, axis=0).astype(np.float16)
    v_stat = np.stack(all_vs, axis=0).astype(np.float32)
    v_dyn = np.stack(all_vd, axis=0).astype(np.float32)
    crop_sidx = np.array(all_sidx, dtype=np.int64)
    crop_is_full = np.array(all_full, dtype=np.int8)
    crop_y = np.array(all_y, dtype=np.int64)

    np.savez_compressed(
        cache_path,
        subjs=subjs, subj_y=subj_y, subj_mmse=subj_mmse,
        M_conn=M_conn_f16, v_stat=v_stat, v_dyn=v_dyn,
        crop_sidx=crop_sidx, crop_is_full=crop_is_full, crop_y=crop_y,
        le_orig=le_orig, le_csd=le_csd, coh6=coh6, aec6=aec6, cop6=cop6,
        log_psd_1hz=log_psd_1hz,
        ep275_mean=ep275_mean, ep275_med=ep275_med, ep275_q10=ep275_q10,
        ep275_q90=ep275_q90, ep275_mad=ep275_mad,
        csd_rb_med=csd_rb_med, comp_med=comp_med, comp_mad=comp_mad, micro_dyn=micro_dyn,
        dfc16_mad=dfc16_mad, dfc16_iqr=dfc16_iqr, dfc34_mad=dfc34_mad, dfc34_iqr=dfc34_iqr,
        dfc_edge_coh_mad=dfc_edge_coh_mad, dfc_edge_aec_mad=dfc_edge_aec_mad,
    )
    if verbose:
        print(f"[HyperBrainNet Features] Saved {cache_path} ({os.path.getsize(cache_path)/1e6:.1f} MB) in {time.time()-t0:.1f}s")

    out = {
        "subjs": subjs, "subj_y": subj_y, "subj_mmse": subj_mmse,
        "M_conn": np.nan_to_num(M_conn_f16.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        "v_stat": np.nan_to_num(v_stat, nan=0.0, posinf=0.0, neginf=0.0),
        "v_dyn": np.nan_to_num(v_dyn, nan=0.0, posinf=0.0, neginf=0.0),
        "crop_sidx": crop_sidx, "crop_is_full": crop_is_full, "crop_y": crop_y,
        "le_orig": le_orig, "le_csd": le_csd, "coh6": coh6, "aec6": aec6, "cop6": cop6,
        "log_psd_1hz": log_psd_1hz,
        "ep275_mean": ep275_mean, "ep275_med": ep275_med, "ep275_q10": ep275_q10,
        "ep275_q90": ep275_q90, "ep275_mad": ep275_mad,
        "csd_rb_med": csd_rb_med, "comp_med": comp_med, "comp_mad": comp_mad, "micro_dyn": micro_dyn,
        "dfc16_mad": dfc16_mad, "dfc16_iqr": dfc16_iqr, "dfc34_mad": dfc34_mad, "dfc34_iqr": dfc34_iqr,
        "dfc_edge_coh_mad": dfc_edge_coh_mad, "dfc_edge_aec_mad": dfc_edge_aec_mad,
    }
    out["dem_branches"], out["af_branches"] = build_branch_views(out)
    return out
