"""
Vectorized Multi-Domain DSP Feature Extraction for EEG epochs (shape: N x 19 x T at 250 Hz).
Features (~247 per epoch):
  1. Spectral Relative Band Power: 5 bands (Delta, Theta, Alpha, Beta, Gamma) x 19 ch = 95
  2. Spectral Slowing Ratios: log(Theta/Alpha), log((Delta+Theta)/(Alpha+Beta)) x 19 ch = 38
  3. Spectral Shape: Peak Alpha Frequency (PAF, 6-13 Hz) & SEF95 (0.5-45 Hz) x 19 ch = 38
  4. Nonlinear / Time-domain Complexity:
       - Hjorth Mobility & Hjorth Complexity x 19 ch = 38
       - Spectral Entropy (0.5-45 Hz) x 19 ch = 19
       - Permutation Entropy (order m=3, normalized) x 19 ch = 19
  5. Spatial Hemispheric Asymmetry: 7 symmetric L-R electrode pairs x 4 bands = 28
Total = 275 vectorized, fast, physiologically grounded features per epoch.
"""

import numpy as np
from scipy.signal import welch
from src.dsp_pipeline import STD_CHANNELS

TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")

BANDS = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Gamma": (30.0, 45.0),
}

ASYM_PAIRS = [
    ("Fp1", "Fp2"),
    ("F3", "F4"),
    ("F7", "F8"),
    ("C3", "C4"),
    ("T3", "T4"),
    ("P3", "P4"),
    ("O1", "O2"),
]


def _permutation_entropy_m3(epochs):
    """
    Exact vectorized normalized Permutation Entropy of order m=3 (delay=1).
    Input: epochs (N, C, T) -> Output: (N, C) in [0, 1].
    """
    x0 = epochs[:, :, :-2]
    x1 = epochs[:, :, 1:-1]
    x2 = epochs[:, :, 2:]

    # Encode 3 pairwise comparisons into 6 valid strict ordinal patterns (0..5)
    c01 = (x0 < x1).astype(np.int8)
    c12 = (x1 < x2).astype(np.int8)
    c02 = (x0 < x2).astype(np.int8)
    code = (c01 << 2) | (c12 << 1) | c02  # values in {0, 1, 2, 3, 4, 5, 6, 7} (6 valid for continuous)

    n_valid = code.shape[-1]
    ent = np.zeros(epochs.shape[:2], dtype=np.float64)
    for k in range(8):
        p = np.sum(code == k, axis=-1) / float(n_valid)
        mask = p > 0
        ent[mask] -= p[mask] * np.log2(p[mask])
    return (ent / np.log2(6.0)).astype(np.float32)


def get_feature_names(ch_names=STD_CHANNELS):
    names = []
    for b in BANDS:
        for ch in ch_names:
            names.append(f"RelBP_{b}_{ch}")
    for r_name in ("log_Theta_Alpha", "log_Slow_Fast"):
        for ch in ch_names:
            names.append(f"{r_name}_{ch}")
    for s_name in ("PAF", "SEF95"):
        for ch in ch_names:
            names.append(f"{s_name}_{ch}")
    for nl_name in ("Hjorth_Mob", "Hjorth_Comp", "SpecEnt", "PermEnt"):
        for ch in ch_names:
            names.append(f"{nl_name}_{ch}")
    for b in ("Delta", "Theta", "Alpha", "Beta"):
        for l_ch, r_ch in ASYM_PAIRS:
            names.append(f"Asym_{b}_{l_ch}_{r_ch}")
    return names


def extract_epoch_features(epochs, fs=250.0, ch_names=STD_CHANNELS):
    """
    Extract 275 DSP features for a batch of epochs of shape (N, C, T).
    Returns float32 matrix of shape (N, 275).
    """
    eps = 1e-12
    nperseg = min(int(2.0 * fs), epochs.shape[-1])  # 500 samples -> 0.5 Hz resolution
    freqs, psd = welch(epochs, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=-1)

    tot_mask = (freqs >= 0.5) & (freqs <= 45.0)
    f_tot = freqs[tot_mask]
    p_tot_spec = psd[:, :, tot_mask]
    total_power = TRAPZ(p_tot_spec, f_tot, axis=-1) + eps  # (N, C)

    # 1. Relative Band Powers (5 x C)
    rel_bp = {}
    feats = []
    for b_name, (fmin, fmax) in BANDS.items():
        b_mask = (freqs >= fmin) & (freqs <= fmax)
        bp = TRAPZ(psd[:, :, b_mask], freqs[b_mask], axis=-1)
        rb = (bp / total_power).astype(np.float32)
        rel_bp[b_name] = rb
        feats.append(rb)

    # 2. Spectral Slowing Ratios (2 x C)
    log_ta = np.log((rel_bp["Theta"] + 1e-6) / (rel_bp["Alpha"] + 1e-6)).astype(np.float32)
    log_sf = np.log((rel_bp["Delta"] + rel_bp["Theta"] + 1e-6) / (rel_bp["Alpha"] + rel_bp["Beta"] + 1e-6)).astype(np.float32)
    feats.extend([log_ta, log_sf])

    # 3. Spectral Shape: PAF (6-13 Hz center of gravity) & SEF95 (0.5-45 Hz)
    a_mask = (freqs >= 6.0) & (freqs <= 13.0)
    f_a = freqs[a_mask]
    p_a = psd[:, :, a_mask]
    paf = (np.sum(p_a * f_a[None, None, :], axis=-1) / (np.sum(p_a, axis=-1) + eps)).astype(np.float32)

    cdf = np.cumsum(p_tot_spec, axis=-1)
    cdf_norm = cdf / (cdf[:, :, -1:] + eps)
    sef95_idx = np.argmax(cdf_norm >= 0.95, axis=-1)
    sef95 = f_tot[sef95_idx].astype(np.float32)
    feats.extend([paf, sef95])

    # 4. Nonlinear / Complexity: Hjorth Mobility, Hjorth Complexity, Spectral Entropy, Permutation Entropy
    d1 = np.diff(epochs, axis=-1)
    d2 = np.diff(d1, axis=-1)
    var0 = np.var(epochs, axis=-1) + eps
    var1 = np.var(d1, axis=-1) + eps
    var2 = np.var(d2, axis=-1) + eps
    mob = np.sqrt(var1 / var0).astype(np.float32)
    comp = (np.sqrt(var2 / var1) / (mob + 1e-8)).astype(np.float32)

    p_norm = p_tot_spec / (np.sum(p_tot_spec, axis=-1, keepdims=True) + eps)
    spec_ent = (-np.sum(p_norm * np.log2(p_norm + eps), axis=-1) / np.log2(p_norm.shape[-1])).astype(np.float32)
    perm_ent = _permutation_entropy_m3(epochs)
    feats.extend([mob, comp, spec_ent, perm_ent])

    # 5. Spatial Hemispheric Asymmetry: log(R / L) across 7 pairs x 4 bands
    ch_to_idx = {c: i for i, c in enumerate(ch_names)}
    asym_list = []
    for b_name in ("Delta", "Theta", "Alpha", "Beta"):
        rb = rel_bp[b_name]
        for l_ch, r_ch in ASYM_PAIRS:
            li, ri = ch_to_idx[l_ch], ch_to_idx[r_ch]
            asym_list.append(np.log((rb[:, ri] + 1e-6) / (rb[:, li] + 1e-6)))
    feats.append(np.stack(asym_list, axis=-1).astype(np.float32))

    X = np.concatenate(feats, axis=-1)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
