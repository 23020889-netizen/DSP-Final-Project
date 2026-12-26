"""
Advanced Signal Visualization & Topomap utilities for OpenNeuro ds004504:
  - Regional PSD plots (Frontal, Central, Temporal, Parietal, Occipital)
  - Time-Frequency representations: STFT Spectrogram & Morlet CWT Scalogram
  - Statistical Topomaps (channel-wise Kruskal-Wallis H & FDR p-value)
  - Slowing Ratio Topomaps (Theta/Alpha and (Delta+Theta)/(Alpha+Beta))
  - Functional Connectivity (Magnitude-Squared Coherence matrix & 2D scalp graph)
"""

import numpy as np
import matplotlib.pyplot as plt
import mne
from scipy.signal import spectrogram, coherence
from mne.time_frequency import tfr_array_morlet

REGIONS = {
    "Frontal": ["Fp1", "Fp2", "F3", "F4", "F7", "F8", "Fz"],
    "Central": ["C3", "C4", "Cz"],
    "Temporal": ["T3", "T4", "T5", "T6"],
    "Parietal": ["P3", "P4", "Pz"],
    "Occipital": ["O1", "O2"],
}


def compute_stft_db(sig_1d, fs=500.0, win_sec=2.0, overlap_frac=0.75, fmax=40.0):
    """Compute STFT spectrogram in dB (10*log10 PSD)."""
    nperseg = int(win_sec * fs)
    noverlap = int(nperseg * overlap_frac)
    f, t, Sxx = spectrogram(sig_1d, fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap, scaling="density")
    mask = (f >= 0.5) & (f <= fmax)
    return f[mask], t, 10.0 * np.log10(Sxx[mask, :] + 1e-12)


def compute_morlet_cwt_db(sig_1d, fs=500.0, freqs=None, decimate=5):
    """Compute Continuous Morlet Wavelet power scalogram in dB using MNE."""
    if freqs is None:
        freqs = np.linspace(1.0, 40.0, 40)
    n_cycles = np.maximum(freqs / 2.0, 2.0)
    data_3d = sig_1d[np.newaxis, np.newaxis, :]  # (1, 1, T)
    power = tfr_array_morlet(
        data_3d, sfreq=fs, freqs=freqs, n_cycles=n_cycles,
        output="power", decim=decimate, verbose="ERROR"
    )[0, 0]  # (n_freqs, n_times_decim)
    t_out = np.arange(power.shape[-1]) * (decimate / fs)
    return freqs, t_out, 10.0 * np.log10(power + 1e-12)


def compute_band_coherence_matrix(data_uv, fs=500.0, bands=None, nperseg=2048):
    """
    Fast vectorized 19x19 Magnitude-Squared Coherence (Welch Hann 50% overlap)
    averaged in each EEG band. Mathematically identical to scipy.signal.coherence.
    Returns dict {band_name: (n_ch, n_ch) symmetric matrix}.
    """
    if bands is None:
        bands = {"Theta": (4.0, 8.0), "Alpha": (8.0, 13.0)}
    n_ch, n_times = data_uv.shape
    step = nperseg // 2
    n_segs = (n_times - nperseg) // step + 1
    win = np.hanning(nperseg).astype(np.float64)

    # Frame signal into (n_ch, n_segs, nperseg) and detrend mean per segment
    idx = np.arange(nperseg)[None, :] + np.arange(n_segs)[:, None] * step
    segs = data_uv[:, idx].astype(np.float64)
    segs = segs - np.mean(segs, axis=-1, keepdims=True)
    segs = segs * win[None, None, :]

    X = np.fft.rfft(segs, axis=-1)  # (C, K, F)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)

    mats = {}
    for b, (fmin, fmax) in bands.items():
        mask = (freqs >= fmin) & (freqs <= fmax)
        Xb = X[:, :, mask]  # (C, K, Fb)
        # Cross-spectral density S_ij(f) = mean_k X_i(k,f) * conj(X_j(k,f))
        Sxy = np.einsum("ckf,dkf->cdf", Xb, np.conj(Xb))
        Sxx = np.real(np.diagonal(Sxy, axis1=0, axis2=1)).T  # (C, Fb)
        denom = Sxx[:, None, :] * Sxx[None, :, :] + 1e-24
        Cxy = (np.abs(Sxy) ** 2) / denom  # (C, C, Fb)
        mat = np.mean(Cxy, axis=-1)
        np.fill_diagonal(mat, 1.0)
        mats[b] = mat
    return mats


def plot_scalp_connectivity(ax, diff_mat, p_mat, info, ch_names, p_thresh=0.05, title=""):
    """
    Draw 2D scalp electrode layout with lines connecting pairs where p < p_thresh.
    Blue = AD < CN (hypoconnectivity), Red = AD > CN (hyperconnectivity).
    """
    layout = mne.channels.find_layout(info)
    pos = layout.pos[:, :2]
    # Normalize positions into circle of radius ~0.85
    center = pos.mean(axis=0)
    pos = pos - center
    scale = np.max(np.linalg.norm(pos, axis=1)) * 1.18
    pos = pos / scale

    # Head outline, nose, ears
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="black", lw=1.5)
    ax.plot([-0.1, 0.0, 0.1], [0.995, 1.12, 0.995], color="black", lw=1.5)
    ax.plot([-1.0, -1.07, -1.07, -1.0], [0.12, 0.08, -0.08, -0.12], color="black", lw=1.2)
    ax.plot([1.0, 1.07, 1.07, 1.0], [0.12, 0.08, -0.08, -0.12], color="black", lw=1.2)

    n_ch = len(ch_names)
    abs_max = max(np.max(np.abs(diff_mat)), 0.05)
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            if p_mat[i, j] < p_thresh:
                d = diff_mat[i, j]
                color = "#1F618D" if d < 0 else "#C0392B"
                lw = 0.8 + 2.8 * (abs(d) / abs_max)
                alpha = 0.45 + 0.5 * (abs(d) / abs_max)
                ax.plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color=color, lw=lw, alpha=min(alpha, 0.95), zorder=1)

    ax.scatter(pos[:, 0], pos[:, 1], s=140, facecolor="white", edgecolor="black", lw=1.2, zorder=3)
    for idx, name in enumerate(ch_names):
        ax.text(pos[idx, 0], pos[idx, 1], name, ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=4)

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.15, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")
