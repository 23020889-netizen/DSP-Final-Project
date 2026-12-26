"""
DSP Preprocessing Pipeline for scalp EEG (OpenNeuro ds004504).
Includes:
  1. Zero-phase IIR Notch filter (50 Hz, Q=30)
  2. Zero-phase 4th-order Butterworth band-pass filter (0.5-45 Hz, SOS)
  3. Common Average Reference (CAR)
  4. FastICA automatic EOG-proxy artifact rejection (frontal Fp1/Fp2 correlation)
  5. Polyphase resampling (500 -> 250 Hz) & 4-second overlapping epoching
"""

import numpy as np
import mne
from scipy.signal import iirnotch, butter, filtfilt, sosfiltfilt, resample_poly, welch

mne.set_log_level("ERROR")
TRAPZ = getattr(np, "trapezoid", None) or getattr(np, "trapz")

STD_CHANNELS = [
    "Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
    "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz",
]


def apply_montage(raw_obj):
    """Attach standard 10-20 montage without deprecation warning."""
    try:
        raw_obj.set_montage("colin27_1020", verbose="ERROR")
    except Exception:
        raw_obj.set_montage("standard_1020", verbose="ERROR")
    return raw_obj


def design_notch_50hz(fs=500.0, f0=50.0, q=30.0):
    """Design 2nd-order IIR notch filter at powerline frequency f0."""
    return iirnotch(w0=f0, Q=q, fs=fs)


def design_bandpass_butter(fs=500.0, lowcut=0.5, highcut=45.0, order=4):
    """Design Butterworth band-pass filter in numerically stable SOS form."""
    return butter(order, [lowcut, highcut], btype="bandpass", fs=fs, output="sos")


def apply_notch(data, fs=500.0, f0=50.0, q=30.0):
    b, a = design_notch_50hz(fs=fs, f0=f0, q=q)
    return filtfilt(b, a, data, axis=-1)


def apply_bandpass(data, fs=500.0, lowcut=0.5, highcut=45.0, order=4):
    sos = design_bandpass_butter(fs=fs, lowcut=lowcut, highcut=highcut, order=order)
    return sosfiltfilt(sos, data, axis=-1)


def apply_car(data):
    """Apply Common Average Reference across channels (axis=0)."""
    return data - np.mean(data, axis=0, keepdims=True)


def apply_fastica_eog(data_uv, ch_names, fs=500.0, n_components=15, corr_thresh=0.65, max_reject=2, seed=42):
    """
    Run FastICA and reject up to `max_reject` components strongly correlated
    with frontal channels (Fp1/Fp2) in the 1-10 Hz EOG blink band.
    """
    info = mne.create_info(ch_names=list(ch_names), sfreq=fs, ch_types="eeg")
    raw = mne.io.RawArray(data_uv * 1e-6, info, verbose="ERROR")
    apply_montage(raw)

    ica = mne.preprocessing.ICA(
        n_components=min(n_components, len(ch_names) - 1),
        method="fastica",
        max_iter=300,
        random_state=seed,
        verbose="ERROR",
    )
    # Fit ICA on >= 1 Hz copy with decim=2 (250 Hz effective) for fast convergence
    raw_fit = raw.copy().filter(l_freq=1.0, h_freq=None, verbose="ERROR")
    ica.fit(raw_fit, decim=2, verbose="ERROR")

    sources = ica.get_sources(raw_fit).get_data()  # (n_comp, n_times)
    frontal_idx = [ch_names.index(c) for c in ("Fp1", "Fp2") if c in ch_names]
    ref_sigs = raw_fit.get_data(picks=frontal_idx)  # (2, n_times)

    # Filter proxy signals to 1-10 Hz blink band
    sos_eog = butter(2, [1.0, 10.0], btype="bandpass", fs=fs, output="sos")
    ref_eog = sosfiltfilt(sos_eog, ref_sigs, axis=-1)
    src_eog = sosfiltfilt(sos_eog, sources, axis=-1)

    max_corrs = []
    for k in range(src_eog.shape[0]):
        s_k = src_eog[k]
        s_std = np.std(s_k) + 1e-12
        corrs = [
            abs(np.corrcoef(s_k / s_std, r / (np.std(r) + 1e-12))[0, 1])
            for r in ref_eog
        ]
        max_corrs.append(max(corrs))

    ranked = np.argsort(max_corrs)[::-1]
    exclude = [int(idx) for idx in ranked if max_corrs[idx] >= corr_thresh][:max_reject]
    ica.exclude = exclude

    cleaned = ica.apply(raw.copy(), verbose="ERROR").get_data() * 1e6
    return cleaned, exclude, max_corrs


def preprocess_raw_eeg(data_uv, ch_names=STD_CHANNELS, fs=500.0, use_car=True, use_ica=True, return_stages=False):
    """Full DSP preprocessing chain on raw EEG (µV)."""
    s_notch = apply_notch(data_uv, fs=fs, f0=50.0, q=30.0)
    s_bp = apply_bandpass(s_notch, fs=fs, lowcut=0.5, highcut=45.0, order=4)
    s_ref = apply_car(s_bp) if use_car else s_bp
    if use_ica:
        s_clean, rejected, corrs = apply_fastica_eog(s_ref, ch_names=ch_names, fs=fs)
    else:
        s_clean, rejected, corrs = s_ref, [], []

    if return_stages:
        return {
            "raw": data_uv,
            "notch": s_notch,
            "bandpass": s_bp,
            "car": s_ref,
            "ica": s_clean,
            "ica_rejected": rejected,
            "ica_corrs": corrs,
        }
    return s_clean


def compute_filter_quality_metrics(raw_uv, filt_uv, deriv_uv=None, fs=500.0):
    """
    Compute quantitative DSP metrics:
      - attenuation_50hz_db: power reduction in [49, 51] Hz
      - snr_raw_db / snr_filt_db / delta_snr_db: passband (0.5-45 Hz excl. 49-51) vs out-of-band + 50Hz
      - deriv_logpsd_corr: Pearson correlation of mean log-PSD (1-40 Hz) vs official derivatives
    """
    nperseg = 2048 if fs >= 400 else 1024
    freqs, p_raw = welch(raw_uv, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
    _, p_flt = welch(filt_uv, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=-1)

    m_raw = np.mean(p_raw, axis=0)
    m_flt = np.mean(p_flt, axis=0)

    m50 = (freqs >= 49.0) & (freqs <= 51.0)
    m_sig = (freqs >= 0.5) & (freqs <= 45.0)
    m_noise = (freqs < 0.5) | (freqs > 45.0) | m50

    p50_raw = TRAPZ(m_raw[m50], freqs[m50]) + 1e-18
    p50_flt = TRAPZ(m_flt[m50], freqs[m50]) + 1e-18
    att_50_db = float(10.0 * np.log10(p50_raw / p50_flt))

    snr_raw = float(10.0 * np.log10((TRAPZ(m_raw[m_sig], freqs[m_sig]) + 1e-18) / (TRAPZ(m_raw[m_noise], freqs[m_noise]) + 1e-18)))
    snr_flt = float(10.0 * np.log10((TRAPZ(m_flt[m_sig], freqs[m_sig]) + 1e-18) / (TRAPZ(m_flt[m_noise], freqs[m_noise]) + 1e-18)))

    metrics = {
        "attenuation_50hz_db": att_50_db,
        "snr_raw_db": snr_raw,
        "snr_filt_db": snr_flt,
        "delta_snr_db": snr_flt - snr_raw,
    }

    if deriv_uv is not None:
        _, p_der = welch(deriv_uv, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
        m_der = np.mean(p_der, axis=0)
        m_cmp = (freqs >= 1.0) & (freqs <= 40.0)
        corr = float(np.corrcoef(np.log10(m_flt[m_cmp] + 1e-12), np.log10(m_der[m_cmp] + 1e-12))[0, 1])
        metrics["deriv_logpsd_corr"] = corr

    return metrics


def resample_and_epoch(data_uv, fs=500.0, target_fs=250.0, epoch_sec=4.0, overlap=0.5, ptp_thresh_uv=300.0):
    """
    Resample (polyphase) to target_fs and segment into overlapping windows.
    Returns array of shape (n_epochs, n_channels, n_samples) in float32.
    """
    if int(fs) != int(target_fs):
        down = int(round(fs / target_fs))
        data_rs = resample_poly(data_uv, up=1, down=down, axis=-1).astype(np.float32)
    else:
        data_rs = data_uv.astype(np.float32)

    n_win = int(round(epoch_sec * target_fs))
    n_step = int(round(n_win * (1.0 - overlap)))
    n_times = data_rs.shape[-1]

    starts = np.arange(0, n_times - n_win + 1, n_step)
    epochs = np.stack([data_rs[:, s : s + n_win] for s in starts], axis=0)  # (N, C, T)

    if ptp_thresh_uv is not None and len(epochs) > 0:
        ptp = np.ptp(epochs, axis=-1).max(axis=-1)  # (N,)
        keep = (ptp <= ptp_thresh_uv) & (ptp >= 1.0)
        # Safeguard: ensure at least 30% cleanest epochs survive on high-amplitude subjects
        if keep.sum() < max(10, int(0.25 * len(epochs))):
            order = np.argsort(ptp)
            keep_idx = np.sort(order[: max(10, int(0.75 * len(epochs)))])
            epochs = epochs[keep_idx]
        else:
            epochs = epochs[keep]

    return epochs
