"""Adapt the team's offline DSP and feature inputs to a single app recording."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import resample_poly


def resample_eeg(data_uv):
    """Keep the continuous 500-to-250 Hz signal for the app timeline."""
    return resample_poly(data_uv, up=1, down=2, axis=-1).astype(np.float32)


def epoch_mask(epochs):
    """Retain original time indices while applying the team's epoch selection."""
    ptp = np.ptp(epochs, axis=-1).max(axis=-1)
    keep = (ptp <= 300) & (ptp >= 1.0)
    if keep.sum() < max(10, int(0.25 * len(epochs))):
        indices = np.argsort(ptp)[: max(10, int(0.75 * len(epochs)))]
        keep[:] = False
        keep[indices] = True
    return keep


def extract_subject_features(epochs, features):
    from src.multiscale_features import _extract_subject_features, build_branch_views

    if (
        epochs.shape[1:] != (19, 1000)
        or len(epochs) < 6
        or features.shape != (len(epochs), 275)
    ):
        raise ValueError(
            "Expected at least 6 epochs of 19 x 1000 and 275 features each"
        )

    # The upstream extractor mmaps a float16 NPY. Give it only this subject's
    # epochs and remove the temporary file as soon as it has returned its tensors.
    with TemporaryDirectory(prefix="neuroscope-epochs-") as folder:
        path = Path(folder) / "epochs.npy"
        np.save(path, epochs.astype(np.float16), allow_pickle=False)
        subject = _extract_subject_features(
            0,
            0,
            np.arange(len(epochs)),
            -1,
            np.nan,
            path,
            features.astype(np.float32, copy=False),
        )

    branch_data = {
        key: np.expand_dims(value, 0)
        for key, value in subject.items()
        if isinstance(value, np.ndarray)
    }
    branch_data["subjs"] = np.array([0])
    dem, af = build_branch_views(branch_data)
    return {
        "M_conn": np.stack(subject["M_list"]).astype(np.float16),
        "v_stat": np.stack(subject["vs_list"]).astype(np.float32),
        "v_dyn": np.stack(subject["vd_list"]).astype(np.float32),
        "crop_sidx": np.array(subject["sidx_list"], dtype=np.int64),
        "crop_is_full": np.array(subject["full_list"], dtype=np.int8),
        "dem_branches": dem,
        "af_branches": af,
    }
