"""Fast checks on synthetic data (no dataset needed):  python -m pytest tests -q"""

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src import epoch_cache
from src.dsp_pipeline import STD_CHANNELS
from src.hyperbrainnet import (
    FastMSRDCNetAxis, chain_exact_3class, pack_axis_state, train_pillar1_fold, train_pillar2_axis_fold,
    unpack_axis_state,
)
from src.inference import load_checkpoint, n_seeds, predict_3class, predict_pillar1, predict_pillar2_axis
from src.multiprotocol import load_multiprotocol_audit, subject_metrics, summarize_repeats

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def feat():
    """12 synthetic subjects (4 per class), 3 views each, with the real tensor layout."""
    rng = np.random.default_rng(0)
    subj_y = np.repeat([0, 1, 2], 4)
    sidx = np.repeat(np.arange(12), 3)
    crop_y = subj_y[sidx]

    def noisy(shape):
        shift = crop_y.reshape((-1,) + (1,) * (len(shape) - 1))
        return (rng.normal(size=shape) + 0.5 * shift).astype(np.float32)

    return {
        "subj_y": subj_y, "crop_sidx": sidx, "crop_y": crop_y,
        "crop_is_full": np.tile([1, 0, 0], 12).astype(np.int8),
        "M_conn": noisy((36, 28, 19, 19)), "v_stat": noisy((36, 20)), "v_dyn": noisy((36, 30)),
        "dem_branches": [("a", rng.normal(size=(12, 6)).astype(np.float32)),
                         ("b", rng.normal(size=(12, 9)).astype(np.float32))],
        "af_branches": [("c", rng.normal(size=(12, 5)).astype(np.float32)),
                        ("d", rng.normal(size=(12, 4)).astype(np.float32))],
    }


TR, TE = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10]), np.array([3, 7, 11])


def test_checkpoint_reproduces_the_seed_ensemble(feat, tmp_path):
    y = feat["subj_y"]
    p1, _, _, ck1 = train_pillar1_fold(feat, TR, TE, n_seeds=2, epochs=2, device=CPU, collect_logs=False)
    kw = dict(n_seeds=3, epochs=3, device=CPU, collect_logs=False)
    p_dem, _, _, ck_dem = train_pillar2_axis_fold(feat["dem_branches"], TR, (y[TR] != 2).astype(np.float32), TE, **kw)
    dem = TR[y[TR] != 2]
    p_af, _, _, ck_af = train_pillar2_axis_fold(feat["af_branches"], dem, (y[dem] == 0).astype(np.float32), TE, **kw)

    path = str(tmp_path / "fold.pt")
    torch.save({"pillar1": ck1, "pillar2_dem": ck_dem, "pillar2_af": ck_af}, path)
    ckpt = load_checkpoint(path)
    assert (n_seeds(ckpt["pillar1"]), n_seeds(ckpt["pillar2_dem"]), n_seeds(ckpt["pillar2_af"])) == (2, 3, 3)

    q1, q2, fused = predict_3class(ckpt, feat, TE)
    np.testing.assert_allclose(q1, p1, atol=1e-5)
    np.testing.assert_allclose(q2, chain_exact_3class(p_dem, p_af), atol=1e-5)
    np.testing.assert_allclose(fused, 0.5 * q1 + 0.5 * q2, atol=1e-6)


def test_binary_checkpoint_reproduces_the_seed_ensemble(feat):
    y = feat["subj_y"]
    tr, te = TR[y[TR] != 1], TE[y[TE] != 1]
    p1, _, _, ck = train_pillar1_fold(
        feat, tr, te, n_out=1, y_crop_override=(feat["crop_y"] == 0).astype(np.float32),
        n_seeds=2, epochs=2, device=CPU, collect_logs=False)
    np.testing.assert_allclose(predict_pillar1(ck, feat, te, n_out=1), p1, atol=1e-5)
    p2, _, _, ck = train_pillar2_axis_fold(
        feat["dem_branches"], tr, (y[tr] == 0).astype(np.float32), te, n_seeds=2, epochs=2, device=CPU, collect_logs=False)
    np.testing.assert_allclose(predict_pillar2_axis(ck, feat["dem_branches"], te), p2, atol=1e-5)


def test_packed_axis_state_is_smaller_and_equivalent():
    torch.manual_seed(0)
    dims = [40, 25, 60]
    model = FastMSRDCNetAxis(dims).eval()
    x = torch.randn(7, sum(dims))
    packed = pack_axis_state(model)
    assert packed["W_enc.weight"].numel() == sum(dims) * model.emb_dim
    for state in (packed, model.state_dict()):
        torch.testing.assert_close(unpack_axis_state(state, dims)(x), model(x))


def test_committed_checkpoints_still_load():
    paths = sorted(glob.glob(os.path.join(ROOT, "models", "hyperbrainnet_*.pt")))
    assert paths
    for path in paths:
        assert n_seeds(load_checkpoint(path)["pillar1"]) >= 1


def test_epoch_cache_layout(tmp_path, monkeypatch):
    data, res = tmp_path / "Data", tmp_path / "results"
    data.mkdir()
    (data / "participants.tsv").write_text(
        "participant_id\tGender\tAge\tGroup\tMMSE\nsub-001\tF\t57\tA\t16\nsub-002\tM\t60\tC\t30 \n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="2/2 derivatives"):
        epoch_cache.build_epoch_cache(str(data), str(res), n_jobs=1)

    import mne
    info = mne.create_info(STD_CHANNELS[::-1], 500.0, "eeg")  # stored in another channel order
    gains = np.arange(1, 20)[:, None] * 1e-6
    n_samples = {"sub-001": 6000, "sub-002": 4000}
    for sid in n_samples:
        d = data / "derivatives" / sid / "eeg"
        d.mkdir(parents=True)
        (d / f"{sid}_task-eyesclosed_eeg.set").touch()

    def fake_reader(path, **_):
        sid = os.path.basename(path)[:7]
        x = np.random.default_rng(1).normal(size=(19, n_samples[sid])) * gains
        return mne.io.RawArray(x[::-1], info.copy(), verbose="ERROR")

    monkeypatch.setattr(epoch_cache.mne.io, "read_raw_eeglab", fake_reader)
    epoch_cache.build_epoch_cache(str(data), str(res), n_jobs=1, verbose=False)
    meta = pd.read_csv(res / epoch_cache.METADATA_FILE)
    epochs = np.load(res / epoch_cache.EPOCHS_FILE).astype(np.float32)
    assert meta.groupby("participant_id").size().to_dict() == {"sub-001": 5, "sub-002": 3}
    assert meta["MMSE"].tolist() == [16.0] * 5 + [30.0] * 3
    assert epochs.shape == (8, 19, 1000)
    assert pd.read_parquet(res / epoch_cache.FEATURES_FILE).shape == (8, 275)
    assert np.all(np.diff(epochs.std(axis=(0, 2))) > 0)  # channels are back in STD_CHANNELS order


def test_metrics_and_missing_audit(tmp_path):
    y = np.array([0, 0, 1, 1, 2, 2])
    m = subject_metrics(y, np.eye(3)[y])
    assert m["acc"] == m["bal_acc"] == m["recall_ftd"] == 100.0 and m["macro_auc"] == 1.0
    s = summarize_repeats(y, [np.eye(3)[y], np.eye(3)[np.zeros(6, int)]])
    assert s["mean"]["acc"] == pytest.approx(66.67, abs=0.01) and len(s["per_repeat"]) == 2
    assert load_multiprotocol_audit(str(tmp_path)) is None


def test_notebooks_have_no_machine_specific_paths():
    paths = glob.glob(os.path.join(ROOT, "notebooks", "*.ipynb"))
    assert paths
    for path in paths:
        with open(path, encoding="utf-8") as f:
            code = "\n".join("".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code")
        assert not re.search(r"[A-Za-z]:\\\\?Users|/home/|/Users/", code), path
