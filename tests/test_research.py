from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

import research as group
from ai import LABELS, metrics
from records import Problem, datasets, read_set, simulate, PROJECT_DIR
from src import dsp_pipeline as dsp
from team_adapter import epoch_mask, extract_subject_features


@pytest.fixture(scope="module")
def cohort():
    return group.cohort()


def test_oof_matches_summary(cohort):
    table, counts, three, two = cohort
    assert len(table) == 352 and len(three) == 88 and len(two) == 65
    assert sum(counts.values()) == 33258 and counts["sub-010"] == 638
    assert set(three.values()) == set(two.values()) == set(range(5))
    assert three["sub-010"] == two["sub-010"] == 0
    assert three["sub-003"] != two["sub-003"]
    assert set(table.loc[table.true == "FTD", "id"]).isdisjoint(two)
    summary = pd.read_csv(
        PROJECT_DIR / "results/model_comparison_3class.csv"
    ).set_index("Model")
    for name, df in table.groupby("model"):
        expected = summary.loc[group.BASELINES.get(name, "HyperBrainNet (DL)")]
        assert df.id.is_unique and len(df) == 88
        values = metrics(df)[0]
        for key, field in [
            ("Accuracy", "Acc"),
            ("Balanced Accuracy", "BalAcc"),
            ("Macro-F1", "F1"),
        ]:
            assert values[key] * 100 == pytest.approx(
                expected["OOF_Subj_" + field], abs=0.0051
            )
        assert values["AUC OvR"] == pytest.approx(expected.OOF_Subj_AUC, abs=0.0005)


def test_input_order_and_fallback():
    r = replace(simulate(), source="Derivatives", uid="")
    direct = dsp.resample_and_epoch(r.x[[r.names.index(k) for k in dsp.STD_CHANNELS]])
    epochs, f, keep = group.inputs(replace(r, x=r.x[::-1], names=r.names[::-1]))
    np.testing.assert_array_equal(epochs, direct)
    assert f.shape == (len(epochs), 275) and keep.all()
    y = epochs.copy()
    y[:, 0, 0] = np.arange(len(epochs)) * 100 + 500
    mask = epoch_mask(y)
    assert mask.sum() == int(0.75 * len(y)) and mask[0] and not mask[-1]
    with pytest.raises(Problem):
        group.inputs(r, expected=1)


def test_matching_raw_pipeline():
    rec = simulate()
    _, y, fs, _ = group.pipeline(rec, group.GroupDSP(rec.source))
    from scipy.signal import resample_poly

    filtered = dsp.preprocess_raw_eeg(rec.x, rec.names, use_ica=False)
    expected = resample_poly(filtered, 1, 2, axis=-1).astype(np.float32)
    assert fs == 250
    np.testing.assert_allclose(y, expected, atol=1e-6)


def test_locks(cohort, monkeypatch):
    _, *protocol = cohort
    r = simulate()
    for bad in [
        r,
        replace(r, source="Derivatives", fs=250),
        replace(r, source="Derivatives", uid="sub-001"),
        replace(r, source="Derivatives", uid="sub-unknown"),
    ]:
        with pytest.raises(Problem):
            group.infer_group(bad, ["LR"], protocol)
    monkeypatch.setitem(group.HASHES, "models/baselines_3class_fold0.joblib", "invalid")
    with pytest.raises(Problem):
        group.verified("models/baselines_3class_fold0.joblib")


def test_checkpoint_shapes_and_determinism():
    # Technical tensor smoke test only, not a clinical prediction or validation score.
    epochs = np.random.default_rng(10).normal(size=(24, 19, 1000)).astype("f4")
    from src.features import extract_epoch_features

    with threadpool_limits(limits=1):
        feat = extract_subject_features(epochs, extract_epoch_features(epochs))
        assert feat["M_conn"].shape == (10, 28, 19, 19)
        for binary in (False, True):
            for fold in range(5):
                scores = group.hyperbrainnet(feat, fold, binary)
                assert len(scores) == (2 if binary else 3)
                assert scores.sum() == pytest.approx(1)
                if fold == 0:
                    np.testing.assert_allclose(
                        scores, group.hyperbrainnet(feat, fold, binary), atol=1e-6
                    )


def test_explanations_follow_the_channel_order():
    from src.features import extract_epoch_features

    epochs = np.random.default_rng(10).normal(size=(24, 19, 1000)).astype("f4")
    names = dsp.STD_CHANNELS
    with threadpool_limits(limits=1):
        feat = extract_subject_features(epochs, extract_epoch_features(epochs))
        three = group.explain(feat, 0, names)
        flipped = group.explain(feat, 0, names[::-1])
        two = group.explain(feat, 0, names, binary=True)
    assert three["saliency"].shape == (3, 3, 19) and two["saliency"].shape == (3, 1, 19)
    np.testing.assert_allclose(three["saliency"].max(-1), 1, atol=1e-6)
    np.testing.assert_array_equal(flipped["saliency"], three["saliency"][..., ::-1])
    assert {k: len(v) for k, v in three["attention"].items()} == {
        "Dem vs CN": 6,
        "AD vs FTD": 5,
    }
    for weights in [*three["attention"].values(), *two["attention"].values()]:
        assert sum(weights.values()) == pytest.approx(1, abs=1e-5)


def test_raw_and_unfiltered_upload_use_auto_dsp(cohort):
    _, *protocol = cohort
    unfiltered_upload = replace(simulate(), source="Derivatives", uid="")
    assert group.needs_auto_dsp(unfiltered_upload)
    with pytest.raises(Problem, match="giống EEG Raw"):
        group.check_filtered(unfiltered_upload)
    out, errs = group.infer_group(unfiltered_upload, ["LR"], protocol, task="3class")
    assert not errs and out["LR"]["auto_dsp"] is True
    assert out["LR"]["label"] in LABELS and np.isclose(sum(out["LR"]["scores"]), 1.0)

    raw_rec = replace(simulate(), source="Raw", uid="")
    assert group.needs_auto_dsp(raw_rec)
    out_dem, errs_dem = group.infer_group(raw_rec, ["LR", "SVM", "RF"], protocol, task="dem_cn")
    assert not errs_dem and set(out_dem) == {"LR", "SVM", "RF"}
    for v in out_dem.values():
        assert v["auto_dsp"] is True and v["label"] in ("Dementia", "CN")
        assert np.isclose(sum(v["scores"]), 1.0)

    out_ac, errs_ac = group.infer_group(raw_rec, ["LR", "SVM", "RF"], protocol, task="ad_cn")
    assert not errs_ac and set(out_ac) == {"LR", "SVM", "RF"}
    for v in out_ac.values():
        assert v["label"] in ("AD", "CN") and np.isclose(sum(v["scores"]), 1.0)

    filtered = replace(unfiltered_upload, x=dsp.apply_bandpass(dsp.apply_notch(unfiltered_upload.x)))
    group.check_filtered(filtered)
    assert not group.needs_auto_dsp(filtered)


@pytest.mark.skipif(not datasets(), reason="Cần dữ liệu ds004504")
def test_filter_check_separates_real_recordings():
    for (uid, source), paths in list(datasets().items())[:12]:
        r = read_set(paths[0], source, uid)
        if source == "Derivatives":
            group.check_filtered(r)
        else:
            with pytest.raises(Problem):
                group.check_filtered(r)


@pytest.mark.skipif(
    ("sub-010", "Derivatives") not in datasets(), reason="Cần Derivatives sub-010"
)
def test_real_group_predictions(cohort):
    table, *protocol = cohort
    r = read_set(datasets()["sub-010", "Derivatives"][0], "Derivatives", "sub-010")
    out, errors = group.infer_group(r, [group.HBN, *group.BASELINES], protocol)
    assert not errors and len(out) == 4
    assert out[group.HBN]["kept"] == 638 and out[group.HBN]["total"] == 639
    assert "rows" not in out[group.HBN]
    # Separate notebook-style evaluation using the original whole-recording functions.
    import joblib
    from src.features import extract_epoch_features

    baseline = joblib.load(group.verified("models/baselines_3class_fold0.joblib"))
    ref_epochs = dsp.resample_and_epoch(
        r.x[[r.names.index(ch) for ch in dsp.STD_CHANNELS]]
    )
    ref_features = np.vstack(
        [extract_epoch_features(batch) for batch in np.array_split(ref_epochs, 10)]
    )
    for name, v in out.items():
        expected = table[(table.id == r.uid) & (table.model == name)].iloc[0]
        assert v["label"] == expected.pred
        np.testing.assert_allclose(
            v["scores"], expected[LABELS].to_numpy(dtype=float), atol=0.000051, rtol=0
        )
        if name == group.HBN:
            np.testing.assert_allclose(
                np.mean(v["pillars"], axis=0), v["scores"], atol=1e-6
            )
            continue
        reference = baseline[group.BASELINES[name]]
        if name == "RF":
            reference.n_jobs = 1
        scores = reference.predict_proba(ref_features)
        np.testing.assert_allclose(
            [x for x in v["rows"] if x is not None], scores, rtol=0, atol=1e-5
        )
        np.testing.assert_allclose(v["scores"], scores.mean(0), rtol=0, atol=1e-5)
        assert len(v["rows"]) == 639 and sum(x is None for x in v["rows"]) == 1


@pytest.mark.skipif(("sub-010", "Raw") not in datasets(), reason="Cần Raw sub-010")
def test_raw_filter_reference():
    r = read_set(datasets()["sub-010", "Raw"][0])
    filtered = dsp.apply_bandpass(dsp.apply_notch(r.x))
    scores = dsp.compute_filter_quality_metrics(r.x, filtered)
    reference = (
        pd.read_csv(PROJECT_DIR / "results/dsp_metrics_88subjects.csv")
        .set_index("participant_id")
        .loc["sub-010"]
    )
    for k, v in scores.items():
        assert v == pytest.approx(reference[k], abs=1e-5)


def test_group_multiscale_cache_matches_adapter(tmp_path):
    from src.multiscale_features import extract_or_load_hyperbrainnet_features
    from src.features import extract_epoch_features

    epochs = np.random.default_rng(88).normal(size=(24, 19, 1000)).astype("f4")
    features = extract_epoch_features(epochs)
    np.save(tmp_path / "epochs_250hz_f16.npy", epochs.astype("f2"))
    pd.DataFrame(features).to_parquet(
        tmp_path / "features_275_epochs.parquet", index=False
    )
    pd.DataFrame(
        {
            "participant_id": ["a"] * 12 + ["b"] * 12,
            "y": [0] * 12 + [2] * 12,
            "MMSE": np.nan,
        }
    ).to_csv(tmp_path / "epochs_metadata.csv", index=False)
    cached = extract_or_load_hyperbrainnet_features(tmp_path, n_jobs=1, verbose=False)
    one = extract_subject_features(epochs[12:], features[12:])
    for key in ["M_conn", "v_stat", "v_dyn", "crop_is_full"]:
        np.testing.assert_array_equal(cached[key][10:], one[key])
    for key in ["dem_branches", "af_branches"]:
        for (k, v), (key2, val) in zip(cached[key], one[key], strict=True):
            assert k == key2
            np.testing.assert_array_equal(v[1], val[0])


def test_paired_audit_metrics():
    from audit_ui import paired_scores, MODEL, TASKS, METRICS

    for task in TASKS.values():
        for metric in METRICS.values():
            scores, epochs = paired_scores(task, metric)
            assert epochs == [34220, 33258]
            assert np.isfinite(scores.to_numpy()).all()
            assert scores.shape == (4 if task == "dem_vs_cn_88" else 6, 2)
    frame, _ = paired_scores("three_class_88", "macro_auc")
    assert frame.loc[MODEL].tolist() == [0.8239, 0.8651]
    frame, _ = paired_scores("ad_vs_cn_65", "macro_auc")
    assert frame.loc[MODEL].tolist() == [0.9406, 0.9119]
