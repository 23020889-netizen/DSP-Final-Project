"""NeuroScope adapter for the team's ds004504 artifacts from commit 149aacf."""

from dataclasses import dataclass
import hashlib
import warnings
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from records import Problem, PROJECT_DIR
from ai import LABELS, aggregate, align, require
from team_adapter import epoch_mask, extract_subject_features, resample_eeg

VERSION = "ds004504 · 149aacf"
HBN = "HyperBrainNet"
BASELINES = {"LR": "Logistic Regression", "SVM": "SVM (RBF)", "RF": "Random Forest"}
HASHES = {
    path: digest
    for digest, path in (
        line.split()
        for line in Path(__file__).with_name("research.sha256").read_text().splitlines()
    )
}


def verified(path):
    """Only deserialize the original local files. Check and read the same bytes."""
    content = (PROJECT_DIR / path).read_bytes()
    if path.endswith((".csv", ".json")):
        content = content.replace(b"\r\n", b"\n")
    require(
        hashlib.sha256(content).hexdigest() == HASHES[path],
        "Tệp khác bản đã kiểm chứng · " + path,
    )
    return BytesIO(content)


def folds(meta, binary=False):
    """Notebook 04 splits epochs by participant, with separate splits for AD/CN."""
    from sklearn.model_selection import StratifiedGroupKFold

    if binary:
        meta = meta[meta.y != 1]
    groups = meta.participant_id.to_numpy()
    y = (meta.y == 0).astype(int) if binary else meta.y
    result = {}
    for i, (train, test) in enumerate(StratifiedGroupKFold(5).split(meta, y, groups)):
        ids = set(groups[test])
        require(
            ids.isdisjoint(groups[train]) and ids.isdisjoint(result),
            "Trùng người giữa các tập.",
        )
        result.update(dict.fromkeys(ids, i))
    require(set(result) == set(groups), "Thiếu người trong fold.")
    return result


def cohort():
    import sklearn

    require(
        sklearn.__version__ == "1.8.0",
        "Cần scikit-learn 1.8.0 để khớp checkpoint và fold.",
    )
    meta = pd.read_csv(verified("results/epochs_metadata.csv"))
    predictions = pd.read_csv(
        verified("results/subject_predictions_3class.csv")
    ).set_index("participant_id")
    counts = meta.groupby("participant_id").size()
    require(
        predictions.index.is_unique
        and len(counts) == 88
        and set(counts.index) == set(predictions.index)
        and (
            meta.y.map(dict(enumerate(LABELS)))
            == meta.participant_id.map(predictions.True_Label)
        ).all(),
        "Bảng dự đoán và metadata không khớp.",
    )
    test = folds(meta)
    logs = pd.read_csv(verified("results/baselines_training_logs.csv"))
    tables = []
    for model, suffix in [
        (HBN, HBN),
        ("LR", "Logistic"),
        ("SVM", "SVM"),
        ("RF", "Random"),
    ]:
        p = predictions
        scores = np.column_stack(
            [p["P_AD_" + suffix], p["P_FTD_" + suffix], 1 - p["P_Dem_" + suffix]]
        )
        # The three exported columns are rounded independently to 4 decimals.
        require(
            np.isfinite(scores).all()
            and (scores >= 0).all()
            and (scores <= 1).all()
            and np.allclose(scores.sum(1), 1, atol=0.00011, rtol=0),
            "Sai điểm đã lưu.",
        )
        df = pd.DataFrame(
            dict(
                id=p.index,
                model=model,
                version=VERSION,
                condition="Derivatives",
                experiment="E5",
                source="Derivatives",
                fold=p.index.map(test).astype(str),
                true=p.True_Label.values,
                pred=p["Pred_" + suffix].values,
            )
        )
        df[LABELS] = scores
        require(
            (df.pred == df[LABELS].idxmax(axis=1)).all(),
            "Điểm không khớp dự đoán đã lưu.",
        )
        if model in BASELINES:
            for number, rows in df.groupby("fold"):
                log = logs[
                    (logs.task == "3class")
                    & (logs.model == BASELINES[model])
                    & (logs.fold == int(number) + 1)
                ]
                require(
                    len(log) == 1
                    and abs(
                        100 * (rows.true == rows.pred).mean() - log.val_subj_acc.iloc[0]
                    )
                    < 0.0051,
                    "Fold không khớp log baseline.",
                )
        tables.append(df)
    return (
        pd.concat(tables, ignore_index=True),
        counts.to_dict(),
        test,
        folds(meta, True),
    )


@dataclass(frozen=True)
class GroupDSP:
    source: str
    ica: bool = False
    noise: str = "Không"
    rate: int = 250
    limit: int = 300


DERIV = GroupDSP("Derivatives")


def check_record(r, source):
    from src.dsp_pipeline import STD_CHANNELS

    require(r.source == source, "Cần bản ghi Derivatives của ds004504.")
    require(r.fs == 500 and r.sec >= 4, "Cần EEG 500 Hz dài ít nhất 4 giây.")
    require(
        not r.flat and set(r.names) == set(STD_CHANNELS),
        "Cần đủ 19 kênh chuẩn, không có kênh phẳng.",
    )


def check_filtered(r):
    """
    Uploads carry whatever source the user picked. ds004504 Derivatives are band-passed to 0.5-45 Hz,
    so almost nothing is left above 46 Hz. Power 46-100 Hz over 1-40 Hz, median of the channels, on the
    88 + 88 recordings: Derivatives <= 0.0006, Raw >= 0.028.
    """
    from scipy.signal import welch

    if not hasattr(r, "_high_ratio"):
        f, p = welch(r.x, r.fs, nperseg=int(2 * r.fs), axis=-1)
        high = p[:, (f >= 46) & (f <= 100)].sum(1)
        r._high_ratio = np.median(high / p[:, (f >= 1) & (f <= 40)].sum(1))
    require(
        r._high_ratio < 0.004,
        "Tệp còn nhiều năng lượng trên 45 Hz nên giống EEG Raw. AI chỉ nhận Derivatives đã lọc 0,5–45 Hz.",
    )


def pipeline(r, config):
    from src.dsp_pipeline import STD_CHANNELS, preprocess_raw_eeg
    from threadpoolctl import threadpool_limits

    check_record(r, config.source)
    order = [r.names.index(ch) for ch in STD_CHANNELS]
    x = r.x[order]
    info = {}
    if config.source != "Derivatives":
        try:
            from sklearn.exceptions import ConvergenceWarning

            with threadpool_limits(limits=1, user_api="blas"), warnings.catch_warnings(
                record=True
            ) as emitted:
                warnings.simplefilter("always", ConvergenceWarning)
                stages = preprocess_raw_eeg(x, use_ica=config.ica, return_stages=True)
            info["unconverged"] = any(
                issubclass(w.category, ConvergenceWarning) for w in emitted
            )
            x = stages["ica"]
            info["rejected"] = stages["ica_rejected"]
            del stages
        except Exception as exc:
            raise Problem(
                "Không chạy được DSP nhóm. Kiểm tra tín hiệu và cấu hình ICA."
            ) from exc
    y = resample_eeg(x)[np.argsort(order)]
    require(np.isfinite(y).all(), "Đầu ra DSP không hữu hạn.")
    return r.x, y, 250, info


def windows(y):
    frames = np.lib.stride_tricks.sliding_window_view(y, 1000, axis=1)[
        :, ::500
    ].transpose(1, 0, 2)
    return frames, epoch_mask(frames)


def inputs(r, expected=None):
    from src.dsp_pipeline import STD_CHANNELS
    from src.features import extract_epoch_features

    _, y, _, _ = pipeline(r, DERIV)
    frames, keep = windows(y[[r.names.index(ch) for ch in STD_CHANNELS]])
    require(
        expected is None or keep.sum() == expected,
        "Số epoch khác metadata. Kiểm tra đúng bản ghi Derivatives.",
    )
    epochs = frames[keep]
    require(
        len(epochs) and np.max(np.abs(epochs)) <= np.finfo(np.float16).max,
        "Biên độ không phù hợp.",
    )
    features = np.vstack(
        [extract_epoch_features(epochs[i : i + 32]) for i in range(0, len(epochs), 32)]
    )
    require(
        features.shape == (len(epochs), 275) and np.isfinite(features).all(),
        "Sai 275 đặc trưng DSP.",
    )
    return epochs, features, keep


def load_fold(fold, binary=False):
    from src.inference import load_checkpoint, n_seeds

    task = "ad_cn" if binary else "3class"
    ckpt = load_checkpoint(verified(f"models/hyperbrainnet_{task}_fold{fold}.pt"))
    axes = ["pillar2"] if binary else ["pillar2_dem", "pillar2_af"]
    require(
        n_seeds(ckpt["pillar1"]) == 3 and all(n_seeds(ckpt[k]) == 5 for k in axes),
        "Checkpoint thiếu seed của HyperBrainNet.",
    )
    return ckpt


def explain(feat, fold, names, binary=False):
    """Saliency (seed, class, electrode in the order of `names`) and branch attention of each axis."""
    from src.dsp_pipeline import STD_CHANNELS
    from src.inference import explain_3class, explain_ad_cn

    result = (explain_ad_cn if binary else explain_3class)(
        load_fold(fold, binary), feat, [0]
    )
    order = [STD_CHANNELS.index(n) for n in names]
    result["saliency"] = result["saliency"][..., order]
    require(np.isfinite(result["saliency"]).all(), "Bản đồ XAI không hữu hạn.")
    return result


def hyperbrainnet(feat, fold, binary=False, *, return_pillars=False):
    import torch
    from src.inference import predict_3class, predict_ad_cn

    ckpt = load_fold(fold, binary)
    with torch.inference_mode():
        predict = predict_ad_cn if binary else predict_3class
        predictions = predict(ckpt, feat, [0])
    if binary:
        probabilities = [float(v[0]) for v in predictions]
        require(all(0 <= ad <= 1 for ad in probabilities), "Sai điểm AD/CN.")
        first, second, fused = [np.array([ad, 1 - ad]) for ad in probabilities]
    else:
        first, second, fused = align(np.vstack(predictions), LABELS)
    return (fused, (first, second)) if return_pillars else fused


def infer_group(r, selected, protocol, binary=False):
    """Share extraction between models in a single request."""
    import joblib
    from threadpoolctl import threadpool_limits

    counts, three, two = protocol
    check_record(r, "Derivatives")
    if not r.uid:
        check_filtered(r)
    fold = (two if binary else three).get(r.uid) if r.uid else 0
    require(fold is not None, "Không có fold kiểm tra phù hợp.")
    require(
        selected and set(selected) <= ({HBN} if binary or fold else {HBN, *BASELINES}),
        "Model không có checkpoint cho fold này.",
    )
    start = perf_counter()
    expected = counts.get(r.uid)
    reused, epochs = hasattr(r, "_features"), None
    if not reused:
        # Features depend on the read-only EEG alone, so they stay with the record (about 1 MB).
        epochs, features, keep = inputs(r, expected)
        r._features = features, keep
    features, keep = r._features
    preparation = perf_counter() - start
    outputs, errors = {}, []
    bundle = None
    for name in selected:
        tick = perf_counter()
        try:
            entry = dict(
                fold=str(fold),
                version=VERSION,
                experiment="AD/CN" if binary else "E5",
                config=DERIV,
                kept=int(keep.sum()),
                total=len(keep),
                preparation=preparation,
                reused=reused,
            )
            if name == HBN:
                import torch  # Load OpenMP before entering threadpool_limits.

                require(len(features) >= 6, "Cần ít nhất 6 epoch cho HyperBrainNet.")
                if not hasattr(r, "_subject") and epochs is None:
                    epochs = inputs(r, expected)[0]
                with threadpool_limits(limits=1):
                    if not hasattr(r, "_subject"):
                        r._subject = extract_subject_features(epochs, features)
                    feat = r._subject
                    scores, entry["pillars"] = hyperbrainnet(
                        feat, fold, binary, return_pillars=True
                    )
                    entry["xai"] = explain(feat, fold, r.names, binary)
                label = (["AD", "CN"] if binary else LABELS)[np.argmax(scores)]
            else:
                if bundle is None:
                    bundle = joblib.load(
                        verified("models/baselines_3class_fold0.joblib")
                    )
                model = bundle[BASELINES[name]]
                require(
                    model.n_features_in_ == 275
                    and np.array_equal(model.classes_, [0, 1, 2]),
                    "Sai cấu hình baseline.",
                )
                if name == "RF":
                    model.n_jobs = 1
                pred = align(model.predict_proba(features), LABELS)
                rows = [None] * len(keep)
                for i, v in zip(np.flatnonzero(keep), pred, strict=True):
                    rows[i] = v
                label, scores = aggregate(rows)
                entry["rows"] = rows
            outputs[name] = dict(
                entry, label=label, scores=scores, elapsed=perf_counter() - tick
            )
        except Exception as exc:
            errors.append(
                name
                + " · "
                + (
                    str(exc)
                    if isinstance(exc, Problem)
                    else type(exc).__name__ + " · kiểm tra checkpoint và thư viện CPU"
                )
            )
    return outputs, errors
