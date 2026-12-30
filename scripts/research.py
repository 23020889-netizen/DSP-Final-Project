"""NeuroScope adapter for the team's ds004504 artifacts."""

from dataclasses import dataclass
import hashlib
import math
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
TASK_LABELS = {
    "3class": list(LABELS),
    "ad_cn": ["AD", "CN"],
    "dem_cn": ["Dementia", "CN"],
}
HASHES = {
    path: digest
    for digest, path in (
        line.split()
        for line in Path(__file__).with_name("research.sha256").read_text().splitlines()
        if line.strip()
    )
}


def verified(path):
    """Only deserialize the original local files. Check and read the same bytes."""
    content = (PROJECT_DIR / path).read_bytes()
    if path.endswith((".csv", ".json")):
        content = content.replace(b"\r\n", b"\n")
    require(
        path in HASHES and hashlib.sha256(content).hexdigest() == HASHES[path],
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


def binary_oof_table(two_folds):
    """Load verified per-subject AD vs CN OOF probabilities (65 subjects, 4 models)."""
    p = pd.read_csv(verified("results/subject_predictions_ad_cn.csv")).set_index(
        "participant_id"
    )
    tables = []
    for model, suffix in [
        (HBN, HBN),
        ("LR", "Logistic"),
        ("SVM", "SVM"),
        ("RF", "Random"),
    ]:
        p_ad = p["P_AD_" + suffix].to_numpy(dtype=float)
        df = pd.DataFrame(
            dict(
                id=p.index,
                model=model,
                version=VERSION,
                condition="Derivatives",
                experiment="AD/CN",
                source="Derivatives",
                fold=p.index.map(two_folds).astype(str),
                true=p.True_Label.values,
                pred=p["Pred_" + suffix].values,
                AD=p_ad,
                CN=1.0 - p_ad,
            )
        )
        tables.append(df)
    return pd.concat(tables, ignore_index=True)


@dataclass(frozen=True)
class GroupDSP:
    source: str
    ica: bool = False
    noise: str = "Không"
    rate: int = 250
    limit: int = 300


DERIV = GroupDSP("Derivatives")
RAW_AUTO = GroupDSP("Raw")


def check_record(r, source=None):
    from src.dsp_pipeline import STD_CHANNELS

    if source is not None:
        require(r.source == source, f"Cần bản ghi {source} của ds004504.")
    else:
        require(
            r.source != "Mô phỏng",
            "Không phân loại bệnh trên EEG mô phỏng. Mở EEG thật ở Tổng quan hoặc vào Đánh giá để xem kết quả đã lưu.",
        )
        require(
            r.source in ("Derivatives", "Raw"),
            "Chỉ hỗ trợ EEG thực (Raw hoặc Derivatives).",
        )
    require(r.fs == 500 and r.sec >= 4, "Cần EEG 500 Hz dài ít nhất 4 giây.")
    require(
        not r.flat and set(r.names) == set(STD_CHANNELS),
        "Cần đủ 19 kênh chuẩn, không có kênh phẳng.",
    )


def _high_freq_ratio(r):
    from scipy.signal import welch

    if not hasattr(r, "_high_ratio"):
        f, p = welch(r.x, r.fs, nperseg=int(2 * r.fs), axis=-1)
        high = p[:, (f >= 46) & (f <= 100)].sum(1)
        low = np.maximum(p[:, (f >= 1) & (f <= 40)].sum(1), 1e-18)
        r._high_ratio = float(np.median(high / low))
    return r._high_ratio


def check_filtered(r):
    """
    ds004504 Derivatives are band-passed to 0.5-45 Hz, leaving almost no energy above 46 Hz.
    Ratio of 46-100 Hz over 1-40 Hz (channel median): Derivatives <= 0.0006, Raw >= 0.028.
    """
    require(
        _high_freq_ratio(r) < 0.004,
        "Tệp còn nhiều năng lượng trên 45 Hz nên giống EEG Raw. AI chỉ nhận Derivatives đã lọc 0,5–45 Hz.",
    )


def needs_auto_dsp(r):
    """Return True if a recording is Raw or an unfiltered external upload (>45 Hz energy)."""
    if r.source == "Raw":
        return True
    if not r.uid and _high_freq_ratio(r) >= 0.004:
        return True
    return False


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


def auto_dsp_for_ai(r):
    """
    For Raw recordings or unfiltered external uploads, apply zero-phase Notch 50 Hz (Q=30)
    + Butterworth 0.5-45 Hz SOS while preserving the original reference (A1-A2) so Log-PSD
    aligns with official Derivatives (r = 0.9887), then polyphase resample to 250 Hz.
    """
    from scipy.signal import resample_poly
    from src.dsp_pipeline import STD_CHANNELS, apply_notch, apply_bandpass

    check_record(r, None)
    order = [r.names.index(ch) for ch in STD_CHANNELS]
    x = r.x[order]
    x_flt = apply_bandpass(
        apply_notch(x, fs=r.fs, f0=50.0, q=30.0),
        fs=r.fs,
        lowcut=0.5,
        highcut=45.0,
        order=4,
    )
    fs_int = int(round(r.fs))
    if fs_int == 500:
        y = resample_eeg(x_flt)
    else:
        g = math.gcd(250, fs_int)
        y = resample_poly(x_flt, up=250 // g, down=fs_int // g, axis=-1).astype(
            np.float32
        )
    require(np.isfinite(y).all(), "Đầu ra lọc tự động DSP không hữu hạn.")
    return y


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


def inputs_raw_auto(r):
    from src.features import extract_epoch_features

    y_std = auto_dsp_for_ai(r)
    frames, keep = windows(y_std)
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


def _collapse_dem_cn(scores_3c):
    """Collapse [P(AD), P(FTD), P(CN)] -> [P(Dementia), P(CN)]."""
    arr = np.asarray(scores_3c, dtype=float)
    p_cn = float(arr[2])
    return np.array([1.0 - p_cn, p_cn], dtype=float)


def infer_group(r, selected, protocol, binary=False, task=None):
    """
    Share extraction between models in a single request.
    Supports:
      - task='3class' (AD / FTD / CN, 5 folds for HyperBrainNet + LR/SVM/RF)
      - task='ad_cn'  (AD / CN, 5 folds for HyperBrainNet + LR/SVM/RF)
      - task='dem_cn' (Dementia vs CN derived from 3-class P(AD)+P(FTD) vs P(CN))
      - Raw & unfiltered external uploads via automatic Notch 50 Hz + BP 0.5-45 Hz (A1-A2)
    """
    import joblib
    from threadpoolctl import threadpool_limits

    if task is None:
        task = "ad_cn" if binary else "3class"
    require(task in TASK_LABELS, "Bài toán không hợp lệ.")
    is_ad_cn = task == "ad_cn"
    is_dem_cn = task == "dem_cn"
    classes = TASK_LABELS[task]

    counts, three, two = protocol
    check_record(r, None)
    auto_dsp = needs_auto_dsp(r)
    fold = (two if is_ad_cn else three).get(r.uid) if r.uid else 0
    require(fold is not None, "Không có fold kiểm tra cho bản ghi ở bài toán này.")
    require(
        selected and set(selected) <= {HBN, *BASELINES},
        "Model không hợp lệ.",
    )

    start = perf_counter()
    expected = None if auto_dsp else counts.get(r.uid)
    feat_key = (r.source, auto_dsp)
    reused = getattr(r, "_features_key", None) == feat_key and hasattr(r, "_features")
    epochs = None
    if not reused:
        # Features depend on the read-only EEG alone, so they stay with the record (~1 MB).
        epochs, features, keep = inputs_raw_auto(r) if auto_dsp else inputs(r, expected)
        r._features = features, keep
        r._features_key = feat_key
        if hasattr(r, "_subject"):
            delattr(r, "_subject")
    features, keep = r._features
    preparation = perf_counter() - start

    outputs, errors = {}, []
    bundle = None
    baseline_file = (
        f"models/baselines_ad_cn_fold{fold}.joblib"
        if is_ad_cn
        else f"models/baselines_3class_fold{fold}.joblib"
    )
    exp_tag = (
        "Raw → Notch+BP"
        if auto_dsp
        else ("AD/CN" if is_ad_cn else ("Dem/CN" if is_dem_cn else "E5"))
    )

    for name in selected:
        tick = perf_counter()
        try:
            entry = dict(
                fold=str(fold),
                version=VERSION,
                experiment=exp_tag,
                config=RAW_AUTO if auto_dsp else DERIV,
                kept=int(keep.sum()),
                total=len(keep),
                preparation=preparation,
                reused=reused,
                auto_dsp=auto_dsp,
                task=task,
                classes=classes,
            )
            if name == HBN:
                import torch  # Load OpenMP before entering threadpool_limits.

                require(len(features) >= 6, "Cần ít nhất 6 epoch cho HyperBrainNet.")
                if not hasattr(r, "_subject") and epochs is None:
                    epochs = (inputs_raw_auto(r) if auto_dsp else inputs(r, expected))[0]
                with threadpool_limits(limits=1):
                    if not hasattr(r, "_subject"):
                        r._subject = extract_subject_features(epochs, features)
                    feat = r._subject
                    raw_scores, raw_pillars = hyperbrainnet(
                        feat, fold, is_ad_cn, return_pillars=True
                    )
                    entry["xai"] = explain(feat, fold, r.names, is_ad_cn)
                if is_dem_cn:
                    scores = _collapse_dem_cn(raw_scores)
                    entry["pillars"] = tuple(_collapse_dem_cn(p) for p in raw_pillars)
                    entry["scores_3class"] = raw_scores
                else:
                    scores = raw_scores
                    entry["pillars"] = raw_pillars
                label = classes[int(np.argmax(scores))]
            else:
                if bundle is None:
                    bundle = joblib.load(verified(baseline_file))
                model = bundle[BASELINES[name]]
                require(model.n_features_in_ == 275, "Sai cấu hình baseline.")
                if name == "RF":
                    model.n_jobs = 1
                proba = model.predict_proba(features)
                if is_ad_cn:
                    require(
                        np.array_equal(model.classes_, [0, 1]),
                        "Sai thứ tự lớp baseline AD/CN.",
                    )
                    # Notebook 04: y=1 is AD, y=0 is CN -> reorder to [AD, CN]
                    pred = np.column_stack([proba[:, 1], proba[:, 0]])
                    rows = [None] * len(keep)
                    for i, v in zip(np.flatnonzero(keep), pred, strict=True):
                        rows[i] = v
                    scores = pred.mean(axis=0)
                    label = classes[int(np.argmax(scores))]
                else:
                    require(
                        np.array_equal(model.classes_, [0, 1, 2]),
                        "Sai thứ tự lớp baseline 3 lớp.",
                    )
                    pred3 = align(proba, LABELS)
                    if is_dem_cn:
                        pred2 = np.column_stack(
                            [pred3[:, 0] + pred3[:, 1], pred3[:, 2]]
                        )
                        rows = [None] * len(keep)
                        for i, v in zip(np.flatnonzero(keep), pred2, strict=True):
                            rows[i] = v
                        scores = pred2.mean(axis=0)
                        label = classes[int(np.argmax(scores))]
                        entry["scores_3class"] = pred3.mean(axis=0)
                    else:
                        rows = [None] * len(keep)
                        for i, v in zip(np.flatnonzero(keep), pred3, strict=True):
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
