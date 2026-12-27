import json, time
from pathlib import Path
import numpy as np
from scipy.special import softmax
from records import Problem
from dsp import Config, process, epochs, filters
from bridge import TeamConfig, team_config, team_process, feature_table
from importlib.util import find_spec

ROOT = Path(__file__).resolve().parents[1] / "models"
MODELS = ["EEGNet", "LR", "SVM", "RF"]
LABELS = ["AD", "FTD", "CN"]
COLORS = ["#B4533C", "#7357AA", "#24765B"]


def require(ok, msg):
    if not ok:
        raise Problem(msg)


def split_ok(m, uid):
    try:
        a, b, c = [m[k] for k in ("train", "validation", "test")]
        return bool(
            uid
            and m["fold"]
            and a
            and all(
                isinstance(v, list)
                and len(v) == len(set(v))
                and all(isinstance(i, str) and i and i == i.strip() for i in v)
                for v in [a, b, c]
            )
            and uid in c
            and not (set(a) & set(c) or set(b) & set(c) or set(a) & set(b))
        )
    except (KeyError, TypeError):
        return False


def config(m):
    if m["pipeline"] == "team-v1":
        return team_config(m)
    d = m["dsp"]
    require(
        set(d) == set("notch q low high order car rate limit".split())
        and type(d["car"]) is bool
        and all(
            type(d[k]) in (int, float) and np.isfinite(d[k]) and d[k] >= 0
            for k in d
            if k != "car"
        ),
        "Thiếu hoặc sai tham số DSP",
    )
    require(
        type(d["order"]) is int and d["limit"] >= 0 and (d["rate"] or m["fs"]) == 250,
        "Sai fs đích",
    )
    c = Config(**d)
    filters(c, m["fs"])
    return c


def checkpoint(m):
    return trusted_file(m["checkpoint"])


def trusted_file(name):
    p = (ROOT / name).resolve()
    require(
        p.is_relative_to(ROOT.resolve()) and p.is_file() and p.stat().st_size > 0,
        "Thiếu checkpoint tin cậy",
    )
    return p


def validate(m, r=None):
    require(
        m["name"] in MODELS
        and m["version"]
        and m["architecture"]
        and m["fold"]
        and m["source"] in ["Raw", "Derivatives"],
        "Thiếu định danh",
    )
    require(
        sorted(m["classes"]) == sorted(LABELS)
        and len(set(m["channels"])) == len(m["channels"]) == 19,
        "Sai lớp hoặc kênh",
    )
    require(
        m["pipeline"] in ("sos-car-poly-v1", "team-v1")
        and isinstance(m["fs"], (int, float))
        and np.isfinite(m["fs"])
        and m["fs"] > 0
        and all(isinstance(n, str) and n.strip() for n in m["channels"])
        and m["unit"] == "uV"
        and m["shape"] == [19, 1000]
        and m["stride"] == 500
        and m["normalize"] in ["none", "channel_z_epoch"],
        "Sai hợp đồng tensor",
    )
    require(
        m["output"]
        in (
            ["logits", "probabilities"]
            if m["name"] == "EEGNet"
            else ["probabilities", "decision"]
        ),
        "Sai đầu ra",
    )
    require(
        m["aggregation"] == ("majority" if m["output"] == "decision" else "mean"),
        "Sai tổng hợp",
    )
    if m["name"] != "EEGNet":
        require(
            isinstance(m["features"], list)
            and m["features"]
            and len(set(m["features"])) == len(m["features"])
            and m["scaler"] in ("pipeline", "separate"),
            "Thiếu đặc trưng hoặc scaler",
        )
    if m["name"] != "EEGNet" and m["scaler"] == "separate":
        trusted_file(m["scaler_file"])
    if m["name"] == "EEGNet":
        require(
            m.get("format", "torchscript") in ("torchscript", "state_dict"),
            "Sai định dạng EEGNet",
        )
    config(m)
    if r is not None:
        require(r.source == m["source"] and r.fs == m["fs"], "Sai nguồn hoặc fs")
        require(
            not r.flat and set(r.names) == set(m["channels"]),
            "Kênh phẳng hoặc không khớp",
        )
        require(
            split_ok(m, r.uid) if r.uid else m.get("external") is True,
            "Thiếu bằng chứng fold hoặc quyền chạy upload",
        )
    checkpoint(m)


def catalog():
    valid = []
    issues = {}
    for path in sorted(ROOT.glob("*.manifest.json")):
        name = path.stem
        try:
            m = json.loads(path.read_text())
            name = str(m["name"])
            validate(m)
            need = ["torch"] if m["name"] == "EEGNet" else ["project_features"]
            if m["pipeline"] == "team-v1" or m.get("format") == "state_dict":
                need.append("team_bridge")
            for module in need:
                require(find_spec(module) is not None, "Thiếu " + module)
            valid.append(m)
        except Problem as e:
            issues[name] = str(e)
        except (ValueError, KeyError, OSError, TypeError, AttributeError) as e:
            issues[name] = "Manifest không hợp lệ · " + str(e)[:80]
    return valid, issues


def align(scores, classes):
    v = np.asarray(scores, float)
    require(
        sorted(classes) == sorted(LABELS)
        and v.ndim == 2
        and v.shape[1] == 3
        and np.isfinite(v).all()
        and (v >= 0).all()
        and (v <= 1).all()
        and np.allclose(v.sum(1), 1, atol=1e-5),
        "Điểm lớp không hợp lệ",
    )
    return v[:, [classes.index(k) for k in LABELS]]


def aggregate(rows):
    valid = [row for row in rows if row is not None]
    if not valid:
        return None, None
    if isinstance(valid[0], str):
        counts = [valid.count(k) for k in LABELS]
        return (
            LABELS[np.argmax(counts)] if counts.count(max(counts)) == 1 else None
        ), None
    scores = np.mean(valid, axis=0)
    return LABELS[np.argmax(scores)], scores


def adapter(m):
    p = checkpoint(m)
    if m["name"] == "EEGNet":
        import torch

        if m.get("format", "torchscript") == "state_dict":
            from team_bridge import build_eegnet

            net = build_eegnet(m["architecture"])
            net.load_state_dict(
                torch.load(p, map_location="cpu", weights_only=True), strict=True
            )
            net = net.cpu().eval()
        else:
            net = torch.jit.load(str(p), map_location="cpu").eval()

        def run(x):
            with torch.inference_mode():
                z = net(torch.from_numpy(x[:, None])).cpu().numpy()
            return align(
                softmax(z, axis=1) if m["output"] == "logits" else z, m["classes"]
            )

        return run
    import joblib

    model = joblib.load(p)
    scaler = (
        joblib.load(trusted_file(m["scaler_file"]))
        if m["scaler"] == "separate"
        else None
    )
    require(
        list(model.classes_) == m["classes"]
        and (scaler is not None or "scaler" in getattr(model, "named_steps", {})),
        "Sai lớp hoặc scaler",
    )

    def run(x):
        df = feature_table(x, m["features"])
        if scaler is not None:
            df = scaler.transform(df)
            require(np.isfinite(df).all() and len(df) == len(x), "Sai đầu ra scaler")
        if m["output"] == "decision":
            labels = model.predict(df).tolist()
            require(all(v in LABELS for v in labels), "Sai nhãn")
            return labels
        return align(model.predict_proba(df), m["classes"])

    return run


def infer(m, r):
    tick = time.perf_counter()
    require(r.source != "Mô phỏng", "Không chạy AI trên tín hiệu mô phỏng")
    validate(m, r)
    run = adapter(m)
    c = config(m)
    order = [r.names.index(k) for k in m["channels"]]
    if isinstance(c, TeamConfig):
        _, original, fs, _ = team_process(r, c)
        y = original[order]
    else:
        _, y, fs, _ = process(r.x[order], r.fs, c)
    frames = list(epochs(y, fs, c.limit))
    ids = [i for i, (_, v, ok) in enumerate(frames) if ok]
    rows = [None] * len(frames)
    for a in range(0, len(ids), 32):
        batch = ids[a : a + 32]
        tensor = np.stack([frames[i][1] for i in batch]).astype("float32")
        if m["normalize"] == "channel_z_epoch":
            sd = tensor.std(-1, keepdims=True)
            require((sd > 1e-8).all(), "Không thể chuẩn hóa")
            tensor = (tensor - tensor.mean(-1, keepdims=True)) / sd
        require(
            tensor.shape[1:] == (19, 1000) and np.isfinite(tensor).all(),
            "Tensor không hợp lệ",
        )
        pred = run(tensor)
        require(len(batch) == len(pred), "Sai số dòng")
        for i, row in zip(batch, pred):
            rows[i] = row
    label, scores = aggregate(rows)
    return dict(
        label=label,
        scores=scores,
        rows=rows,
        fold=m["fold"],
        version=m["version"],
        elapsed=time.perf_counter() - tick,
        config=c,
    )


def oof(path=ROOT / "oof.csv"):
    import pandas as pd

    if path.name == "oof.csv" and not path.exists():
        path = path.with_suffix(".json")
    if not path.exists():
        return pd.DataFrame()
    if path.suffix == ".json":
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
        require(
            isinstance(entries, list) and all(isinstance(row, dict) for row in entries),
            "Cần mảng JSON cấp người.",
        )
        df = pd.DataFrame(entries).astype("string").fillna("").astype(str)
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    keys = ["id", "model", "experiment", "version", "condition"]
    require(
        all(
            k in df and df[k].str.strip().ne("").all()
            for k in keys + ["fold", "true", "pred", "source"]
        ),
        "Thiếu trường kết quả",
    )
    require(
        not df.duplicated(keys).any()
        and df.model.isin(MODELS).all()
        and df.source.isin(["Raw", "Derivatives"]).all()
        and df.true.isin(LABELS).all()
        and df.pred.isin(LABELS).all()
        and df.groupby("id").true.nunique().max() == 1,
        "Trùng ID hoặc sai nhãn",
    )
    splits = json.loads((path.parent / "splits.json").read_text())
    require(isinstance(splits, list), "Sai định dạng splits.json")

    def key(row):
        return tuple(
            str(row[k]) for k in ["model", "experiment", "version", "condition", "fold"]
        )

    index = {key(m): m for m in splits}
    require(len(index) == len(splits), "Trùng khai báo fold")
    for row in df.to_dict("records"):
        require(
            split_ok(index.get(key(row), {}), row["id"]),
            "Không xác minh được fold",
        )
    if any(k in df for k in LABELS):
        require(all(k in df for k in LABELS), "Thiếu cột điểm lớp")
        scores = align(df[LABELS].to_numpy(), LABELS)
        for k, v in zip(LABELS, scores.T):
            df[k] = v
    return df


def metrics(df):
    from sklearn.metrics import (
        confusion_matrix,
        precision_recall_fscore_support,
        roc_auc_score,
    )

    m = confusion_matrix(df.true, df.pred, labels=LABELS)
    pr, re, f, n = precision_recall_fscore_support(
        df.true, df.pred, labels=LABELS, average=None, zero_division=0
    )
    complete = np.all(n > 0)
    auc = np.nan
    if complete and all(k in df and df[k].notna().all() for k in LABELS):
        auc = np.mean([roc_auc_score(df.true == k, df[k]) for k in LABELS])
    return (
        {
            "Macro-F1": f.mean() if complete else np.nan,
            "Balanced Accuracy": re.mean() if complete else np.nan,
            "Accuracy": np.trace(m) / m.sum(),
            "AUC OvR": auc,
        },
        m,
        dict(Lớp=LABELS, Precision=pr, Recall=re, F1=f, N=n),
    )
