import random
from importlib.util import find_spec
from research import (
    HBN,
    BASELINES,
    DERIV,
    RAW_AUTO,
    VERSION,
    TASK_LABELS,
    cohort,
    binary_oof_table,
    check_record,
    needs_auto_dsp,
    infer_group,
)
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from ai import (
    ROOT,
    MODELS,
    LABELS,
    COLORS,
    catalog,
    oof,
    metrics,
    config,
    validate,
    split_ok,
    infer,
)
from analysis_ui import sequence, fmt, seek, reset_config, maps
from plots import CHART
from preload import preload
from records import metadata, read_set, Problem

s = st.session_state

TASK_OPTIONS = {
    "AD / FTD / CN": "3class",
    "AD / CN": "ad_cn",
    "Dementia (AD+FTD) / CN": "dem_cn",
}
CLASS_COLORS = {
    "AD": COLORS[0],
    "FTD": COLORS[1],
    "CN": COLORS[2],
    "Dementia": COLORS[0],
}


def resources():
    # Fingerprint local assets per session. No EEG upload enters this cache.
    try:
        stamp = tuple(
            sorted(
                (str(p), stat.st_mtime_ns, stat.st_size)
                for p in [*ROOT.rglob("*"), *(ROOT.parent / "results").glob("*.csv")]
                if p.is_file()
                for stat in [p.stat()]
            )
        )
    except OSError:
        stamp = None
    if stamp is not None and s.get("asset_stamp") == stamp and "asset_data" in s:
        return s.asset_data
    if "asset_data" in s:
        s.results = {}
        s.errors = []
        s.revealed = False
        s.applied = None
        s.cache = {}
        s.spec_key = None
        s.images = {}
        s.epoch_key = None
        s.playing = False
    models, issues = catalog()
    try:
        data = oof()
    except (ValueError, KeyError, OSError, TypeError, AttributeError, IndexError):
        issues["OOF"] = (
            "Kiểm tra oof.csv hoặc oof.json và splits.json, ID, nhãn và fold."
        )
        data = pd.DataFrame()
    s.protocol = None
    s.binary_oof = pd.DataFrame()
    try:
        team_data, *protocol = cohort()
        s.protocol = protocol
        try:
            s.binary_oof = binary_oof_table(protocol[2])
        except (ValueError, KeyError, OSError, Problem):
            s.binary_oof = pd.DataFrame()
        if data.empty:
            data = team_data
        else:
            data = pd.concat([team_data, data], ignore_index=True)
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        issues["Nhóm"] = (
            str(exc)
            if isinstance(exc, Problem)
            else "Kiểm tra metadata và bảng kết quả trong results/."
        )
    s.asset_stamp = stamp
    s.asset_data = (models, issues, data)
    return s.asset_data


def blind_button(files, reset, models, data):
    eligible = [
        k
        for k in files
        if len(files[k]) == 1
        and (
            any(m["source"] == k[1] and split_ok(m, k[0]) for m in models)
            or (not data.empty and ((data.id == k[0]) & (data.source == k[1])).any())
        )
    ]
    if st.button("Blind Demo", disabled=not eligible, icon=":material/visibility_off:"):
        uid, src = random.choice(eligible)
        reset(None, True)
        try:
            s.rec = read_set(files[uid, src][0], src, uid)
        except Problem:
            s.failure = "Không đọc được bản ghi ẩn."
        st.rerun()
    if not eligible:
        st.caption("Blind Demo cần EEG và fold ngoài mẫu hợp lệ.")


def show_prediction(label, scores, classes=None, prefix=""):
    st.subheader(prefix + "Dự đoán · " + (label or "Không kết luận"))
    if scores is not None:
        labels = list(classes) if classes else (
            list(LABELS) if len(scores) == 3 else ["AD", "CN"]
        )
        colors = [CLASS_COLORS.get(k, "#0066CC") for k in labels]
        for col, k, color, v in zip(st.columns(len(scores)), labels, colors, scores):
            col.html(
                f'<div style="font-weight:600;color:{color}">{k}　{v:.1%}</div>'
                f'<div style="background:#e1e6eb;border-radius:6px">'
                f'<div style="background:{color};height:8px;width:{v*100:.2f}%;border-radius:6px"></div></div>'
            )
    else:
        st.caption("Không có vector xác suất hợp lệ.")


def jump(t, c):
    reset_config(c)
    seek(float(t))
    s.page = 2


def group_controls(r, issues):
    reason = issues.get("Nhóm")
    auto_dsp = False
    try:
        check_record(r, None)
        auto_dsp = needs_auto_dsp(r)
    except Problem as exc:
        reason = str(exc)
    protocol = s.get("protocol")
    if not protocol:
        reason = reason or "Chưa có dữ liệu chia fold của nhóm."

    task_col, model_col = st.columns([2.4, 2.6], vertical_alignment="bottom")
    if reason or s.blind:
        task_label = "AD / FTD / CN"
        task_col.markdown("**Bài toán: AD / FTD / CN**")
    else:
        task_label = task_col.radio(
            "Bài toán",
            list(TASK_OPTIONS),
            horizontal=True,
            key="w_task",
        )
    task = TASK_OPTIONS[task_label]
    is_ad_cn = task == "ad_cn"

    fold = None
    if not reason:
        fold = protocol[2 if is_ad_cn else 1].get(r.uid) if r.uid else 0
        if fold is None:
            reason = (
                "Đối tượng thuộc nhóm FTD (không nằm trong bài toán nhị phân AD / CN 65 người). "
                "Chọn AD / FTD / CN hoặc Dementia (AD+FTD) / CN."
            )

    if reason:
        st.info("Bản ghi không phù hợp." if s.blind else reason)
    else:
        if auto_dsp:
            st.warning(
                "Đầu vào là tín hiệu Raw / chưa lọc (>45 Hz) — NeuroScope tự động áp dụng "
                "Notch 50 Hz (Q=30) + Butterworth 0,5–45 Hz SOS (giữ tham chiếu gốc, tương quan Log-PSD r = 0,9887 với Derivatives) "
                "trước khi suy luận bằng bộ trọng số Derivatives."
            )
        if not r.uid:
            st.info(
                "Tệp tải lên ngoài tập ds004504 · Dùng checkpoint fold 0 để suy luận thử."
            )
        if not s.blind:
            cfg = RAW_AUTO if auto_dsp else DERIV
            note = " · Suy từ xác suất 3 lớp P(AD)+P(FTD) vs P(CN)" if task == "dem_cn" else ""
            st.caption(f"{VERSION} · fold {fold} · {sequence(cfg)}{note}")

    options = []
    if fold is not None:
        ckpt_task = "ad_cn" if is_ad_cn else "3class"
        if (ROOT / f"hyperbrainnet_{ckpt_task}_fold{fold}.pt").is_file() and find_spec(
            "torch"
        ):
            options.append(HBN)
        else:
            st.warning("Thiếu PyTorch CPU hoặc checkpoint HyperBrainNet.")
        if (ROOT / f"baselines_{ckpt_task}_fold{fold}.joblib").is_file():
            options.extend(BASELINES)
        elif not s.blind:
            st.caption(
                f"Chưa có checkpoint baselines_{ckpt_task}_fold{fold}.joblib cho fold {fold}."
            )

    st.caption(
        "Đủ 5 fold cho cả 4 mô hình: HyperBrainNet (3 seed nhánh I + 5 seed mỗi trục nhánh II) và LR, SVM, RF (275 đặc trưng DSP/epoch)."
    )
    selected = model_col.multiselect(
        "Suy luận trực tiếp",
        options,
        default=options,
        disabled=not options,
        placeholder="Cần EEG thực · 19 kênh · 500 Hz",
        key=f"w_models_{task}_{fold}",
    )
    active = ("group", task, auto_dsp, *selected)
    if s.get("inference_key") != active:
        s.results, s.errors, s.revealed = {}, [], False
        s.inference_key = active

    actions = st.container(horizontal=True)
    if fold is not None:
        actions.button(
            "Xem đầu vào AI", on_click=jump, args=(0, RAW_AUTO if auto_dsp else DERIV)
        )
    if actions.button("Chạy phân loại", type="primary", disabled=not selected):
        s.results, s.errors, s.revealed = {}, [], False
        with st.spinner("Đang lọc / trích đặc trưng và chạy 4 mô hình trên CPU…"):
            try:
                preload().ready("ai")
                s.results, s.errors = infer_group(
                    r, selected, protocol, task=task
                )
            except Exception as exc:
                s.errors = [
                    (
                        str(exc)
                        if isinstance(exc, Problem)
                        else "Không thể trích đặc trưng. Kiểm tra EEG và thư viện."
                    )
                ]
    return task, actions


def manifest_controls(r, models, issues):
    available = {}
    reasons = issues.copy()
    for m in models:
        try:
            validate(m, r)
        except Problem as e:
            reasons[m["name"]] = str(e)
        else:
            available.setdefault(m["name"], []).append(m)
    if r.source == "Mô phỏng":
        st.warning(
            "Không phân loại bệnh trên EEG mô phỏng. Hãy nạp EEG thật ở Tổng quan."
        )
    elif not r.uid:
        st.info("Tệp tải lên có thể từng xuất hiện trong huấn luyện.")
    for col, name in zip(st.columns(4), MODELS):
        with col.container(border=True):
            st.subheader(name)
            st.caption(
                "Sẵn sàng"
                if name in available
                else (
                    "Chưa khả dụng" if s.blind else reasons.get(name, "Thiếu manifest")
                )
            )
    chosen = {}
    for name, options in available.items():
        if s.blind:
            m = options[0]
        else:
            m = st.selectbox(
                name,
                options,
                format_func=lambda v: f"{v['version']} · fold {v['fold']}",
            )
        chosen[name] = m
        st.caption(name + " · " + sequence(config(m)) + " · " + m["normalize"])
        st.button("Dùng cấu hình AI · " + name, on_click=jump, args=(0, config(m)))
    if not available and not s.blind:
        st.info(
            "Thêm manifest và checkpoint tin cậy vào models/. Xem hợp đồng đầu vào trong README."
        )
    selected = st.multiselect(
        "Suy luận trực tiếp",
        list(chosen),
        default=list(chosen),
        placeholder="Chưa có model hợp lệ",
        disabled=not chosen,
    )
    active = tuple(
        (n, chosen[n]["version"], chosen[n]["fold"], chosen[n]["checkpoint"])
        for n in selected
    )
    if (
        s.results
        and "truth" not in next(iter(s.results.values()))
        and s.get("inference_key") != active
    ):
        s.results = {}
        s.revealed = False
        s.errors = []
    if st.button("Chạy phân loại", type="primary", disabled=not selected):
        s.inference_key = active
        s.results = {}
        s.revealed = False
        s.errors = []
        for name in selected:
            with st.spinner("Đang chạy " + name):
                try:
                    preload().ready("ai")
                    s.results[name] = infer(chosen[name], r)
                except Exception as ex:
                    s.errors.append(
                        name
                        + (
                            " · không chạy được"
                            if s.blind
                            else " · "
                            + (
                                str(ex)
                                if isinstance(ex, Problem)
                                else type(ex).__name__
                                + " · kiểm tra thư viện, checkpoint và adapter"
                            )
                        )
                    )


def _saved_subset_for_task(r, data, task):
    if not r.uid:
        return pd.DataFrame()
    if task == "ad_cn":
        if r.source != "Derivatives":
            return pd.DataFrame()
        bdf = s.get("binary_oof", pd.DataFrame())
        return bdf[bdf.id == r.uid] if not bdf.empty else pd.DataFrame()
    return (
        data[(data.id == r.uid) & (data.source == r.source)]
        if not data.empty
        else pd.DataFrame()
    )


def classification(r, models, issues, data):
    st.caption("Điểm mô hình phục vụ nghiên cứu, không phải xác suất mắc bệnh.")
    group = not models or (
        not s.blind
        and st.radio("Nguồn model", ["Nhóm", "Manifest"], horizontal=True) == "Nhóm"
    )
    task = "3class"
    if group:
        task, actions = group_controls(r, issues)
    else:
        manifest_controls(r, models, issues)
        actions = st

    for e in s.get("errors", []):
        st.error("Không chạy được mô hình." if s.blind else e)

    subset = _saved_subset_for_task(r, data, task)
    if not subset.empty:
        groups = subset.groupby(["version", "condition", "experiment"])
        keys = list(groups.groups)
        if not s.blind and len(keys) > 1:
            key = st.selectbox("Chọn thí nghiệm đã lưu", keys, format_func=" · ".join)
        else:
            key = keys[0]
        subset = groups.get_group(key)
        if (
            s.results
            and "truth" in next(iter(s.results.values()))
            and s.get("oof_key") != (task, key)
        ):
            s.results = {}
            s.revealed = False
        if actions.button("Xem kết quả đã tính trước"):
            s.oof_key = (task, key)
            s.results = {}
            s.revealed = False
            s.errors = []
            classes = TASK_LABELS[task]
            for row in subset.to_dict("records"):
                name = row["model"]
                if name in s.results:
                    continue
                if task == "ad_cn":
                    scores = [float(row["AD"]), float(row["CN"])]
                    label = row["pred"]
                    truth_val = row["true"]
                elif task == "dem_cn":
                    p_cn = float(row["CN"])
                    p_dem = 1.0 - p_cn
                    scores = [p_dem, p_cn]
                    label = "Dementia" if p_dem >= 0.5 else "CN"
                    truth_val = "CN" if row["true"] == "CN" else "Dementia"
                else:
                    scores = (
                        [row[k] for k in LABELS] if pd.notna(row.get("AD")) else None
                    )
                    label = row["pred"]
                    truth_val = row["true"]
                s.results[name] = dict(
                    label=label,
                    scores=scores,
                    classes=classes,
                    task=task,
                    fold=row["fold"],
                    version=row["version"],
                    truth=truth_val,
                    experiment="Dem/CN" if task == "dem_cn" else row["experiment"],
                )

    if not s.results:
        return
    results = s.results
    first = next(iter(results.values()))
    prior = "truth" in first
    res_task = first.get("task", task)
    classes = first.get("classes", TASK_LABELS.get(res_task, list(LABELS)))

    st.subheader("Kết quả đã tính trước" if prior else "Suy luận trực tiếp")
    if prior:
        st.caption(
            "Dự đoán ngoài mẫu từ tệp đã lưu. Không chạy checkpoint khi xem bảng này."
        )
    elif "kept" in first:
        prepared = (
            "Dùng lại đặc trưng đã trích"
            if first.get("reused")
            else f"Chuẩn bị chung {first['preparation']:.2f} s"
        )
        auto_note = " · Đã lọc tự động Notch 50 Hz + BP 0,5–45 Hz" if first.get("auto_dsp") else ""
        st.caption(
            f"{first['kept']} / {first['total']} epoch hợp lệ · {prepared}{auto_note} · Thời gian từng model tính riêng."
        )

    labels = [v["label"] for v in results.values() if v["label"]]
    if labels:
        st.write(
            f"Có dự đoán · {len(labels)}/{len(results)+len(s.get('errors',[]))}　 Đồng thuận cao nhất · {max(labels.count(v) for v in labels)}/{len(labels)}"
        )

    truth_raw, mmse = metadata().get(r.uid, (None, ""))
    if prior:
        truth = first["truth"]
    else:
        truth = truth_raw
        if not truth and group and r.uid and not subset.empty:
            truth = subset.iloc[0]["true"]
        if truth and res_task == "dem_cn" and truth in ("AD", "FTD", "CN"):
            truth = "CN" if truth == "CN" else "Dementia"

    if labels and truth and st.button("Mở nhãn thật"):
        s.revealed = True
    if not truth:
        st.caption("Không có nhãn đã xác minh để chấm.")
    if s.revealed and truth:
        extra = f" (gốc: {truth_raw})" if res_task == "dem_cn" and truth_raw else ""
        st.write("Nhãn thật · " + truth + extra + "　 MMSE · " + (mmse or "—"))

    table = []
    for name, v in results.items():
        row = {"Model": name, "Dự đoán": v["label"] or "—"}
        if v.get("scores") is not None:
            for cname, prob in zip(classes, v["scores"]):
                row[f"P({cname})"] = f"{float(prob):.1%}"
        if not s.blind or s.revealed:
            row.update(
                {
                    "Fold": v["fold"],
                    "Phiên bản": v["version"],
                    "Thí nghiệm": v.get("experiment", "—"),
                }
            )
        if s.revealed:
            row["Đối chiếu"] = (
                ("Đúng" if truth == v["label"] else "Sai") if v["label"] else "—"
            )
        if not prior:
            row["Thời gian (s)"] = round(v["elapsed"], 3)
        table.append(row)
    st.dataframe(table, hide_index=True, width="stretch")

    with st.container(key="scores"):
        name = st.selectbox(
            "Xem chi tiết",
            list(results),
            key="w_detail_saved" if prior else "w_detail_direct",
        )
        v = results[name]
        show_prediction(v["label"], v["scores"], classes=classes)
        if v.get("scores_3class") is not None:
            st.caption(
                "Phân rã 3 lớp gốc: "
                + " · ".join(
                    f"{k} {float(p):.1%}"
                    for k, p in zip(LABELS, v["scores_3class"])
                )
            )

    if not prior and "rows" not in v:
        st.caption(
            "HyperBrainNet kết hợp hai nhánh theo tỷ lệ 50/50 trên toàn bản ghi."
        )
        if "pillars" in v:
            with st.expander("Điểm từng nhánh HyperBrainNet"):
                st.dataframe(
                    pd.DataFrame(
                        [*v["pillars"], v["scores"]],
                        columns=classes,
                        index=[
                            "BrainNetCNN · 3 seed",
                            "MS-RDCNet-CSD · 5 seed mỗi trục",
                            "HyperBrainNet",
                        ],
                    ).round(5),
                    width="stretch",
                )
        if "xai" in v:
            xai_view(r, v["xai"], v["label"])

    if not prior and "rows" in v:
        rows = v["rows"]
        st.write(
            f"{sum(w is not None for w in rows)} epoch hợp lệ · {sum(w is None for w in rows)} loại"
        )
        if any(isinstance(w, np.ndarray) for w in rows):
            event = timeline_chart(
                rows, "w_real_plot" + name, "Epoch · " + name, classes=classes
            )
            if event.selection.points:
                t = 2 * event.selection.points[-1]["point_index"]
                st.button(f"Mở EEG {t}–{t+4} s", on_click=jump, args=(t, v["config"]))
        timeline = []
        for i, w in enumerate(rows):
            row = {
                "Từ (s)": i * 2,
                "Đến (s)": i * 2 + 4,
                "Nhãn": (
                    "Loại · đỉnh–đỉnh"
                    if w is None
                    else w if isinstance(w, str) else classes[int(np.argmax(w))]
                ),
            }
            if isinstance(w, np.ndarray):
                row.update(zip(classes, np.round(w, 4)))
            timeline.append(row)
        st.caption("Chọn một dòng để xem EEG, PSD và Topomap tại đúng epoch.")
        event = st.dataframe(
            timeline,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="w_epochs" + name,
            width="stretch",
        )
        if event.selection.rows and event.selection.rows[0] < len(rows):
            t = 2 * event.selection.rows[0]
            st.button(f"Xem khung {t}–{t+4} s", on_click=jump, args=(t, v["config"]))


def xai_view(r, xai, label):
    """Where HyperBrainNet looked on this recording. Same method as figure 28 of the report."""
    seeds = xai["saliency"]
    classes = LABELS if seeds.shape[1] == 3 else ["AD"]
    values = seeds.mean(0)
    values = values / values.max(axis=1, keepdims=True)
    st.subheader("Bản đồ XAI · HyperBrainNet")
    st.caption(
        "Gradient × Input trên ma trận kết nối 19 × 19 của nhánh I, trung bình 3 seed. "
        "Mỗi bản đồ chia cho điện cực cao nhất. Bản đồ cho biết mô hình dựa vào điện cực nào, "
        "không chỉ ra vùng não tổn thương."
    )
    area = st if len(classes) > 1 else st.columns([1, 2])[0]
    with area.container(key="xai"):
        maps(r, values, [1] * len(classes), classes, "Tương đối")
    rows = []
    for j, name in enumerate(classes):
        corr = np.corrcoef(seeds[:, j])[np.triu_indices(len(seeds), 1)].mean()
        rows.append(
            {
                "Lớp": name + (" · dự đoán" if name == label else ""),
                "5 điện cực cao nhất": ", ".join(
                    r.names[i] for i in np.argsort(-values[j])[:5]
                ),
                "Tương quan giữa 3 seed": round(float(corr), 2),
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "Tương quan gần 1 là ba seed cùng nhìn một nơi, giá trị thấp là bản đồ kém ổn định. "
        "Trên ds004504, trung vị khoảng 0,6."
        + (
            " Bản đồ của ba lớp gần trùng nhau (khoảng 0,96) nên không dùng để phân biệt AD với FTD."
            if len(classes) > 1
            else ""
        )
    )
    for col, (axis, weights) in zip(
        st.columns(len(xai["attention"])), xai["attention"].items()
    ):
        col.plotly_chart(
            attention_chart(axis, weights),
            theme=None,
            key="w_attention_" + axis,
            config=CHART,
        )
    st.caption(
        "Attention của nhánh II, trung bình 5 seed. Đường đứt là mức chia đều giữa các nhóm đặc trưng."
    )


def attention_chart(axis, weights):
    names = sorted(weights, key=weights.get)
    fig = go.Figure(
        go.Bar(
            x=[weights[n] for n in names],
            y=names,
            orientation="h",
            marker=dict(color="#0066CC", cornerradius=4),
            width=0.55,
            text=[f"{weights[n]:.1%}" for n in names],
            textposition="outside",
            textfont_color="#1D1D1F",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:.1%}<extra></extra>",
        )
    )
    fig.add_vline(
        x=1 / len(names), line_dash="dash", line_color="#86868B", layer="below"
    )
    fig.update_layout(
        title=dict(text="Attention · " + axis, x=0.03),
        height=110 + 34 * len(names),
        margin=dict(t=48, b=36, l=12, r=48),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis=dict(rangemode="tozero", tickformat=".0%", gridcolor="#eeeeef"),
        yaxis_automargin=True,
    )
    return fig


def evaluate(data, issues, files, reset):
    if not data.empty and VERSION not in set(data["version"]):
        return out_of_sample(data, issues, files, reset)
    from audit_ui import audit_view

    for problem in issues:
        if problem in ("Nhóm", "OOF"):
            st.warning(issues[problem])
    audit_view(data, issues, files, reset, lambda: out_of_sample(data, issues, files, reset))


def out_of_sample(data, issues, files, reset):
    if data.empty:
        st.info(
            issues.get(
                "OOF",
                "Chưa có kết quả ngoài mẫu. Thêm models/oof.csv và models/splits.json để tính chỉ số.",
            )
        )
        return
    options = list(data.groupby(["model", "version", "condition", "experiment"]).groups)
    key = st.selectbox(
        "Model · phiên bản · điều kiện · thí nghiệm",
        options,
        format_func=" · ".join,
    )
    df = data.groupby(["model", "version", "condition", "experiment"]).get_group(key)
    st.write(
        f"{len(df)}/88 người · {df.fold.nunique()} fold · thiếu {max(0,88-len(df))} người"
    )
    if key[1] == VERSION:
        st.caption(
            "Nguồn · results/subject_predictions_3class.csv · Điểm làm tròn 4 chữ số. Fold dựng lại theo notebook 04."
        )
    score, m, report = metrics(df)
    for col, (name, value) in zip(st.columns(4), score.items()):
        if key[1] == VERSION:
            col.metric(name, f"{value:.4f}" if name == "AUC OvR" else f"{value:.2%}")
        else:
            col.metric(name, fmt(value))
    left, right = st.columns(2) if np.isfinite(score["AUC OvR"]) else (st, st)
    pct = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig = go.Figure(
        go.Heatmap(
            z=pct,
            x=LABELS,
            y=LABELS,
            text=[
                [f"{n} · {v:.1%}" for n, v in zip(row, ratios)]
                for row, ratios in zip(m, pct)
            ],
            texttemplate="%{text}",
            hovertemplate="Thật %{y} · Dự đoán %{x}<br>%{text}<extra></extra>",
            colorbar=dict(thickness=10, tickformat=".0%"),
            colorscale="Blues",
            zmin=0,
            zmax=1,
        )
    )
    fig.update_layout(
        title="Ma trận nhầm lẫn",
        xaxis_title="Dự đoán",
        yaxis_title="Nhãn thật",
        yaxis_autorange="reversed",
        height=350,
        margin=dict(t=52, r=12, l=56, b=56),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_automargin=True,
        yaxis_automargin=True,
    )
    left.plotly_chart(fig, theme=None, config=CHART)
    if np.isfinite(score["AUC OvR"]):
        from sklearn.metrics import roc_curve

        roc = go.Figure()
        for lab, color in zip(LABELS, COLORS):
            fp, tp, _ = roc_curve(df.true == lab, df[lab])
            roc.add_scatter(x=fp, y=tp, name=lab, line_color=color)
        roc.update_layout(
            title="ROC · OvR",
            height=350,
            margin=dict(t=52, r=12, l=56, b=56),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_automargin=True,
            yaxis_automargin=True,
            xaxis_title="Tỷ lệ dương giả",
            yaxis_title="Tỷ lệ dương thật",
        )
        roc.update_layout(
            legend=dict(orientation="h", y=1.13, x=1, xanchor="right"),
            xaxis_gridcolor="#eee",
            yaxis_gridcolor="#eee",
            title_x=0.03,
        )
        right.plotly_chart(roc, theme=None, config=CHART)
    st.subheader("Chỉ số từng lớp")
    st.dataframe(report, hide_index=True, width="stretch")
    folds_df = pd.DataFrame([metrics(part)[0] for _, part in df.groupby("fold")])
    st.caption("Giữa fold · trung bình, SD mẫu và số fold tính được")
    st.dataframe(folds_df.agg(["mean", "std", "count"]), width="stretch")
    bad = df[df.true != df.pred]
    st.subheader(f"Danh sách dự đoán sai ({len(bad)} ca)")
    st.dataframe(bad, hide_index=True, width="stretch")
    keys = [k for k in zip(bad.id, bad.source) if k in files and len(files[k]) == 1]
    if keys:
        uid, src = st.selectbox("Mở lại bản ghi dự đoán sai", keys)
        if st.button("Mở bản ghi"):
            reset(read_set(files[uid, src][0], src, uid))
            s.page = 0
            st.rerun()


def compare_predictions(r, other, data):
    if not r.uid or r.source == "Mô phỏng" or data.empty:
        return
    subset = data[(data.source == r.source) & data.id.isin([r.uid, other.uid])].copy()
    if subset.empty:
        return
    subset["Người"] = subset.id.map({r.uid: "A", other.uid: "B"})
    st.subheader("Dự đoán · Kết quả đã tính trước")
    st.dataframe(
        subset[
            ["Người", "model", "version", "experiment", "condition", "fold", "pred"]
        ],
        hide_index=True,
        width="stretch",
    )


def timeline_chart(rows, key, title, classes=None):
    labels = list(classes) if classes else list(LABELS)
    colors = [CLASS_COLORS.get(k, "#0066CC") for k in labels]
    times = np.arange(len(rows)) * 2
    fig = go.Figure()
    for j, (name, color) in enumerate(zip(labels, colors)):
        fig.add_scatter(
            x=times,
            y=[None if w is None else float(w[j]) for w in rows],
            name=name,
            line_color=color,
            mode="lines+markers",
            marker_size=6,
            hovertemplate="%{x} s · %{y:.1%}",
        )
    for t, w in zip(times, rows):
        if w is None:
            fig.add_vrect(
                x0=t - 0.65,
                x1=t + 0.65,
                fillcolor="#d2d2d7",
                line_width=0,
                layer="below",
            )
    fig.update_layout(
        title=title,
        height=300,
        margin=dict(t=56, b=50, l=55, r=16),
        xaxis_automargin=True,
        yaxis_automargin=True,
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", y=1.14, x=1, xanchor="right"),
        xaxis_title="Bắt đầu epoch (s)",
        yaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="#eeeeef"),
    )
    return st.plotly_chart(
        fig,
        theme=None,
        on_select="rerun",
        selection_mode="points",
        key=key,
        config=CHART,
    )
