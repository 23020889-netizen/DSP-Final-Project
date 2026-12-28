import random
from importlib.util import find_spec
from research import (
    HBN,
    BASELINES,
    DERIV,
    VERSION,
    cohort,
    check_record,
    check_filtered,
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
    try:
        team_data, *protocol = cohort()
        s.protocol = protocol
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


def show_prediction(label, scores, prefix=""):
    st.subheader(prefix + "Dự đoán · " + (label or "Không kết luận"))
    if scores is not None:
        labels, colors = (
            (LABELS, COLORS)
            if len(scores) == 3
            else (["AD", "CN"], [COLORS[0], COLORS[2]])
        )
        for col, k, color, v in zip(st.columns(len(scores)), labels, colors, scores):
            col.html(
                f'<div style="font-weight:600;color:{color}">{k}　{v:.1%}</div><div style="background:#e1e6eb;border-radius:6px"><div style="background:{color};height:8px;width:{v*100:.2f}%;border-radius:6px"></div></div>'
            )
    else:
        st.caption("Không có vector xác suất hợp lệ.")


def jump(t, c):
    reset_config(c)
    seek(float(t))
    s.page = 2


def group_controls(r, issues):
    reason = issues.get("Nhóm")
    try:
        check_record(r, "Derivatives")
        if not r.uid:
            check_filtered(r)
    except Problem as exc:
        reason = str(exc)
    if r.source == "Mô phỏng":
        reason = "Không phân loại bệnh trên EEG mô phỏng. Mở EEG thật ở Tổng quan hoặc vào Đánh giá để xem kết quả đã lưu."
    protocol = s.get("protocol")
    if not protocol:
        reason = reason or "Chưa có dữ liệu chia fold của nhóm."
    binary = False
    task_col, model_col = st.columns([2, 3], vertical_alignment="bottom")
    if reason or s.blind:
        task_col.markdown("**AD / FTD / CN**")
    else:
        binary = (
            task_col.radio(
                "Bài toán", ["AD / FTD / CN", "AD / CN"], horizontal=True, key="w_task"
            )
            == "AD / CN"
        )
    fold = None
    if not reason:
        fold = protocol[2 if binary else 1].get(r.uid) if r.uid else 0
        if fold is None:
            reason = "Không có fold kiểm tra cho bản ghi ở bài toán này."
    if reason:
        st.info("Bản ghi không phù hợp." if s.blind else reason)
    else:
        if not r.uid:
            st.warning(
                "Tệp tải lên · Dùng fold 0 để thử. Chưa biết tệp có trong tập huấn luyện hay không."
            )
        if not s.blind:
            st.caption(f"{VERSION} · fold {fold} · {sequence(DERIV)}")

    options = []
    if fold is not None:
        task = "ad_cn" if binary else "3class"
        if (ROOT / f"hyperbrainnet_{task}_fold{fold}.pt").is_file() and find_spec(
            "torch"
        ):
            options.append(HBN)
        else:
            st.warning("Thiếu PyTorch CPU hoặc checkpoint HyperBrainNet.")
        if not binary:
            if fold == 0 and (ROOT / "baselines_3class_fold0.joblib").is_file():
                options.extend(BASELINES)
            elif not s.blind:
                st.caption(
                    "LR, SVM và RF chỉ có checkpoint fold 0. Xem kết quả đã tính trước cho các fold khác."
                )
    st.caption(
        "HyperBrainNet · 3 seed nhánh I, 5 seed mỗi trục nhánh II. LR, SVM và RF dùng 275 đặc trưng mỗi epoch."
    )
    selected = model_col.multiselect(
        "Suy luận trực tiếp",
        options,
        default=options,
        disabled=not options,
        placeholder="Cần Derivatives · 19 kênh · 500 Hz",
    )
    active = ("group", binary, *selected)
    if s.get("inference_key") != active:
        s.results, s.errors, s.revealed = {}, [], False
        s.inference_key = active
    actions = st.container(horizontal=True)
    if fold is not None:
        actions.button("Xem đầu vào AI", on_click=jump, args=(0, DERIV))
    if actions.button("Chạy phân loại", type="primary", disabled=not selected):
        s.results, s.errors, s.revealed = {}, [], False
        with st.spinner("Đang trích đặc trưng và chạy trên CPU…"):
            try:
                preload().ready("ai")
                s.results, s.errors = infer_group(r, selected, protocol, binary)
            except Exception as exc:
                s.errors = [
                    (
                        str(exc)
                        if isinstance(exc, Problem)
                        else "Không thể trích đặc trưng. Kiểm tra EEG và thư viện."
                    )
                ]
    return binary, actions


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


def classification(r, models, issues, data):
    st.caption("Điểm mô hình phục vụ nghiên cứu, không phải xác suất mắc bệnh.")
    group = not models or (
        not s.blind
        and st.radio("Nguồn model", ["Nhóm", "Manifest"], horizontal=True) == "Nhóm"
    )
    binary = False
    if group:
        binary, actions = group_controls(r, issues)
    else:
        manifest_controls(r, models, issues)
        actions = st
    for e in s.get("errors", []):
        st.error("Không chạy được mô hình." if s.blind else e)
    subset = (
        data[(data.id == r.uid) & (data.source == r.source)]
        if not data.empty and r.uid and not binary
        else pd.DataFrame()
    )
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
            and s.get("oof_key") != key
        ):
            s.results = {}
            s.revealed = False
        if actions.button("Xem kết quả đã tính trước"):
            s.oof_key = key
            s.results = {}
            s.revealed = False
            s.errors = []
            for row in subset.to_dict("records"):
                name = row["model"]
                if name not in s.results:
                    s.results[name] = dict(
                        label=row["pred"],
                        scores=(
                            [row[k] for k in LABELS]
                            if pd.notna(row.get("AD"))
                            else None
                        ),
                        fold=row["fold"],
                        version=row["version"],
                        truth=row["true"],
                        experiment=row["experiment"],
                    )
    if not s.results:
        return
    results = s.results
    prior = "truth" in next(iter(results.values()))
    st.subheader("Kết quả đã tính trước" if prior else "Suy luận trực tiếp")
    if prior:
        st.caption(
            "Dự đoán ngoài mẫu từ tệp đã lưu. Không chạy checkpoint khi xem bảng này."
        )
    elif "kept" in next(iter(results.values())):
        first = next(iter(results.values()))
        prepared = (
            "Dùng lại đặc trưng đã trích"
            if first.get("reused")
            else f"Chuẩn bị chung {first['preparation']:.2f} s"
        )
        st.caption(
            f"{first['kept']} / {first['total']} epoch hợp lệ · {prepared} · Thời gian từng model tính riêng."
        )
    labels = [v["label"] for v in results.values() if v["label"]]
    if labels:
        st.write(
            f"Có dự đoán · {len(labels)}/{len(results)+len(s.get('errors',[]))}　 Đồng thuận cao nhất · {max(labels.count(v) for v in labels)}/{len(labels)}"
        )
    truth, mmse = metadata().get(r.uid, (None, ""))
    if prior:
        truth = next(iter(results.values()))["truth"]
    elif not truth and group and r.uid and not subset.empty:
        truth = subset.iloc[0]["true"]
    if labels and truth and st.button("Mở nhãn thật"):
        s.revealed = True
    if not truth:
        st.caption("Không có nhãn đã xác minh để chấm.")
    if s.revealed and truth:
        st.write("Nhãn thật · " + truth + "　 MMSE · " + (mmse or "—"))
    table = []
    for name, v in results.items():
        row = {"Model": name, "Dự đoán": v["label"] or "—"}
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
    st.dataframe(table, hide_index=True)
    with st.container(key="scores"):
        name = st.selectbox(
            "Xem chi tiết",
            list(results),
            key="w_detail_saved" if prior else "w_detail_direct",
        )
        v = results[name]
        show_prediction(v["label"], v["scores"])
    if not prior and "rows" not in v:
        st.caption(
            "HyperBrainNet kết hợp hai nhánh theo tỷ lệ 50/50 trên toàn bản ghi."
        )
        if "pillars" in v:
            classes = LABELS if len(v["scores"]) == 3 else ["AD", "CN"]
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
                    ).round(5)
                )
        if "xai" in v:
            xai_view(r, v["xai"], v["label"])
    if not prior and "rows" in v:
        rows = v["rows"]
        st.write(
            f"{sum(w is not None for w in rows)} epoch hợp lệ · {sum(w is None for w in rows)} loại"
        )
        if any(isinstance(w, np.ndarray) for w in rows):
            event = timeline_chart(rows, "w_real_plot" + name, "Epoch · " + name)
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
                    else w if isinstance(w, str) else LABELS[np.argmax(w)]
                ),
            }
            if isinstance(w, np.ndarray):
                row.update(zip(LABELS, w))
            timeline.append(row)
        st.caption("Chọn một dòng để xem EEG, PSD và Topomap tại đúng epoch.")
        event = st.dataframe(
            timeline,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="w_epochs" + name,
        )
        if event.selection.rows and event.selection.rows[0] < len(rows):
            t = 2 * event.selection.rows[0]
            st.button(f"Xem khung {t}–{t+4} s", on_click=jump, args=(t, v["config"]))


def xai_view(r, xai, label):
    """Where HyperBrainNet looked on this recording. Same method as figure 18 of the report."""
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
    # A single map would otherwise be stretched to the page width.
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
    st.dataframe(rows, hide_index=True)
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


def evaluate(data, issues, files, reset, preview=False):
    if preview:
        return out_of_sample(data, issues, files, reset, preview)
    from audit_ui import audit_view

    for problem in issues:
        if problem in ("Nhóm", "OOF"):
            st.warning(issues[problem])
    audit_view(lambda: out_of_sample(data, issues, files, reset))


def out_of_sample(data, issues, files, reset, preview=False):
    if data.empty:
        st.info(
            issues.get(
                "OOF",
                "Chưa có kết quả ngoài mẫu. Thêm models/oof.csv và models/splits.json để tính chỉ số.",
            )
        )
        st.subheader("Thí nghiệm DSP")
        st.dataframe(
            [
                {"Mã": f"E{i}", "Tiền xử lý": v, "Kết quả": "Chưa có"}
                for i, v in enumerate(
                    [
                        "Tối thiểu",
                        "Notch + Bandpass",
                        "Thêm CAR",
                        "Thêm ICA",
                        "Derivatives",
                    ],
                    1,
                )
            ],
            hide_index=True,
        )
        return
    prefix = "Preview · " if preview else ""
    options = list(data.groupby(["model", "version", "condition", "experiment"]).groups)
    key = st.selectbox(
        prefix + "Model · phiên bản · điều kiện · thí nghiệm",
        options,
        format_func=" · ".join,
    )
    df = data.groupby(["model", "version", "condition", "experiment"]).get_group(key)
    st.write(
        f"Preview · {len(df)} ví dụ · {df.fold.nunique()} fold"
        if preview
        else f"{len(df)}/88 người · {df.fold.nunique()} fold · thiếu {max(0,88-len(df))} người"
    )
    if key[1] == VERSION:
        st.caption(
            "Nguồn · results/subject_predictions_3class.csv · Điểm làm tròn 4 chữ số, AUC có thể chênh nhẹ. Fold dựng lại theo notebook 04."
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
        title=prefix + "Ma trận nhầm lẫn",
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
            title=prefix + "ROC · OvR",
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
    st.subheader(prefix + "Chỉ số từng lớp")
    st.dataframe(report, hide_index=True)
    st.subheader(prefix + "So sánh model")
    subset = data[
        (data.version == key[1])
        & (data.condition == key[2])
        & (data.experiment == key[3])
    ]
    st.dataframe(
        [
            {
                "Model": model,
                "N": len(part),
                **{k: fmt(v) for k, v in metrics(part)[0].items()},
            }
            for model, part in subset.groupby("model")
        ],
        hide_index=True,
    )
    folds = pd.DataFrame([metrics(part)[0] for _, part in df.groupby("fold")])
    st.caption(prefix + "Giữa fold · trung bình, SD mẫu và số fold tính được")
    st.dataframe(folds.agg(["mean", "std", "count"]))
    if preview:
        st.subheader("Preview · Dự đoán sai")
        st.dataframe(df[df.true != df.pred], hide_index=True)
        return
    if key[1] != VERSION:
        experiment_comparison(data, df, key, score)
    bad = df[df.true != df.pred]
    st.subheader("Dự đoán sai")
    st.dataframe(bad, hide_index=True)
    keys = [k for k in zip(bad.id, bad.source) if k in files and len(files[k]) == 1]
    if keys:
        uid, src = st.selectbox("Xem lại", keys)
        if st.button("Mở bản ghi"):
            reset(read_set(files[uid, src][0], src, uid))
            s.page = 0
            st.rerun()


def experiment_comparison(data, df, key, score):
    st.subheader("Thí nghiệm DSP")
    st.caption(
        "E1 tối thiểu · E2 Notch và Bandpass · E3 thêm CAR · E4 thêm ICA · E5 Derivatives"
    )
    rows = []
    for exp in ["E1", "E2", "E3", "E4", "E5"]:
        group = data[
            (data.model == key[0])
            & (data.version == key[1])
            & (data.condition == key[2])
            & (data.experiment == exp)
        ]
        same = set(zip(group.id, group.fold)) == set(zip(df.id, df.fold))
        rows.append(
            {
                "Mã": exp,
                "Số người": len(group),
                "Macro-F1": (
                    fmt(metrics(group)[0]["Macro-F1"]) if len(group) else "Chưa có"
                ),
                "Δ so với lựa chọn": (
                    fmt(metrics(group)[0]["Macro-F1"] - score["Macro-F1"])
                    if same
                    else "—"
                ),
            }
        )
    st.dataframe(rows, hide_index=True)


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
    )


def preview_mode():
    if s.blind:
        return False
    mode = st.toggle(
        "AI Preview",
        value=s.get("preview_mode", False),
        key="w_preview",
        help="Chỉ dùng ví dụ độc lập để xem giao diện.",
    )
    s.preview_mode = mode
    return mode


def timeline_chart(rows, key, title):
    times = np.arange(len(rows)) * 2
    fig = go.Figure()
    for j, (name, color) in enumerate(zip(LABELS, COLORS)):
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


def preview_ai():
    from preview import examples

    results = examples()
    a, b = st.columns([1, 2])
    with a:
        name = st.selectbox("Model · Preview", MODELS, key="w_demo_model")
    v = results[name]
    with b:
        show_prediction(v["label"], v["scores"], "Preview · ")
    rows = v["rows"]
    event = timeline_chart(rows, "w_demo_plot" + name, "Preview · " + name)
    if event.selection.points:
        pos = event.selection.points[-1]["point_index"]
        if s.get("last_selection") != (name, pos):
            s.w_demo_epoch = 2 * pos
            s.last_selection = (name, pos)
    t = st.slider(
        "Preview · Chọn epoch (s)", 0, 2 * (len(rows) - 1), step=2, key="w_demo_epoch"
    )
    w = rows[t // 2]
    if w is None:
        st.warning(f"Preview · {t}–{t+4} s · Epoch bị loại, không có điểm.")
    else:
        st.write(
            f"Preview · {t}–{t+4} s　"
            + "　".join(f"{k} {v:.1%}" for k, v in zip(LABELS, w))
        )
    st.subheader("Preview · So sánh model")
    st.dataframe(
        [
            {
                "Model Preview": n,
                "Lớp": r["label"],
                "Epoch giữ": sum(v is not None for v in r["rows"]),
                **{k: f"{z:.1%}" for k, z in zip(LABELS, r["scores"])},
            }
            for n, r in results.items()
        ],
        hide_index=True,
    )
