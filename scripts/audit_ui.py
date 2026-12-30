"""
Read-only views of all Part 4 report benchmarks (Tables 9-14 & Figures 24-28).
No training or cross-validation runs in the app; all numbers come from SHA-256 verified files.
"""

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

from ai import LABELS, COLORS
from plots import CHART, slot
from records import Problem
from research import verified

TASKS = {
    "AD / FTD / CN · 88 người": "three_class_88",
    "AD / CN · 65 người": "ad_vs_cn_65",
    "AD + FTD / CN · 88 người": "dem_vs_cn_88",
}
METRICS = {
    "Accuracy": "acc",
    "Balanced Accuracy": "bal_acc",
    "Macro-F1": "macro_f1",
    "AUC": "macro_auc",
}
MODEL = "HyperBrainNet (DL)"
SHORT = {
    "Logistic Regression": "LR",
    "SVM (RBF)": "SVM",
    "Random Forest": "RF",
    "Pillar I (BrainNetCNN)": "BrainNetCNN",
    "Pillar II (MS-RDCNet-CSD)": "MS-RDCNet-CSD",
    MODEL: "HyperBrainNet",
}
MODEL_COLORS = {
    "Logistic Regression": "#7F8C8D",
    "SVM (RBF)": "#E67E22",
    "Random Forest": "#27AE60",
    MODEL: "#C0392B",
}
MODEL_ORDER = ["Logistic Regression", "SVM (RBF)", "Random Forest", MODEL]
PRED_SUFFIX = {
    "Logistic Regression": "Logistic",
    "SVM (RBF)": "SVM",
    "Random Forest": "Random",
    MODEL: "HyperBrainNet",
}


def paired_scores(task, metric):
    audit = json.load(verified("results/dsp_raw_vs_derivatives_benchmark.json"))
    col = "roc_auc" if metric == "macro_auc" and task != "three_class_88" else metric
    sources = {
        "Raw DSP": audit["self_filtered_raw_dsp"],
        "Derivatives": audit["official_derivatives"],
    }
    frame = pd.DataFrame(
        {
            source: {name: scores[col] for name, scores in item[task].items()}
            for source, item in sources.items()
        }
    )
    return frame, [v["n_epochs"] for v in sources.values()]


def plot_scores(frame, name):
    auc = name == "AUC"
    fig = go.Figure()
    for label, color in zip(frame.columns, ["#0066CC", "#00776F"]):
        series = frame[label].dropna()
        fig.add_bar(
            name=label,
            y=[SHORT.get(m, m) for m in series.index],
            x=series,
            orientation="h",
            marker_color=color,
            text=[f"{v:.4f}" if auc else f"{v:.2f}%" for v in series],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y} · %{text}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(
        barmode="group",
        height=80 + 60 * len(frame),
        margin=dict(l=8, r=52, t=15, b=8),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", y=1.01, x=0, yanchor="bottom"),
        yaxis=dict(automargin=True, autorange="reversed"),
        xaxis=dict(
            title=name,
            range=[0, 1.08 if auc else 108],
            gridcolor="#E9EEF2",
            ticksuffix="" if auc else "%",
            automargin=True,
        ),
    )
    st.plotly_chart(fig, theme=None, config=CHART)


# ==================== TAB 1: BẢNG 10 + HÌNH 25, 26a, 27a ====================
def tab_three_class(out_of_sample):
    df3 = pd.read_csv(verified("results/model_comparison_3class.csv"))
    preds = pd.read_csv(verified("results/subject_predictions_3class.csv"))

    st.subheader("Bảng 10 · Hiệu năng 4 mô hình trên bài toán 3 lớp AD / FTD / CN (88 đối tượng, 0% leakage)")
    hbn_row = df3[df3["Model"] == MODEL].iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("HyperBrainNet OOF Acc", f"{hbn_row['OOF_Subj_Acc']:.2f}%", "+2.27% vs RF")
    c2.metric("OOF Balanced Acc", f"{hbn_row['OOF_Subj_BalAcc']:.2f}%", "+6.04% vs RF")
    c3.metric("OOF Macro-F1", f"{hbn_row['OOF_Subj_F1']:.2f}%", "+6.54% vs RF")
    c4.metric("OOF Macro-AUC", f"{hbn_row['OOF_Subj_AUC']:.4f}", "+0.1153 vs LR")
    c5.metric("FTD Recall", f"{hbn_row['Recall_FTD']:.1f}%", "×2.3–2.8 vs RF/SVM")

    tbl10 = pd.DataFrame(
        {
            "Mô hình": df3["Model"],
            "Subj Acc (5-Fold)": df3["Subj_Acc_MeanSD"],
            "Subj BalAcc": df3["Subj_BalAcc_MeanSD"],
            "Subj Macro-F1": df3["Subj_F1_MeanSD"],
            "OOF Acc (%)": df3["OOF_Subj_Acc"],
            "OOF BalAcc (%)": df3["OOF_Subj_BalAcc"],
            "OOF F1 (%)": df3["OOF_Subj_F1"],
            "OOF AUC": df3["OOF_Subj_AUC"],
            "Recall AD / FTD / CN (%)": [
                f"{r.Recall_AD:.1f} / {r.Recall_FTD:.1f} / {r.Recall_CN:.1f}"
                for r in df3.itertuples()
            ],
        }
    )
    st.dataframe(tbl10, hide_index=True, width="stretch")
    st.caption("Nguồn · results/model_comparison_3class.csv (Stratified Group 5-Fold CV, 88 đối tượng, 0% rò rỉ dữ liệu).")

    # Hình 25: 4 Confusion Matrices in a clean 2x2 grid (generous width, zero crowding)
    st.subheader("Hình 25 · Ma trận nhầm lẫn cấp bệnh nhân của cả 4 mô hình (88 đối tượng)")
    row_top = st.columns(2)
    row_bot = st.columns(2)
    grid_cols = [*row_top, *row_bot]
    y_true = preds["True_Label"].to_numpy()
    for col, mname in zip(grid_cols, MODEL_ORDER):
        suf = PRED_SUFFIX[mname]
        y_pred = preds[f"Pred_{suf}"].to_numpy()
        cm = confusion_matrix(y_true, y_pred, labels=LABELS)
        pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        acc = (y_true == y_pred).mean() * 100
        fig = go.Figure(
            go.Heatmap(
                z=pct,
                x=LABELS,
                y=LABELS,
                text=[[f"{n} ({v:.1%})" for n, v in zip(r, p)] for r, p in zip(cm, pct)],
                texttemplate="%{text}",
                textfont=dict(size=12),
                colorscale="Blues",
                zmin=0,
                zmax=1,
                showscale=False,
                hovertemplate="Thật %{y} · Dự đoán %{x}<br>%{text}<extra></extra>",
            )
        )
        fig.update_layout(
            title=dict(text=f"{mname} (OOF Acc = {acc:.2f}%)", x=0.5, font=dict(size=13)),
            height=280,
            margin=dict(t=42, b=42, l=64, r=16),
            yaxis=dict(autorange="reversed", title=dict(text="Nhãn thực tế", standoff=10), automargin=True),
            xaxis=dict(title="Nhãn dự đoán", automargin=True),
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        col.plotly_chart(fig, theme=None, config=CHART)

    # Hình 26a (ROC-AUC 4 model chồng) & Hình 27a (Biểu đồ cột 3 chỉ số)
    left, right = st.columns(2)
    with left:
        st.subheader("Hình 26a · ROC-AUC Macro OvR chồng 4 mô hình (3 lớp)")
        roc_fig = go.Figure()
        roc_fig.add_scatter(
            x=[0, 1], y=[0, 1], mode="lines", name="Ngẫu nhiên (0.50)",
            line=dict(color="#CCCCCC", dash="dash"), showlegend=False
        )
        fpr_grid = np.linspace(0, 1, 200)
        for mname in MODEL_ORDER:
            suf = PRED_SUFFIX[mname]
            probs = np.column_stack(
                [preds[f"P_AD_{suf}"], preds[f"P_FTD_{suf}"], 1.0 - preds[f"P_Dem_{suf}"]]
            )
            tprs = []
            aucs = []
            for ci, lab in enumerate(LABELS):
                yb = (y_true == lab).astype(int)
                fp, tp, _ = roc_curve(yb, probs[:, ci])
                tprs.append(np.interp(fpr_grid, fp, tp))
                aucs.append(roc_auc_score(yb, probs[:, ci]))
            mean_tpr = np.mean(tprs, axis=0)
            mean_tpr[0] = 0.0
            mean_tpr[-1] = 1.0
            macro_auc = float(np.mean(aucs))
            is_hbn = mname == MODEL
            roc_fig.add_scatter(
                x=fpr_grid,
                y=mean_tpr,
                mode="lines",
                name=f"{SHORT[mname]} (AUC={macro_auc:.4f})",
                line=dict(color=MODEL_COLORS[mname], width=3.2 if is_hbn else 1.8),
            )
        roc_fig.update_layout(
            height=360,
            margin=dict(t=36, b=48, l=52, r=16),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis=dict(title="False Positive Rate (1 − Specificity)", range=[0, 1], gridcolor="#eee"),
            yaxis=dict(title="True Positive Rate (Sensitivity)", range=[0, 1.02], gridcolor="#eee"),
            legend=dict(orientation="h", y=1.15, x=0.5, xanchor="center", font=dict(size=11)),
        )
        st.plotly_chart(roc_fig, theme=None, config=CHART)

    with right:
        st.subheader("Hình 27a · So sánh Accuracy, Balanced Acc và Macro-F1 (3 lớp)")
        bar_fig = go.Figure()
        metric_cols = [("Accuracy", "OOF_Subj_Acc"), ("Balanced Acc", "OOF_Subj_BalAcc"), ("Macro-F1", "OOF_Subj_F1")]
        for _, row in df3.iterrows():
            mname = row["Model"]
            vals = [row[c] for _, c in metric_cols]
            bar_fig.add_bar(
                name=SHORT[mname],
                x=[lbl for lbl, _ in metric_cols],
                y=vals,
                marker_color=MODEL_COLORS[mname],
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        bar_fig.update_layout(
            barmode="group",
            height=360,
            margin=dict(t=36, b=48, l=52, r=16),
            paper_bgcolor="white",
            plot_bgcolor="white",
            yaxis=dict(title="Phần trăm (%)", range=[40, 82], gridcolor="#eee"),
            legend=dict(orientation="h", y=1.15, x=0.5, xanchor="center", font=dict(size=11)),
        )
        st.plotly_chart(bar_fig, theme=None, config=CHART)

    with st.expander("Tra cứu chi tiết từng mô hình & mở lại ca dự đoán sai"):
        out_of_sample()


# ==================== TAB 2: BẢNG 11 + HÌNH 26b, 27b ====================
def tab_binary():
    df = pd.read_csv(verified("results/model_comparison_binary.csv"))
    st.subheader("Bảng 11 · Hiệu năng cấp bệnh nhân trên 2 bài toán nhị phân (AD vs CN: 65 ĐT; Dementia vs CN: 88 ĐT)")

    tbl11 = df.rename(
        columns={
            "Model": "Mô hình",
            "AD_vs_CN_Acc": "AD–CN Acc (%)",
            "AD_vs_CN_BalAcc": "AD–CN BalAcc (%)",
            "AD_vs_CN_F1": "AD–CN F1 (%)",
            "AD_vs_CN_AUC": "AD–CN AUC",
            "Dem_vs_CN_Acc": "Dem–CN Acc (%)",
            "Dem_vs_CN_BalAcc": "Dem–CN BalAcc (%)",
            "Dem_vs_CN_AUC": "Dem–CN AUC",
        }
    )
    st.dataframe(tbl11, hide_index=True, width="stretch")
    st.caption(
        "Nguồn · results/model_comparison_binary.csv · AD vs CN dùng checkpoint riêng (65 ĐT); "
        "Dementia (AD+FTD) vs CN suy trực tiếp từ 3 lớp qua P(Dem) = 1 − P(CN) (88 ĐT)."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Hình 27b · AD vs CN (65 ĐT) so với mốc quốc tế")
        bar_fig = go.Figure()
        metric_cols = [("Accuracy", "AD_vs_CN_Acc"), ("Balanced Acc", "AD_vs_CN_BalAcc"), ("Macro-F1", "AD_vs_CN_F1")]
        for _, row in df.iterrows():
            mname = row["Model"]
            vals = [row[c] for _, c in metric_cols]
            bar_fig.add_bar(
                name=SHORT[mname],
                x=[lbl for lbl, _ in metric_cols],
                y=vals,
                marker_color=MODEL_COLORS[mname],
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        bar_fig.add_hline(
            y=83.28, line_dash="dash", line_color="#1D1D1F", line_width=1.6,
            annotation_text="DICE-net (IEEE Access 2023): 83.28%",
            annotation_position="top right",
            annotation_bgcolor="rgba(255,255,255,0.92)",
            annotation_font_size=11,
            annotation_yshift=4,
        )
        bar_fig.add_hline(
            y=77.01, line_dash="dot", line_color="#555555", line_width=1.4,
            annotation_text="Miltiadous Data 2023 (RF): 77.01%",
            annotation_position="bottom right",
            annotation_bgcolor="rgba(255,255,255,0.92)",
            annotation_font_size=11,
            annotation_yshift=-4,
        )
        bar_fig.update_layout(
            barmode="group",
            height=390,
            margin=dict(t=44, b=48, l=52, r=16),
            paper_bgcolor="white",
            plot_bgcolor="white",
            yaxis=dict(title="Phần trăm (%)", range=[62, 98], gridcolor="#eee"),
            legend=dict(orientation="h", y=1.15, x=0.5, xanchor="center", font=dict(size=11)),
        )
        st.plotly_chart(bar_fig, theme=None, config=CHART)

    with right:
        st.subheader("Hình 26b · ROC-AUC chồng 4 mô hình (AD vs CN & Dem vs CN)")
        sub_task = st.radio(
            "Đường ROC", ["AD vs CN (65 ĐT)", "Dementia vs CN (88 ĐT)"],
            horizontal=True, label_visibility="collapsed", key="w_bin_roc"
        )
        roc_fig = go.Figure()
        roc_fig.add_scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(color="#CCCCCC", dash="dash"), showlegend=False
        )
        if sub_task.startswith("AD"):
            ac_df = pd.read_csv(verified("results/subject_predictions_ad_cn.csv"))
            yt = ac_df["True_y"].to_numpy()
            for mname in MODEL_ORDER:
                suf = PRED_SUFFIX[mname]
                prob = ac_df[f"P_AD_{suf}"].to_numpy()
                fp, tp, _ = roc_curve(yt, prob)
                auc = roc_auc_score(yt, prob)
                roc_fig.add_scatter(
                    x=fp, y=tp, mode="lines",
                    name=f"{SHORT[mname]} (AUC={auc:.4f})",
                    line=dict(color=MODEL_COLORS[mname], width=3.2 if mname == MODEL else 1.8),
                )
        else:
            p3 = pd.read_csv(verified("results/subject_predictions_3class.csv"))
            yt = (p3["True_Label"] != "CN").astype(int).to_numpy()
            for mname in MODEL_ORDER:
                suf = PRED_SUFFIX[mname]
                prob = p3[f"P_Dem_{suf}"].to_numpy()
                fp, tp, _ = roc_curve(yt, prob)
                auc = roc_auc_score(yt, prob)
                roc_fig.add_scatter(
                    x=fp, y=tp, mode="lines",
                    name=f"{SHORT[mname]} (AUC={auc:.4f})",
                    line=dict(color=MODEL_COLORS[mname], width=3.2 if mname == MODEL else 1.8),
                )
        roc_fig.update_layout(
            height=345,
            margin=dict(t=36, b=48, l=52, r=16),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis=dict(title="False Positive Rate (1 − Specificity)", range=[0, 1], gridcolor="#eee"),
            yaxis=dict(title="True Positive Rate (Sensitivity)", range=[0, 1.02], gridcolor="#eee"),
            legend=dict(orientation="h", y=1.15, x=0.5, xanchor="center", font=dict(size=11)),
        )
        st.plotly_chart(roc_fig, theme=None, config=CHART)


# ==================== TAB 3: BẢNG 12 (ĐA GIAO THỨC & ĐỐI CHIẾU QUỐC TẾ) ====================
def protocols():
    audit = json.load(verified("results/multiprotocol_audit.json"))
    repeat = audit["repeated_5x5_cv"]
    loso = audit["loso_88"]

    st.subheader("Bảng 12 · Kiểm định đa giao thức (5×5 Repeated CV + LOSO-88) và đối chiếu quốc tế")
    metric = st.selectbox("Chỉ số biểu đồ", [*METRICS, "Recall FTD"])
    k = METRICS.get(metric, "recall_ftd")
    frame = pd.DataFrame(
        {
            "5×5 CV": {m: r["mean"][k] for m, r in repeat.items()},
            "LOSO-88": {m: r[k] for m, r in loso.items()},
        }
    )
    plot_scores(frame, metric)

    # Full Table 12 matching Word report (with verified literature benchmarks)
    rows = [
        {
            "Mô hình / Công trình đối chiếu (0% leakage)": "Miltiadous et al. (Data 2023, Table 2)",
            "Giao thức": "LOSO (65 ĐT)",
            "3C Acc (%)": "—",
            "3C BalAcc / F1": "—",
            "3C Macro-AUC": "—",
            "FTD / AD–CN nổi bật": "AD vs CN: 77.01% (RF) / 76.43% (LightGBM)",
        },
        {
            "Mô hình / Công trình đối chiếu (0% leakage)": "DICE-net (IEEE Access 2023, Table 4)",
            "Giao thức": "LOSO (65 ĐT)",
            "3C Acc (%)": "—",
            "3C BalAcc / F1": "—",
            "3C Macro-AUC": "—",
            "FTD / AD–CN nổi bật": "AD vs CN: 83.28% (F1 84.12%)",
        },
        {
            "Mô hình / Công trình đối chiếu (0% leakage)": "Leakage-Safe 3-Class LOSO Benchmark",
            "Giao thức": "LOSO-88 (3 lớp)",
            "3C Acc (%)": "70.45%",
            "3C BalAcc / F1": "—",
            "3C Macro-AUC": "—",
            "FTD / AD–CN nổi bật": "Trần tham chiếu 3 lớp sạch",
        },
    ]
    for m, r in repeat.items():
        mn, sd = r["mean"], r["sd"]
        note = f"FTD {mn['recall_ftd']:.1f}%"
        if m == MODEL:
            note += " | AD–CN 87.69% (vượt DICE-net +4.41%)"
        rows.append(
            {
                "Mô hình / Công trình đối chiếu (0% leakage)": m,
                "Giao thức": "5×5 Repeated CV (25 fold)",
                "3C Acc (%)": f"{mn['acc']:.2f} ± {sd['acc']:.2f}%",
                "3C BalAcc / F1": f"{mn['bal_acc']:.2f}% / {mn['macro_f1']:.2f}%",
                "3C Macro-AUC": f"{mn['macro_auc']:.4f} ± {sd['macro_auc']:.4f}",
                "FTD / AD–CN nổi bật": note,
            }
        )
    for m, r in loso.items():
        note = f"FTD {r['recall_ftd']:.1f}%"
        if "Pillar II" in m:
            note += " (66/88, vượt trần 70.45%)"
        elif m == MODEL:
            note += f"; CN {r['recall_cn']:.1f}%"
        rows.append(
            {
                "Mô hình / Công trình đối chiếu (0% leakage)": f"{m} [LOSO-88]",
                "Giao thức": "LOSO-88 (88 fold)",
                "3C Acc (%)": f"{r['acc']:.2f}%",
                "3C BalAcc / F1": f"{r['bal_acc']:.2f}% / {r['macro_f1']:.2f}%",
                "3C Macro-AUC": f"{r['macro_auc']:.4f}",
                "FTD / AD–CN nổi bật": note,
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "Nguồn · results/multiprotocol_audit.json · Kiểm định 5×5 Repeated CV (25 fold) và LOSO-88 đầy đủ (--loso-full)."
    )


# ==================== TAB 4: BẢNG 13 (RAW DSP vs DERIVATIVES) ====================
def paired():
    st.subheader("Bảng 13 · Kiểm chứng đối xứng Raw tự lọc DSP (Phần 2) vs Data/derivatives/")
    left, right = st.columns([2, 1])
    task = TASKS[left.selectbox("Bài toán đối chứng", list(TASKS))]
    metric = right.selectbox("Chỉ số", list(METRICS))
    scores, (raw_n, der_n) = paired_scores(task, METRICS[metric])
    st.caption(
        f"Cùng 5 fold theo người · Toàn bộ 88 bản ghi gồm {raw_n:,} epoch Raw tự lọc DSP (Notch+BP+CAR+FastICA) và {der_n:,} epoch Derivatives."
    )
    plot_scores(scores, metric)

    # Full Table 13 summary matching Word report
    audit = json.load(verified("results/dsp_raw_vs_derivatives_benchmark.json"))
    raw_d = audit["self_filtered_raw_dsp"]
    der_d = audit["official_derivatives"]
    t13 = []
    for m in ["Logistic Regression", "SVM (RBF)", "Random Forest", "Pillar II (MS-RDCNet-CSD)", MODEL]:
        r3, d3 = raw_d["three_class_88"][m], der_d["three_class_88"][m]
        ra, da = raw_d["ad_vs_cn_65"][m], der_d["ad_vs_cn_65"][m]
        t13.append(
            {
                "Mô hình (đúng cùng 5 Fold)": m,
                "Raw tự lọc DSP: 3C Acc / AUC": f"{r3['acc']:.2f}% / {r3['macro_auc']:.4f}",
                "Derivatives: 3C Acc / AUC": f"{d3['acc']:.2f}% / {d3['macro_auc']:.4f}",
                "Raw tự lọc DSP: AD–CN Acc / AUC": f"{ra['acc']:.2f}% / {ra['roc_auc']:.4f}",
                "Derivatives: AD–CN Acc / AUC": f"{da['acc']:.2f}% / {da['roc_auc']:.4f}",
            }
        )
    st.dataframe(t13, hide_index=True, width="stretch")
    st.caption("Nguồn · results/dsp_raw_vs_derivatives_benchmark.json")


# ==================== TAB 5: BẢNG 9 & HÌNH 24 (NHẬT KÝ HUẤN LUYỆN) ====================
def tab_training_logs():
    logs = pd.read_csv(verified("results/hyperbrainnet_training_logs.csv"))
    st.subheader("Bảng 9 · Nhật ký hội tụ huấn luyện HyperBrainNet trên GPU RTX 4050 (9.600 dòng log)")

    comp_meta = [
        ("3class", "Pillar1_BrainNetCNN", "3 lớp — Trụ cột I: MultiCrop BrainNetCNN"),
        ("3class", "Pillar2_MSRDCNet_Axis1_Dem", "3 lớp — Trụ cột II (Trục 1: Dem vs CN)"),
        ("3class", "Pillar2_MSRDCNet_Axis2_AF", "3 lớp — Trụ cột II (Trục 2: AD vs FTD)"),
        ("ad_vs_cn", "Pillar1_BrainNetCNN", "AD vs CN — Trụ cột I: MultiCrop BrainNetCNN"),
        ("ad_vs_cn", "Pillar2_MSRDCNet_AD_vs_CN", "AD vs CN — Trụ cột II: MS-RDCNet-CSD"),
    ]
    rows = []
    for task_k, pillar_k, label in comp_meta:
        sub = logs[(logs["task"] == task_k) & (logs["pillar"] == pillar_k)]
        if sub.empty:
            continue
        ep_max = int(sub["epoch"].max())
        n_runs = sub.groupby(["fold", "seed"]).ngroups
        first_loss = sub[sub["epoch"] == 1]["train_loss"].mean()
        last = sub[sub["epoch"] == ep_max]
        val_acc_pct = float(last["val_acc"].mean())
        if val_acc_pct <= 1.0:
            val_acc_pct *= 100.0
        rows.append(
            {
                "Thành phần huấn luyện (GPU RTX 4050)": label,
                "Epochs": ep_max,
                "Folds×Seeds": n_runs,
                "Train Loss (Đầu → Cuối)": f"{first_loss:.4f} → {last['train_loss'].mean():.4f}",
                "OOF Val Loss": round(float(last["val_loss"].mean()), 4),
                "OOF Val Acc (%)": f"{val_acc_pct:.2f}%",
                "OOF Val AUC": round(float(last["val_auc"].mean()), 4),
                "ms/ep": round(float(sub["epoch_time_s"].mean() * 1000), 1),
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        f"Tổng cộng {len(logs):,} dòng log từng epoch/fold/seed · Nguồn · results/hyperbrainnet_training_logs.csv."
    )

    st.subheader("Hình 24 · Đường cong hội tụ huấn luyện (Train/Val Loss & OOF ROC-AUC, Mean ± SD)")
    chart_specs = [
        ("3class", "Pillar1_BrainNetCNN", "(a) 3 lớp — Trụ cột I: BrainNetCNN (45 ep)", "#C0392B"),
        ("3class", "Pillar2_MSRDCNet_Axis1_Dem", "(b) 3 lớp — Trụ cột II: Dem vs CN (110 ep)", "#2980B9"),
        ("3class", "Pillar2_MSRDCNet_Axis2_AF", "(c) 3 lớp — Trụ cột II: AD vs FTD (110 ep)", "#8E44AD"),
        ("ad_vs_cn", "Pillar1_BrainNetCNN", "(d) AD vs CN — Trụ cột I: BrainNetCNN (45 ep)", "#27AE60"),
    ]
    c_left, c_right = st.columns(2)
    for idx, (task_k, pillar_k, title, color) in enumerate(chart_specs):
        sub = logs[(logs["task"] == task_k) & (logs["pillar"] == pillar_k)]
        grp = sub.groupby("epoch").agg(
            tr_m=("train_loss", "mean"),
            tr_s=("train_loss", "std"),
            va_m=("val_loss", "mean"),
            auc_m=("val_auc", "mean"),
        ).reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_scatter(
            x=grp["epoch"], y=grp["tr_m"], name="Train Loss",
            line=dict(color=color, width=2), secondary_y=False,
        )
        fig.add_scatter(
            x=grp["epoch"], y=grp["va_m"], name="OOF Val Loss",
            line=dict(color="#1D1D1F", width=2, dash="dash"), secondary_y=False,
        )
        fig.add_scatter(
            x=grp["epoch"], y=grp["auc_m"], name="OOF ROC-AUC",
            line=dict(color="#E67E22", width=2, dash="dashdot"), secondary_y=True,
        )
        fig.update_layout(
            title=dict(text=title, x=0.02, font=dict(size=13)),
            height=300,
            margin=dict(t=46, b=40, l=48, r=48),
            paper_bgcolor="white",
            plot_bgcolor="white",
            legend=dict(orientation="h", y=1.18, x=1, xanchor="right", font=dict(size=10)),
            xaxis=dict(title="Epoch", gridcolor="#eee"),
        )
        fig.update_yaxes(title_text="Loss", gridcolor="#eee", secondary_y=False)
        fig.update_yaxes(title_text="AUC", range=[0.5, 1.0], showgrid=False, secondary_y=True)
        (c_left if idx % 2 == 0 else c_right).plotly_chart(fig, theme=None, config=CHART)
    st.caption(
        "Ghi chú: Dạng răng cưa đều trên Train Loss ở (b) và (c) đến từ chiến lược điều chuẩn Mixup Beta(0,4; 0,4) "
        "áp dụng xen kẽ theo epoch chẵn/lẻ, giúp đường OOF Val Loss giảm phẳng và chống quá khớp."
    )


# ==================== TAB 6: BẢNG 14 & HÌNH 28 (THỐNG KÊ, XAI & MMSE) ====================
def tab_stats_xai():
    stats = json.load(verified("results/ml_dl_stats_summary.json"))
    preds = pd.read_csv(verified("results/subject_predictions_3class.csv"))

    st.subheader("Bảng 14 · Kiểm định thống kê phi tham số khẳng định ưu thế HyperBrainNet và liên hệ MMSE")
    fr = stats["friedman_roc_auc"]
    b3 = stats["bootstrap_auc_3class_88subj"]
    mc_ac = stats["mcnemar_ad_vs_cn_65subj"]
    mc_3c = stats["mcnemar_3class_88subj"]
    sp = stats["spearman_mmse"]

    t14 = [
        {
            "Kiểm định thống kê": "Friedman Test (5-Fold Macro-AUC)",
            "Cặp / Nhóm so sánh": "4 mô hình (3 lớp)",
            "Thống kê kiểm định": f"χ² = {fr['stat']:.3f}",
            "p-value": f"{fr['p_value']:.4f}",
            "Kết luận thống kê": "Khác biệt toàn cục CÓ Ý NGHĨA THỐNG KÊ (p < 0.05; HyperBrainNet #1 trên 5/5 fold)",
        },
        *[
            {
                "Kiểm định thống kê": "Paired Bootstrap AUC (B=10000, N=88)",
                "Cặp / Nhóm so sánh": pair,
                "Thống kê kiểm định": f"ΔAUC = +{v['delta_auc']:.4f} (95% CI [+{v['ci95'][0]:.4f}, +{v['ci95'][1]:.4f}])",
                "p-value": f"{v['p_value']:.2e}",
                "Kết luận thống kê": "Vượt trội CÓ Ý NGHĨA THỐNG KÊ RẤT CAO (p < 0.001)",
            }
            for pair, v in b3.items()
        ],
        {
            "Kiểm định thống kê": "Exact McNemar (AD vs CN, N=65)",
            "Cặp / Nhóm so sánh": "HyperBrainNet vs LR / SVM / RF",
            "Thống kê kiểm định": "b/c = " + "; ".join(f"{v['a_only_correct']}/{v['b_only_correct']}" for v in mc_ac.values()),
            "p-value": " / ".join(f"{v['p_value']:.4f}" for v in mc_ac.values()),
            "Kết luận thống kê": "Vượt trội CÓ Ý NGHĨA THỐNG KÊ so với RF (p = 0.0386 < 0.05); thắng b > c cả 3 cặp",
        },
        {
            "Kiểm định thống kê": "Exact McNemar (3 lớp, N=88)",
            "Cặp / Nhóm so sánh": "HyperBrainNet vs LR / SVM / RF",
            "Thống kê kiểm định": "b/c = " + "; ".join(f"{v['a_only_correct']}/{v['b_only_correct']}" for v in mc_3c.values()),
            "p-value": " / ".join(f"{v['p_value']:.3f}" for v in mc_3c.values()),
            "Kết luận thống kê": "Thắng số ca đúng riêng (b > c) trên cả 3 cặp đối chiếu",
        },
        {
            "Kiểm định thống kê": "Tương quan Spearman (N=88)",
            "Cặp / Nhóm so sánh": "P(Dementia) vs MMSE",
            "Thống kê kiểm định": f"ρ = {sp['P_Dementia_vs_MMSE']['rho']:.4f}",
            "p-value": f"{sp['P_Dementia_vs_MMSE']['p_value']:.2e}",
            "Kết luận thống kê": "Tương quan nghịch rất chặt, ý nghĩa cực cao (p < 10⁻⁹)",
        },
        {
            "Kiểm định thống kê": "Tương quan Spearman (N=88)",
            "Cặp / Nhóm so sánh": "P(AD) vs MMSE",
            "Thống kê kiểm định": f"ρ = {sp['P_AD_vs_MMSE']['rho']:.4f}",
            "p-value": f"{sp['P_AD_vs_MMSE']['p_value']:.2e}",
            "Kết luận thống kê": "Tương quan nghịch ý nghĩa rất cao (p < 10⁻⁷)",
        },
    ]
    st.dataframe(t14, hide_index=True, width="stretch")
    st.caption("Nguồn · results/ml_dl_stats_summary.json")

    left, right = st.columns(2)
    with left:
        st.subheader("Hình 28d · Liên hệ lâm sàng P(Dementia) vs MMSE (N = 88)")
        sc = go.Figure()
        for lab, color in zip(LABELS, COLORS):
            sub = preds[preds["True_Label"] == lab]
            sc.add_scatter(
                x=sub["MMSE"],
                y=sub["P_Dem_HyperBrainNet"],
                mode="markers",
                name=lab,
                marker=dict(color=color, size=9, opacity=0.88, line=dict(color="white", width=0.8)),
                customdata=np.column_stack([sub["participant_id"], sub["Pred_HyperBrainNet"]]),
                hovertemplate="%{customdata[0]} · Thật " + lab + " · Dự đoán %{customdata[1]}<br>MMSE = %{x} · P(Dem) = %{y:.3f}<extra></extra>",
            )
        # Linear trendline
        xv = preds["MMSE"].to_numpy(dtype=float)
        yv = preds["P_Dem_HyperBrainNet"].to_numpy(dtype=float)
        coef = np.polyfit(xv, yv, 1)
        xline = np.linspace(xv.min(), xv.max(), 50)
        sc.add_scatter(
            x=xline, y=np.polyval(coef, xline), mode="lines",
            name=f"Xu hướng (ρ = {sp['P_Dementia_vs_MMSE']['rho']:.4f})",
            line=dict(color="#1D1D1F", dash="dash", width=1.8),
        )
        sc.update_layout(
            height=380,
            margin=dict(t=36, b=52, l=56, r=16),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis=dict(title="Điểm MMSE (không dùng khi huấn luyện)", gridcolor="#eee", automargin=True),
            yaxis=dict(title="Xác suất suy giảm trí nhớ P(AD + FTD)", range=[0, 1.05], gridcolor="#eee", automargin=True),
            legend=dict(orientation="h", y=1.14, x=0.5, xanchor="center"),
        )
        st.plotly_chart(sc, theme=None, config=CHART)

    with right:
        st.subheader("Hình 28c · Trọng số chú ý XAI (Branch Attention toàn tập)")
        xai = stats["xai_branch_attention"]
        axis_choice = st.radio(
            "Trục phân tích",
            ["Trục 2: AD vs FTD (73.6% Metastability)", "Trục 1: Dementia vs CN (45.3% Multi-Ref SPD)"],
            horizontal=True,
            label_visibility="collapsed",
            key="w_xai_axis",
        )
        weights = xai["axis2_ad_vs_ftd"] if axis_choice.startswith("Trục 2") else xai["axis1_dem_vs_cn"]
        names = sorted(weights, key=weights.get)
        bar_colors = [
            "#C0392B" if ("Metastab" in n or "SPD" in n) else "#7F8C8D"
            for n in names
        ]
        att = go.Figure(
            go.Bar(
                x=[weights[n] * 100 for n in names],
                y=names,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{weights[n]*100:.1f}%" for n in names],
                textposition="outside",
                cliponaxis=False,
            )
        )
        att.update_layout(
            height=345,
            margin=dict(t=24, b=44, l=12, r=48),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis=dict(title="Trọng số chú ý học được (%)", range=[0, 45], gridcolor="#eee"),
            yaxis=dict(automargin=True),
        )
        st.plotly_chart(att, theme=None, config=CHART)
        st.caption(
            f"Top 5 điện cực Saliency BrainNetCNN — AD: {', '.join(xai['top_electrodes_ad'])} · "
            f"FTD: {', '.join(xai['top_electrodes_ftd'])}."
        )


def audit_view(data, issues, files, reset, out_of_sample):
    pages = {
        "Tổng quan 3 lớp (Bảng 10)": lambda: tab_three_class(out_of_sample),
        "Nhị phân & Mốc quốc tế (Bảng 11)": tab_binary,
        "5×5 CV & LOSO (Bảng 12)": protocols,
        "Raw DSP vs Derivatives (Bảng 13)": paired,
        "Nhật ký huấn luyện (Bảng 9)": tab_training_logs,
        "Thống kê & MMSE (Bảng 14)": tab_stats_xai,
    }
    selected = st.radio(
        "Kết quả nghiên cứu", list(pages), horizontal=True, label_visibility="collapsed"
    )
    view = slot(list(pages).index(selected), len(pages))
    try:
        with view:
            pages[selected]()
    except (OSError, ValueError, TypeError, KeyError, Problem) as exc:
        st.warning(
            str(exc)
            if isinstance(exc, Problem)
            else "Không thể đọc bảng kết quả. Kiểm tra tệp trong results/."
        )
