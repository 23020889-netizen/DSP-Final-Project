"""Read-only views of team benchmarks. No training or cross-validation runs in the app."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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
        margin=dict(l=8, r=40, t=15, b=8),
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", y=1.01, x=0, yanchor="bottom"),
        yaxis=dict(automargin=True, autorange="reversed"),
        xaxis=dict(
            title=name,
            range=[0, 1 if auc else 100],
            gridcolor="#E9EEF2",
            ticksuffix="" if auc else "%",
            automargin=True,
        ),
    )
    st.plotly_chart(fig, theme=None, config=CHART)


def paired():
    st.subheader("Raw DSP và Derivatives")
    left, right = st.columns([2, 1])
    task = TASKS[left.selectbox("Bài toán đối chứng", list(TASKS))]
    metric = right.selectbox("Chỉ số", list(METRICS))
    scores, (raw_n, der_n) = paired_scores(task, METRICS[metric])
    st.caption(
        f"Cùng 5 fold theo người · Toàn bộ 88 bản ghi có {raw_n:,} epoch Raw DSP và {der_n:,} epoch Derivatives."
    )
    plot_scores(scores, metric)
    st.caption(
        "E4 dùng Notch, Butterworth, CAR và FastICA trên Raw. E5 dùng Derivatives. "
        "Chưa có kết quả E1–E3. Đây là lần đối chứng riêng của nhóm, nên điểm Derivatives có thể khác bảng ngoài mẫu chính."
    )
    scores["Raw DSP − Derivatives"] = scores["Raw DSP"] - scores["Derivatives"]
    st.dataframe(scores.round(4 if metric == "AUC" else 2))
    st.caption(
        "Nguồn · results/dsp_raw_vs_derivatives_benchmark.json · Chênh lệch theo điểm phần trăm, riêng AUC dùng thang 0–1."
    )


def protocols():
    audit = json.load(verified("results/multiprotocol_audit.json"))
    repeat = audit["repeated_5x5_cv"]
    loso = audit["loso_88"]
    st.subheader("Kiểm định trên 88 người · AD / FTD / CN")
    metric = st.selectbox("Chỉ số", [*METRICS, "Recall FTD"])
    k = METRICS.get(metric, "recall_ftd")
    digits = 4 if metric == "AUC" else 2
    st.caption(
        "5×5 CV lấy trung bình 5 lần chia lại tập người. LOSO giữ lại từng người để kiểm tra. Nhóm chỉ công bố LOSO cho hai nhánh và mô hình kết hợp."
    )
    frame = pd.DataFrame(
        {
            "5×5 CV": {m: r["mean"][k] for m, r in repeat.items()},
            "LOSO-88": {m: r[k] for m, r in loso.items()},
        }
    )
    plot_scores(frame, metric)
    frame.insert(1, "SD giữa 5 lần", [repeat[m]["sd"][k] for m in frame.index])
    st.dataframe(frame.round(digits))
    st.caption(
        "Nguồn · results/multiprotocol_audit.json · Ô trống là kết quả chưa công bố."
    )


def binary():
    df = pd.read_csv(verified("results/model_comparison_binary.csv")).set_index("Model")
    st.subheader("Phân loại nhị phân · Derivatives")
    task = st.radio(
        "Bài toán", ["AD / CN · 65 người", "AD + FTD / CN · 88 người"], horizontal=True
    )
    prefix = "AD_vs_CN_" if task.startswith("AD /") else "Dem_vs_CN_"
    table = df.filter(regex="^" + prefix).rename(
        columns=lambda col: col.removeprefix(prefix)
    )
    table = table.rename(
        columns={
            "Acc": "Accuracy (%)",
            "BalAcc": "Balanced Accuracy (%)",
            "F1": "Macro-F1 (%)",
        }
    )
    st.dataframe(table)
    st.caption(
        "AD / CN dùng checkpoint riêng. AD + FTD / CN gộp hai lớp từ mô hình ba lớp. Bảng chỉ có số liệu tổng hợp theo người."
    )
    st.caption("Nguồn · results/model_comparison_binary.csv")


def audit_view(out_of_sample):
    pages = {
        "Ngoài mẫu": out_of_sample,
        "Thí nghiệm DSP": paired,
        "5×5 CV và LOSO": protocols,
        "Nhị phân": binary,
    }
    selected = st.radio(
        "Kết quả nghiên cứu", list(pages), horizontal=True, label_visibility="collapsed"
    )
    view = slot(list(pages).index(selected), len(pages))
    if pages[selected] is out_of_sample:
        with view:
            return out_of_sample()
    try:
        with view:
            pages[selected]()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        st.warning(
            str(exc)
            if isinstance(exc, Problem)
            else "Không thể đọc bảng kết quả. Kiểm tra tệp trong results/."
        )
