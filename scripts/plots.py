import streamlit as st
import numpy as np
import plotly.graph_objects as go

TEAL = "#00776F"
BLUE = "#0066CC"
# Keep "save image" and "reset axes". Dragging still zooms, a double click zooms back out.
CHART = {
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": [
        "zoom2d",
        "pan2d",
        "select2d",
        "lasso2d",
        "zoomIn2d",
        "zoomOut2d",
        "autoScale2d",
    ],
}


def slot(active, count):
    """
    Give each of `count` views its own place, blank all but the active one, and return that one.

    Streamlit keeps old elements until the whole script has run, so a slow view would otherwise show
    the previous one underneath. Clearing and refilling a single place does not work, because
    Streamlit merges both messages before they reach the browser.
    """
    return [st.container() if i == active else st.empty() for i in range(count)][active]


def plot(fig, x, y, height=300, key=None):
    fig.update_layout(
        height=height,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Segoe UI, system-ui, sans-serif", size=13, color="#526172"),
        margin=dict(l=12, r=20, t=18, b=12),
        legend=dict(orientation="h", y=1.04, yanchor="bottom"),
        hovermode="closest",
    )
    fig.update_xaxes(title=x, gridcolor="#E9EEF2", zeroline=False, automargin=True)
    fig.update_yaxes(title=y, gridcolor="#E9EEF2", zeroline=False, automargin=True)
    st.plotly_chart(
        fig,
        theme=None,
        key=key,
        config=CHART,
    )


def wave(x, fs, names, start, end, key, scale=None, color=TEAL):
    a, b = round(start * fs), round(end * fs)
    x = x[:, a:b]
    if not x.size:
        return st.info("Không đủ dữ liệu")
    step = scale or max(1, np.max(abs(x)) * 2.1)
    fig = go.Figure()
    ticks = -np.arange(len(x)) * step
    for j, (name, row) in enumerate(zip(names, x)):
        idx = display_indices(row)
        fig.add_scatter(
            x=(a + idx) / fs,
            y=row[idx] + ticks[j],
            customdata=row[idx],
            name=name,
            line=dict(color=color if j % 2 == 0 else BLUE, width=1.35),
            hovertemplate="%{x:.3f} s · %{customdata:.2f} µV",
            showlegend=False,
        )
    fig.update_yaxes(range=[ticks[-1] - step * 0.52, step * 0.52])
    if len(x) > 1:
        fig.update_yaxes(tickvals=ticks, ticktext=names)
    plot(
        fig,
        "Thời gian (s)",
        "µV" if len(x) == 1 else f"Kênh · cách {step:.1f} µV",
        max(276, len(x) * 55),
        key,
    )


def display_indices(row):
    """Keep min/max per bucket plus a partial final bucket, never decimate science."""
    if len(row) <= 5000:
        return np.arange(len(row))
    width = (len(row) + 2499) // 2500
    n = len(row) // width * width
    chunks = row[:n].reshape(-1, width)
    offsets = np.arange(0, n, width)
    return np.unique(
        np.r_[
            0,
            offsets + chunks.argmax(1),
            offsets + chunks.argmin(1),
            np.arange(n, len(row)),
            len(row) - 1,
        ]
    )
