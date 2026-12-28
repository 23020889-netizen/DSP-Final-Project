import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # Initialize before the first Plotly render in a new process.
import random
import streamlit as st
from records import datasets, simulate, upload, read_set, montage, Problem
from plots import slot, wave

st.set_page_config(page_title="NeuroScope · EEG", layout="wide")

st.html(Path(__file__).with_name("theme.css"))
pages = [
    "Tổng quan",
    "Xử lý DSP",
    "Phổ & Topomap",
    "Phân loại AI",
    "So sánh",
    "Đánh giá",
]
icons = ["dashboard", "tune", "graphic_eq", "neurology", "compare_arrows", "analytics"]
s = st.session_state


def reset(record=None, blind=False):
    for k in list(s):
        if k.startswith("w_"):
            del s[k]
    s.update(
        seek_requested=False,
        inference_key=None,
        oof_key=None,
        rec=record,
        blind=blind,
        playing=False,
        time=0.0,
        results={},
        errors=[],
        revealed=False,
        preview_mode=False,
        last_selection=None,
        applied=None,
        other=None,
        cache={},
        images={},
        spec_data=None,
        spec_key=None,
        epoch_key=None,
        epoch_flags=[],
        clock=0.0,
        generation=s.get("generation", 0) + 1,
    )


def go(i):
    s.page = i
    s.playing = False


if "rec" not in s:
    reset(simulate())
    go(0)
if "files" not in s:
    s.files = datasets()
files = s.files
from ai_ui import resources, blind_button, classification, evaluate

models, issues, data = resources()
with st.sidebar:
    st.html(
        """<div class="brand"><span class="mark"><i></i><i></i><i></i><i></i><i></i></span>NeuroScope</div>"""
    )
    for i, label in enumerate(pages):
        st.button(
            label,
            icon=f":material/{icons[i]}:",
            key=f"nav{i}",
            type="primary" if i == s.page else "secondary",
            width="stretch",
            on_click=go,
            args=(i,),
        )
    st.divider()
    if s.blind:
        if st.button("Thoát Blind Demo"):
            reset(simulate())
            go(0)
            st.rerun()
    else:
        blind_button(files, reset, models, data)
    st.caption("Nghiên cứu EEG  ·  DSP + AI")
    st.caption("Chỉ dùng cho nghiên cứu. Không dùng để chẩn đoán.")


def load(fn):
    try:
        with st.spinner("Đang đọc và kiểm tra EEG…"):
            # Swap in one step: a click elsewhere may stop this run at any Streamlit call.
            reset(fn())
    except Problem as e:
        reset()
        s.failure = str(e)
    st.rerun()


# Every page in every mode is a separate view, so none of them leaves elements in another.
view_mode = 2 if s.blind else int(s.get("w_preview", s.preview_mode))
with slot(view_mode * len(pages) + s.page, 3 * len(pages)):
    if s.page in (3, 5) and not s.blind:
        title, preview_control = st.columns([3, 1], vertical_alignment="center")
        title.title(pages[s.page])
    elif s.page:
        st.title(pages[s.page])
    else:
        heading, source_button = st.columns([3, 1], vertical_alignment="center")
        heading.title("Tổng quan EEG")

    if not s.page and not s.blind:
        st.write(
            "Khám phá tín hiệu điện não từ dạng sóng gốc đến phổ tần và phân loại bằng AI."
        )
        with source_button.popover(
            "Chọn bản ghi",
            icon=":material/folder_open:",
            type="primary",
            width="stretch",
        ):
            mode = st.radio(
                "Nguồn", ["Mô phỏng", "Dataset", "Tải lên"], horizontal=True
            )
            if mode == "Mô phỏng":
                seed = st.number_input("Seed", 0, 999999, 42)
                if st.button("Tạo tín hiệu"):
                    load(lambda: simulate(seed))
            else:
                kind = st.radio("Loại EEG", ["Raw", "Derivatives"], horizontal=True)
                if mode == "Dataset":
                    if st.button("Quét lại thư mục"):
                        s.files = datasets()
                        st.rerun()
                    pool = [k for k in files if k[1] == kind]
                    if pool:
                        person = st.selectbox(
                            "Đối tượng",
                            pool,
                            format_func=lambda k: k[0],
                            key=f"ds_person_{kind}",
                        )
                        path = st.selectbox(
                            "Bản ghi",
                            files[person],
                            format_func=lambda v: v.name,
                            key=f"ds_path_{kind}_{person[0]}",
                        )
                        if st.button("Nạp EEG"):
                            load(lambda: read_set(path, person[1], person[0]))
                        if st.button("Ngẫu nhiên"):
                            choice = random.choice(pool)
                            load(lambda: read_set(files[choice][0], kind, choice[0]))
                    else:
                        st.info(
                            "Đặt EEG_DATA trỏ tới thư mục BIDS hoặc thêm dữ liệu vào Data/."
                        )
                else:
                    up = st.file_uploader(
                        "EEGLAB (.set, .fdt) · µV hoặc EDF (.edf)",
                        ["set", "fdt", "edf"],
                        accept_multiple_files=True,
                        key=f"upload_{s.generation}",
                    )
                    if st.button("Đọc tệp"):
                        load(lambda: upload(up, kind))
        if (
            s.rec
            and s.rec.source == "Mô phỏng"
            and len(files.get(("sub-010", "Derivatives"), [])) == 1
        ):
            if st.button(
                "Mở EEG thật · sub-010 · Derivatives", icon=":material/neurology:"
            ):
                load(
                    lambda: read_set(
                        files["sub-010", "Derivatives"][0], "Derivatives", "sub-010"
                    )
                )
    r = s.rec
    if s.page in (3, 5) and not s.blind:
        from ai_ui import preview_mode, preview_ai

        with preview_control:
            preview_enabled = preview_mode()
        if preview_enabled:
            st.html(
                '<div class="preview-note"><b>Preview</b>　Dữ liệu minh họa độc lập · Không dùng EEG đang mở · Không phải kết quả nghiên cứu</div>'
            )
            if s.page == 3:
                preview_ai()
            else:
                from preview import dashboard

                evaluate(dashboard(), {}, {}, None, preview=True)
            st.stop()
    if s.page == 5 and not s.blind:
        try:
            evaluate(data, issues, files, reset)
        except Problem as e:
            st.error(str(e))
        st.stop()
    if not r:
        st.error(s.get("failure", "Chọn bản ghi trên trang Tổng quan."))
        st.stop()
    sim = r.source == "Mô phỏng"
    tag = "Blind Demo" if s.blind else ("Seed " + r.uid if sim else r.uid or "Tải lên")
    import html

    source = (
        '<span class="sim">⚠ Mô phỏng</span>' if sim else f"<span>{r.source}</span>"
    )
    st.html(
        f'<div class="status">{source}<b>{html.escape(tag)}</b><span>{r.sec:g} s</span><span>{len(r.names)} kênh</span><span>{r.fs:g} Hz</span><span>EEG · µV</span></div>'
    )
    if s.blind and s.page in (4, 5):
        st.info("Đã khóa để bảo vệ nhãn trong Blind Demo.")
        st.stop()
    if r.flat:
        st.warning("Có kênh phẳng · đã khóa suy luận.")
    if not s.page:
        with st.container(border=True, key="preview"):
            left, right = st.columns([3, 1], vertical_alignment="center")
            left.subheader("Dạng sóng EEG")
            regions = {
                "Tùy chọn": "",
                "Trán": "F",
                "Trung tâm": "C",
                "Thái dương": "T",
                "Đỉnh": "P",
                "Chẩm": "O",
            }
            with right.popover("Chọn vùng"):
                for region, prefix in list(regions.items())[1:]:
                    subset = [n for n in r.names if n.startswith(prefix)]
                    if subset and st.button(region, key="w_region_" + prefix):
                        s.w_ch = subset
            a, b, c = st.columns([3, 1, 1])
            if "w_ch" not in s:
                s.w_ch = r.names[:5]
            chans = a.multiselect("Kênh", r.names, key="w_ch")
            size = b.selectbox("Khoảng (s)", [2, 5, 10, 30], 1, key="w_len")
            t = c.number_input(
                "Bắt đầu (s)", 0.0, max(0.0, r.sec - size), step=1.0, key="w_t"
            )
            if not chans:
                st.info("Chọn ít nhất một kênh hoặc một vùng để xem sóng.")
            if chans:
                wave(
                    r.x[[r.names.index(n) for n in chans]],
                    r.fs,
                    chans,
                    t,
                    min(r.sec, t + size),
                    "overview",
                )
        with st.expander("Chất lượng bản ghi"):
            st.write(
                f"{r.x.shape[1]} mẫu/kênh · Biên độ {r.bounds[0]:.2f} … {r.bounds[1]:.2f} µV"
            )
            if r.note:
                st.write("Kênh EDF · " + r.note)
            for name, items in [
                ("Thiếu so với 19 kênh", r.missing),
                ("Kênh phẳng", r.flat),
            ]:
                if items:
                    st.warning(name + " · " + ", ".join(items))
            st.write(
                "Montage chuẩn 10–20 theo tên"
                if montage(r)
                else "Thiếu tọa độ phù hợp, không thể vẽ Topomap."
            )
        if not files:
            st.caption(
                "Chưa có dataset · Đặt EEG_DATA trỏ đến thư mục BIDS để đọc EEG thật."
            )
    elif s.page in [1, 2, 4]:
        from analysis_ui import dsp_page, player, compare

        try:
            if s.page == 1:
                dsp_page(r)
                if models:
                    from ai import validate, config
                    from analysis_ui import reset_config

                    for index, m in enumerate(models):
                        try:
                            validate(m, r)
                        except Problem:
                            continue
                        st.button(
                            "Dùng cấu hình AI · " + m["name"],
                            key="w_ai" + str(index),
                            on_click=reset_config,
                            args=(config(m),),
                        )
            elif s.page == 2:
                player(r)
            else:
                from ai_ui import compare_predictions

                compare(r, files)
                if s.other:
                    compare_predictions(r, s.other, data)
        except Problem as ex:
            st.error(str(ex))
    elif s.page == 3:
        classification(r, models, issues, data)
