from dataclasses import replace
import time
import streamlit as st
from records import montage, simulate, read_set
from dsp import *
from research import GroupDSP, windows, check_record
from spectral import shared_limits, measurements, analyze_frame
from plots import wave, plot, go, TEAL, BLUE
from preload import preload

s = st.session_state
COLUMNS = 700  # of the STFT chart, which is about 1000 pixels wide


def current(r):
    if s.applied:
        return s.applied
    if r.source == "Derivatives" or r.fs <= 100 or r.x.shape[1] < 40:
        return OFF
    return Config(car=len(r.names) > 1)


def result(r, c):
    with st.spinner("Đang xử lý tín hiệu…"):
        return cached_process(s.cache, r, c)


def fmt(x):
    return f"{x:.3g}" if np.isfinite(x) else "Không đủ dữ liệu"


def db(p):
    return 10 * np.log10(np.maximum(p, 1e-15))


def psd(rows, key):
    fig = go.Figure()
    for x, fs, name, color in rows:
        f, p = spectrum(x, fs)
        if p.ndim == 2:
            p = p.mean(0)
        m = f <= 65
        fig.add_scatter(x=f[m], y=db(p[m]), name=name, line_color=color)
    for a, b, name, col in zip(
        EDGES, EDGES[1:], BANDS, ["#c4ddfb", "#d7ccf2", "#a4e2ce", "#ffdda8", "#ffc2b1"]
    ):
        fig.add_vrect(
            x0=a, x1=b, fillcolor=col, opacity=0.32, line_width=0, layer="below"
        )
    plot(fig, "Tần số (Hz)", "PSD (dB re 1 µV²/Hz)", 276 if key == "pps" else 310, key)
    st.caption(
        "Delta 0,5–4  ·  Theta 4–8  ·  Alpha 8–13  ·  Beta 13–30  ·  Gamma 30–45 Hz"
    )


def sequence(c):
    if isinstance(c, GroupDSP):
        steps = (
            "Derivatives"
            if c.source == "Derivatives"
            else "Notch 50 Hz → 0,5–45 Hz → CAR" + (" → FastICA" if c.ica else "")
        )
        return steps + " → 250 Hz · 4 s / bước 2 s · ngưỡng 1–300 µV có dự phòng"
    if isinstance(c, TeamConfig):
        return f"DSP nhóm · {c.version} · {c.rate:g} Hz · ngưỡng {c.limit:g} µV"
    return (
        " → ".join(
            filter(
                None,
                [
                    f"{c.noise} · {c.amp:g} µV" if c.noise != "Không" else "",
                    f"Notch {c.notch:g} Hz Q={c.q:g}" if c.notch else "",
                    f"{c.low:g}–{c.high:g} Hz bậc {c.order}" if c.low else "",
                    "CAR" if c.car else "",
                    f"{c.rate} Hz" if c.rate else "",
                    f"Loại > {c.limit:g} µV" if c.limit else "",
                ],
            )
        )
        or "Giữ nguyên"
    )


def configure(r, c):
    with st.popover("Bộ lọc & nhiễu", type="primary", icon=":material/tune:"):
        st.caption("Bản nháp · chỉ thay đổi tín hiệu sau khi áp dụng")
        with st.form("parameters" + str(s.generation)):
            noise = st.selectbox(
                "Nhiễu mô phỏng",
                opts := ["Không", "50 Hz", "Gaussian", "Trôi nền", "Chớp mắt"],
                opts.index(c.noise),
            )
            a, b = st.columns(2)
            amp = a.number_input("Biên độ (µV)", 0.0, value=float(c.amp))
            seed = b.number_input("Seed", 0, value=c.seed)
            onset = a.number_input("Chớp mắt (s)", 0.0, value=float(c.onset))
            notch = a.checkbox("Notch", bool(c.notch))
            freq = a.number_input("Tần số (Hz)", 0.01, value=float(c.notch or 50))
            q = a.number_input("Q", value=float(c.q))
            band = b.checkbox("Butterworth", bool(c.high))
            low = b.number_input("Thấp (Hz)", 0.01, value=float(c.low or 0.5))
            high = b.number_input("Cao (Hz)", 0.01, value=float(c.high or 45))
            order = b.number_input("Bậc", 1, 10, c.order)
            car = a.checkbox("CAR", c.car)
            sample = a.checkbox("Lấy mẫu lại", bool(c.rate))
            rate = a.number_input("Đích (Hz)", 2, 2000, c.rate or 250)
            reject = b.checkbox("Loại epoch", bool(c.limit))
            limit = b.number_input("Đỉnh–đỉnh (µV)", 1.0, value=float(c.limit or 150))
            st.caption("FastICA có trong mục DSP nhóm cho Raw hoặc mô phỏng.")
            apply = st.form_submit_button("Áp dụng", type="primary")
    if apply:
        new = Config(
            freq if notch else 0,
            q,
            low if band else 0,
            high if band else 0,
            order,
            car,
            rate if sample else 0,
            limit if reject else 0,
            noise,
            amp,
            seed,
            onset,
        )
        try:
            result(r, new)
        except Problem as e:
            st.error("Chưa áp dụng. " + str(e))
            return
        s.applied = new
        s.playing = False
        st.rerun()


def reset_config(new):
    s.applied = new
    s.generation += 1
    s.playing = False


def dsp_page(r):
    c = current(r)
    actions = st.container(horizontal=True, vertical_alignment="center")
    with actions:
        if not isinstance(c, (TeamConfig, GroupDSP)):
            configure(r, c)
    with actions.popover("DSP nhóm", icon=":material/science:"):
        try:
            check_record(r, r.source)
        except Problem as exc:
            st.info(str(exc))
        else:
            derivative = r.source == "Derivatives"
            if derivative:
                st.caption("Đầu vào AI · Giữ nguyên Derivatives trước khi lấy mẫu lại.")
            else:
                st.caption(
                    "Notch 50 Hz Q=30 → Butterworth 0,5–45 Hz bậc 4 → CAR. Chỉ để phân tích tín hiệu."
                )
            ica = not derivative and st.checkbox(
                "FastICA · loại nhiễu mắt", key="w_ica"
            )
            if ica:
                st.caption(
                    "15 thành phần · Tối đa 2 có |r| ≥ 0,65 với Fp1 hoặc Fp2 ở 1–10 Hz. Có thể mất thời gian trên CPU."
                )
            if st.button(
                "Dùng cấu hình AI" if derivative else "Áp dụng DSP nhóm", type="primary"
            ):
                new = GroupDSP(r.source, ica)
                result(r, new)
                reset_config(new)
                st.rerun()
    # Offer each action only while it has something to undo.
    if getattr(c, "noise", "Không") != "Không":
        actions.button(
            "Xóa nhiễu", on_click=reset_config, args=(replace(c, noise="Không"),)
        )
    if s.applied:
        actions.button("Đặt lại", on_click=reset_config, args=(None,))
    if isinstance(c, (TeamConfig, GroupDSP)):
        st.caption("Đang dùng DSP nhóm · Đặt lại để thử bộ lọc.")
    st.caption("Đã áp dụng · " + sequence(c))
    z, y, fs, sos = result(r, c)
    if isinstance(c, GroupDSP):
        if c.ica:
            if sos["unconverged"]:
                st.warning(
                    "FastICA chưa hội tụ sau 300 vòng. Kết quả loại nhiễu chỉ để tham khảo."
                )
            rejected = ", ".join(str(idx) for idx in sos["rejected"]) or "không có"
            st.caption(
                "FastICA · |r| ≥ 0,65 với Fp1/Fp2 · Thành phần loại (từ 0) · "
                + rejected
            )
        sos = None if c.source == "Derivatives" else filters(Config(), r.fs)
    a, b, d = st.columns(3)
    name = a.selectbox("Kênh EEG", r.names, key="w_dch")
    i = r.names.index(name)
    length = b.selectbox("Cửa sổ (s)", [2, 5, 10, 30], 1)
    t = d.number_input("Từ giây", 0.0, max(0.0, r.sec - length), key="w_dt")
    end = min(t + length, r.sec)
    rows = [(r.x[i], r.fs, "Tham chiếu", BLUE)]
    if c.noise != "Không":
        rows.append((z[i], r.fs, "Thêm nhiễu", "#B4533C"))
    rows.append((y[i], fs, "Sau xử lý", TEAL))
    parts = [x[round(t * f) : round(end * f)] for x, f, _, _ in rows]
    if min(map(len, parts)) < 2:
        raise Problem("Không đủ dữ liệu")
    scale = max(1, max(np.abs(v).max() for v in parts) * 2.1)
    panels = st.container(key="panels")
    for col, (x, f, n, color) in zip(panels.columns(len(rows)), rows):
        with col:
            st.markdown(f"**{n}** · {name} · {t:g}–{end:g} s")
            wave(x[None], f, [name], t, end, n, scale, color)
    stats = []
    powers = []
    for v, (_, f, n, _) in zip(parts, rows):
        rms, pp, p = measurements(v, f)
        powers.append(p)
        stats.append(
            {
                "Tín hiệu": n,
                "RMS (µV)": fmt(rms),
                "Đỉnh–đỉnh (µV)": fmt(pp),
                "49–51 Hz (µV²)": fmt(p),
            }
        )
    st.dataframe(stats, hide_index=True)
    pre, post = powers[-2:]
    loss = 10 * np.log10(pre / post) if min(pre, post) > 0 else np.nan
    if s.get("epoch_key") != (r.token, c):
        if isinstance(c, GroupDSP):
            _, keep = windows(y)
            s.epoch_flags = [(2 * i, ok) for i, ok in enumerate(keep)]
        else:
            s.epoch_flags = [(i, ok) for i, _, ok in epochs(y, fs, c.limit)]
        s.epoch_key = (r.token, c)
    bad = s.epoch_flags
    pct = f"{sum(not ok for i,ok in bad)/len(bad):.1%}" if bad else "Không đủ dữ liệu"
    st.write(
        f"Suy hao 49–51 Hz · 10 log₁₀(trước/sau) = {fmt(loss)} dB　 ·　 Epoch loại {sum(not ok for i,ok in bad)}/{len(bad)} · {pct}"
    )
    with st.expander("Chi tiết epoch · 4 s, bước 2 s"):
        if isinstance(c, GroupDSP):
            st.caption(
                "Theo mã nhóm, nếu quá ít khung trong ngưỡng, giữ tối đa N khung có biên độ thấp nhất với N = max(10, ⌊75% tổng số khung⌋)."
            )
        st.dataframe(
            [
                {"Bắt đầu (s)": i, "Trạng thái": "Giữ" if ok else "Loại · đỉnh–đỉnh"}
                for i, ok in bad
            ]
        )
    if c.noise != "Không":
        st.caption(
            "So với tham chiếu gốc cùng lưới mẫu, không giả định EEG sạch tuyệt đối."
        )
        ref = resample(r.x[i], r.fs, fs)
        sl = slice(round(t * fs), round(end * fs))
        for n, v in [("Thêm nhiễu", resample(z[i], r.fs, fs)), ("Sau xử lý", y[i])]:
            rm, co, sn = errors(ref[sl], v[sl])
            st.write(f"{n} · RMSE {fmt(rm)} µV · r {fmt(co)} · SNR {fmt(sn)} dB")
    st.subheader(f"Welch PSD · {name} · {t:g}–{end:g} s")
    psd([(v, *row[1:]) for v, row in zip(parts, rows)], "dpsd")
    if sos is not None:
        st.subheader("Đáp ứng bộ lọc · toàn dải đầu vào")
        f, h = signal.freqz_sos(sos, worN=4096, fs=r.fs)
        for title, u, v in [
            ("Biên độ (dB)", db(abs(h) ** 2), db(abs(h) ** 4)),
            ("Pha (rad)", np.unwrap(np.angle(h)), np.zeros_like(f)),
        ]:
            fig = go.Figure()
            for arr, n, col in [(u, "Một lượt", BLUE), (v, "Hai chiều", TEAL)]:
                fig.add_scatter(x=f, y=arr, name=n, line_color=col)
            plot(fig, "Hz", title, key=title)


def heat(data, t, key, limits=None, offset=0, end=None):
    f, ts, v = data
    m = f <= 55
    lo, hi = limits or (-35, 25)
    v = v[m]
    k = -(-v.shape[1] // COLUMNS)
    if k > 1:
        # More columns than the chart can show. Average the power, as Welch does.
        edges = np.arange(0, v.shape[1], k)
        n = np.diff(np.r_[edges, v.shape[1]])
        v = db(np.add.reduceat(10 ** (v / 10), edges, axis=1) / n)
        ts = np.add.reduceat(ts, edges) / n
    fig = go.Figure(
        go.Heatmap(
            x=ts + offset,
            y=f[m],
            z=v.astype(np.float32),
            colorscale="Viridis",
            zmin=lo,
            zmax=hi,
            colorbar=dict(title="dB", thickness=12),
        )
    )
    if t is not None:
        fig.add_vrect(
            x0=t,
            x1=min(t + 4, end),
            line_width=2,
            line_color="white",
            fillcolor="white",
            opacity=0.35,
        )
        fig.add_vline(x=t, line_color="white")
    if end is not None:
        fig.update_xaxes(range=[offset, end])
    plot(fig, "Thời gian (s)", "Hz", 300, key)
    st.caption(
        "STFT · dB re 1 µV²/Hz · Delta / Theta / Alpha / Beta / Gamma · mốc 0,5 / 4 / 8 / 13 / 30 / 45 Hz"
        + (f" · mỗi cột là công suất trung bình của {k} cửa sổ" if k > 1 else "")
    )


def maps(r, values, limits=None, labels=None, unit=None):
    preload().ready("maps")
    from topography import render

    key = (
        r.token,
        np.asarray(values).tobytes(),
        tuple(limits or []),
        tuple(labels or []),
        unit,
    )
    try:
        if key not in s.images:
            if len(s.images) >= 4:
                s.images.pop(next(iter(s.images)))
            s.images[key] = render(r, values, limits, labels, unit)
        encoded = s.images[key]
    except Problem as e:
        return st.info(str(e))
    st.html(
        f'<img alt="Topomap" style="width:100%" src="data:image/png;base64,{encoded}">'
    )


def seek(t):
    s.time = t
    s.playing = False
    s.w_seek = t
    s.w_jump = t


def play():
    s.playing = not s.playing
    s.clock = time.monotonic()


def player(r):
    c = current(r)
    _, y, fs, _ = result(r, c)
    if round(fs) < 2 or y.shape[1] < 2:
        raise Problem("Không đủ dữ liệu cho phổ.")
    st.caption("Phát lại · " + sequence(c))
    a, b, d = st.columns([1, 1, 1])
    name = a.selectbox("Kênh phổ", ["Trung bình"] + r.names, key="w_spec")
    sec = b.selectbox("Cửa sổ Hann (s)", [1, 2, 4], 1)
    overlap = d.selectbox("Chồng lấp (%)", [25, 50, 75], 1)
    i = 0 if name == "Trung bình" else r.names.index(name)
    trace = y[i]
    last = max(0.0, float(np.floor(r.sec - 4)))
    s.time = min(last, max(0.0, s.time))
    controls = st.container(key="transport")
    a, b, d, e, g = controls.columns(
        [1.25, 1, 1, 1.3, 1.35], vertical_alignment="bottom"
    )

    def restart_clock():
        s.clock = time.monotonic()

    step = g.selectbox(
        "Bước (s)", [1, 2, 4, 8], 1, on_change=restart_clock, key="w_step"
    )
    speed = e.selectbox(
        "Tốc độ",
        [0.5, 1.0, 2.0, 5.0],
        1,
        format_func=lambda v: f"{v:g}×",
        on_change=restart_clock,
        key="w_speed",
    )

    def toggle():
        if not s.playing and s.time >= last:
            seek(0.0)
        play()

    a.button(
        "Tạm dừng" if s.playing else "Phát",
        type="primary",
        on_click=toggle,
        disabled=last == 0,
        width="stretch",
    )
    b.button(
        f"−{step} s", width="stretch", on_click=lambda: seek(max(0.0, s.time - step))
    )
    d.button(
        f"+{step} s", width="stretch", on_click=lambda: seek(min(last, s.time + step))
    )
    if not last:
        st.caption("Chỉ có một khung xem. Cần ít nhất 5 giây để phát theo bước 1 giây.")
    key = (r.token, c, i, sec, overlap)
    if s.get("spec_key") != key:
        s.spec_data = stft(trace, fs, sec, overlap / 100)
        s.spec_key = key
    spec = s.spec_data

    @st.fragment(run_every=step / speed if s.playing else None)
    def frame():
        if s.playing:
            steps = int((time.monotonic() - s.clock + 0.04) * speed / step)
            if steps:
                s.clock += step * steps / speed
                s.time = min(last, s.time + step * steps)
                if s.time == last:
                    seek(last)
                    st.rerun()
        t = s.time
        if last:
            if s.pop("seek_requested", False):
                st.rerun()
            s.w_seek = s.w_jump = t

            def move(value_key):
                seek(float(int(s[value_key])))
                s.seek_requested = True

            bar, jump = st.columns([3, 1])
            bar.slider(
                "Timeline (s)",
                0.0,
                last,
                step=float(step) if last % step == 0 and t % step == 0 else 1.0,
                key="w_seek",
                on_change=move,
                args=("w_seek",),
            )
            jump.number_input(
                "Tua (s)",
                0.0,
                last,
                step=1.0,
                key="w_jump",
                on_change=move,
                args=("w_jump",),
            )
        end = min(t + 4, r.sec)
        v, f, p, bands, rel, ratio = analyze_frame(y, fs, t, end)
        st.markdown(
            f"**{t:g}–{end:g} s**　 ·　 Welch Δf {fs/min(round(fs*2),v.shape[1]):.2f} Hz　 ·　 STFT Δf {spec[0][1]:.2f} Hz trên {r.sec:g} s"
        )
        a, b = st.columns(2)
        with a:
            st.markdown("**EEG và STFT · " + r.names[i] + "**")
            wave(y[i : i + 1], fs, [r.names[i]], t, end, "player")
        with b:
            st.markdown("**Welch PSD · " + name + "**")
            psd(
                [(p0, fs, name, TEAL) for p0 in [v if name == "Trung bình" else v[i]]],
                "pps",
            )
        for model, out in s.results.items():
            if (
                "rows" in out
                and out["config"] == c
                and t % 2 == 0
                and int(t // 2) < len(out["rows"])
            ):
                w = out["rows"][int(t // 2)]
                text = (
                    "Loại · không dự đoán"
                    if w is None
                    else (
                        w
                        if isinstance(w, str)
                        else " · ".join(
                            f"{label} {value:.1%}"
                            for label, value in zip(["AD", "FTD", "CN"], w)
                        )
                    )
                )
                st.caption(model + " · AI chuẩn · " + text)
        if any("rows" in out and out["config"] != c for out in s.results.values()):
            st.caption(
                "Để xem điểm cùng đầu vào, chọn Dùng cấu hình AI tại Phân loại AI."
            )
        heat(spec, t, "stft", end=r.sec)
        st.subheader(f"Công suất trên da đầu · {t:g}–{end:g} s")
        bm, rm, ratio_m = power(f, p.mean(0) if name == "Trung bình" else p[i])
        st.dataframe(
            [
                dict(zip(["Dải"] + BANDS, [label] + [fmt(w) for w in row]))
                for label, row in [("µV²", bm), ("%", rm)]
            ],
            hide_index=True,
        )
        st.caption("Theta/Alpha · " + fmt(ratio_m) + "　 ·　 Tỷ lệ theo tổng 0,5–45 Hz")
        maps(r, [*bands, ratio])

    frame()


def compare(r, files):
    a, b = st.columns(2)
    if r.source == "Mô phỏng":
        seed = b.number_input("B · seed mô phỏng", 0, 999999, 73, key="w_other")
        if not s.other or s.other.uid != str(seed):
            s.other = simulate(seed)
    else:
        choices = [k for k in files if k[1] == r.source and k[0] != r.uid]
        if not choices:
            return st.info("Cần thêm một đối tượng cùng nguồn trong EEG_DATA.")
        choice = b.selectbox("Đối tượng B", choices, format_func=lambda k: k[0])
        path = (
            b.selectbox(
                "Bản ghi B", files[choice], format_func=lambda v: v.name, key="w_bfile"
            )
            if len(files[choice]) > 1
            else files[choice][0]
        )
        if not s.other or s.get("comparison_file") != path:
            s.other = None
            with st.spinner("Đang đọc bản ghi B…"):
                s.other = read_set(path, *choice[::-1])
            s.comparison_file = path
    pair = [r, s.other]
    common = [n for n in r.names if n in s.other.names]
    if not common:
        return st.warning("Không có kênh chung.")
    name = a.selectbox("Kênh chung", common)
    end = min(u.sec for u in pair)
    t = st.number_input("Từ giây", 0.0, max(0.0, end - 10), key="w_cmp")
    stop = min(end, t + 10)
    c = current(r)
    st.caption(f"Giới hạn theo bản ngắn hơn · {t:g}–{stop:g} s · " + sequence(c))
    rows = []
    for u in pair:
        _, x, fs, _ = result(u, c)
        v = x[:, round(t * fs) : round(stop * fs)]
        if v.shape[1] < 2:
            raise Problem("Không đủ dữ liệu")
        j = u.names.index(name)
        bands, _, ratio = power(*spectrum(v, fs))
        rows.append((v[j], fs, np.array([bands[2], bands[1], ratio]), j))
    scale = max(1, max(abs(row[0]).max() for row in rows) * 2.1)
    limits = shared_limits([row[2] for row in rows])
    for col, u, (v, fs, values, j), lab, color in zip(
        st.container(key="comparison").columns(2), pair, rows, "AB", [TEAL, BLUE]
    ):
        with col:
            st.subheader(
                lab
                + " · "
                + (("Seed " if u.source == "Mô phỏng" else "") + u.uid or "Tải lên")
            )
            st.markdown(
                f"Alpha {fmt(values[0,j])} µV² · Theta {fmt(values[1,j])} µV²　 **θ⁄α {fmt(values[2,j])}**"
            )
            wave(result(u, c)[1][[j]], fs, [name], t, stop, lab, scale, color)
            heat(stft(v, fs, 2, 0.5), None, "heat" + lab, offset=t, end=stop)
            maps(u, values, limits, ["Alpha", "Theta", "Theta/Alpha"])
    psd(
        [(row[0], row[1], lab, col) for row, lab, col in zip(rows, "AB", [TEAL, BLUE])],
        "compare",
    )
