"""Compare values rendered in Chromium with the backend on a fixed fixture."""

from browser import *
from records import simulate
from dsp import process, Config, spectrum, power, integral
import numpy as np


def choose(label, option):
    p.locator(".stSelectbox").filter(has_text=label).first.locator(
        "[data-baseweb=select]"
    ).click()
    if option in ("O1","O2"):
        p.keyboard.type(option)
        p.wait_for_timeout(300)
    p.get_by_role("option", name=option, exact=True).click()
    wait(650)


def enter(label, value):
    field = p.get_by_label(label, exact=True).first
    field.fill(str(value))
    field.press("Enter")
    wait(650)


def shown(text):
    p.get_by_text(text, exact=False).filter(visible=True).first.wait_for()
    print("OK", text)


def plot_series(index=0):
    return (
        p.locator(".js-plotly-plot")
        .nth(index)
        .evaluate("""e=>e.calcdata.map(trace=>[trace.length,trace[0].x,trace[0].y])""")
    )


start()
r = simulate()
p.get_by_text("Chọn vùng", exact=True).first.click()
click("Chẩm")
p.keyboard.press("Escape")
choose("Khoảng (s)", "2")
enter("Bắt đầu (s)", 5)
traces = plot_series()
print("O1/O2", traces)
assert len(traces) == 2 and traces[0][0] == 1000 and traces[0][1] == 5
assert np.isclose(traces[0][2], r.x[-2, 2500])
snap("review/channels")
nav(1)
shown("Đáp ứng bộ lọc")
p.get_by_text("Bộ lọc & nhiễu", exact=True).first.click()
q = p.get_by_label("Q", exact=True).first
q.fill("0")
click("Áp dụng")
p.keyboard.press("Escape")
shown("Chưa áp dụng")
snap("review/invalid-q")
click("Đặt lại")
p.get_by_text("Bộ lọc & nhiễu", exact=True).first.click()
p.get_by_text("Không", exact=True).first.click()
p.get_by_role("option", name="50 Hz", exact=True).click()
p.get_by_label("Q", exact=True).first.fill("25")
p.get_by_label("Biên độ (µV)", exact=True).first.fill("18")
click("Áp dụng")
p.keyboard.press("Escape")
shown("Q=25")
choose("Kênh EEG", "O1")
enter("Từ giây", 6)
shown("O1 · 6–11 s")
z, y, fs, _ = process(r.x, r.fs, Config(q=25, noise="50 Hz", amp=18))
a, b = z[-2, 3000:5500], y[-2, 1500:2750]
loss = 10 * np.log10(
    integral(*spectrum(a, 500), 49, 51) / integral(*spectrum(b, 250), 49, 51)
)
shown(f"= {loss:.3g} dB")
traces = plot_series(2)
assert np.isclose(traces[0][2], b[0])
snap("review/noise")
click("Xóa nhiễu")
assert "Thêm nhiễu · RMSE" not in p.locator("body").inner_text()
click("Đặt lại")
shown("Q=30")
nav(2)
shown("Công suất trên da đầu")
choose("Kênh phổ", "O1")
choose("Cửa sổ Hann", "4")
choose("Chồng lấp", "75")
choose("Bước (s)", "4")
click("+4 s")
shown("4–8 s")
enter("Tua (s)", 17)
shown("17–21 s")
shown("STFT Δf 0.25 Hz")
_, y, fs, _ = process(r.x, r.fs, Config())
ratio = power(*spectrum(y[-2, 4250:5250], 250))[2]
shown(f"Theta/Alpha · {ratio:.3g}")
assert np.isclose(plot_series()[0][2], y[-2, 4250])
assert p.locator(".js-plotly-plot").nth(2).evaluate("e=>e.layout.shapes[0].x0") == 17
snap("review/synced")
click("Phát")
choose("Tốc độ", "2×")
nav(0)
p.get_by_text("Chọn bản ghi", exact=True).first.click()
p.get_by_label("Seed", exact=True).first.fill("101")
click("Tạo tín hiệu")
p.keyboard.press("Escape")
shown("Seed 101")
nav(2)
shown("0–4 s")
assert p.get_by_role("button", name="Phát", exact=True).count()
nav(4)
shown("Kênh chung")
choose("Kênh chung", "O2")
enter("B · seed mô phỏng", 29)
enter("Từ giây", 10)
shown("10–20 s")
for seed in [101, 29]:
    y = process(simulate(seed).x, 500, Config())[1]
    vals = power(*spectrum(y[-1, 2500:5000], 250))
    shown(f"Alpha {vals[0][2]:.3g} µV² · Theta {vals[0][1]:.3g} µV²")
snap("review/compare")
print("All browser/backend comparisons passed")
