"""Integration smoke test on the public ds004504 sub-010 sample."""

from browser import start, p, nav, click, wait, snap

start()
p.set_default_timeout(60000)


def shown(text):
    print("Checking", text)
    p.get_by_text(text, exact=False).first.wait_for()
    wait()
    print("OK", text)


def capture(label):
    p.locator(".stMain").evaluate("e => e.scrollTo(0,0)")
    for w, h in [(1366, 768), (1920, 1080), (900, 820)]:
        p.set_viewport_size(dict(width=w, height=h))
        wait(750)
        assert p.locator(".stMain").evaluate("e => e.scrollWidth <= e.clientWidth + 1")
        snap(f"149aacf/{label}-{w}")
    p.set_viewport_size(dict(width=1366, height=768))
    wait()


nav(1)
p.get_by_text("DSP nhóm", exact=True).first.click()
wait()
p.get_by_text("FastICA · loại nhiễu mắt", exact=True).click()
wait()
click("Áp dụng DSP nhóm")
p.keyboard.press("Escape")
shown("Thành phần loại")
capture("dsp")
nav(0)
p.get_by_text("Mở EEG thật · sub-010 · Derivatives", exact=True).first.click()
wait()
shown("1281.72 s")
nav(1)
p.get_by_text("DSP nhóm", exact=True).first.click()
wait()
click("Dùng cấu hình AI")
p.keyboard.press("Escape")
shown("Epoch loại 1/639")
nav(3)
click("Chạy phân loại")
shown("638 / 639")
shown("4/4")
shown("Dự đoán · CN")
shown("Điểm từng nhánh HyperBrainNet")
capture("live")
p.locator(".stSelectbox").filter(has_text="Xem chi tiết").locator(
    "[data-baseweb=select]"
).click()
p.get_by_role("option", name="LR", exact=True).click()
shown("638 epoch hợp lệ")
p.locator(".js-plotly-plot").first.wait_for()
click("Xem kết quả đã tính trước")
shown("Dự đoán ngoài mẫu")
shown("Dự đoán · CN")
click("Mở nhãn thật")
shown("Nhãn thật · AD")
p.get_by_text("AD / CN", exact=True).click()
wait()
assert "Nhãn thật ·" not in p.locator("body").inner_text()
click("Chạy phân loại")
shown("638 / 639")
shown("Dự đoán · CN")
nav(5)
shown("88/88")
shown("Ma trận nhầm lẫn")
shown("68.18%")
capture("evaluation")
for label, heading, tag in [
    ("Thí nghiệm DSP", "Raw DSP và Derivatives", "paired"),
    ("5×5 CV và LOSO", "Kiểm định trên 88 người", "protocols"),
    ("Nhị phân", "Phân loại nhị phân", "binary"),
]:
    p.get_by_text(label, exact=True).first.click()
    shown(heading)
    if tag == "paired":
        shown("Chưa có kết quả E1–E3")
    if tag != "binary":
        p.locator(".js-plotly-plot").first.wait_for()
        values = p.locator(".js-plotly-plot").first.evaluate("e=>e.data.map(s=>s.text)")
        assert ("65.91%" if tag == "paired" else "68.86%") in values[0]
        assert ("68.18%" if tag == "paired" else "67.05%") in values[1]
    capture(tag)
p.get_by_text("Blind Demo", exact=True).first.click()
wait()
nav(3)
click("Xem kết quả đã tính trước")
shown("Dự đoán ngoài mẫu")
body = p.locator("body").inner_text()
assert not any(t in body for t in ("sub-010", "Nhãn thật ·", "MMSE"))
click("Mở nhãn thật")
shown("Nhãn thật · AD")
print("Blind demo OK")
