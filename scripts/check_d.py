from browser import *
import os, psutil, io
from scipy.io import savemat
from records import simulate

proc = psutil.Process(int(os.environ["SERVER_PID"]))


def ram():
    return round(proc.memory_info().rss / 2**20)


def changed(i):
    p.get_by_text(
        [
            "Dạng sóng EEG",
            "Đáp ứng bộ lọc · toàn dải đầu vào",
            "Công suất trên da đầu",
            "Không phân loại bệnh",
            "Kênh chung",
            "Thí nghiệm DSP",
        ][i]
    ).first.wait_for()
    if i in (2, 4):
        p.locator("img[alt=Topomap]").nth(1 if i == 4 else 0).wait_for()
    wait(650)


def audit(i, w):
    changed(i)
    assert not p.locator("img[alt=Topomap]").evaluate_all(
        "imgs=>imgs.some(i=>!i.naturalWidth)"
    )
    print(
        w,
        i,
        ram(),
        p.evaluate(
            "()=>Array.from(document.querySelectorAll('section.main,.stMain,.stMainBlockContainer')).map(x=>[x.scrollWidth,x.clientWidth])"
        ),
    )
    assert p.locator(".stMain").first.evaluate("e=>e.scrollWidth<=e.clientWidth+1")
    snap(f"D-{w}-{i+1}")
    for loc in p.locator("img[alt=Topomap]").all()[:1]:
        loc.scroll_into_view_if_needed()
        wait()
        snap(f"D-{w}-{i+1}-maps")
        p.locator(".stMain").evaluate("e=>e.scrollTop=0")


def pick(name, choice):
    p.get_by_text(name, exact=True).first.click()
    p.get_by_role("option", name=choice, exact=True).first.click()


def open_source():
    p.get_by_text("Chọn bản ghi", exact=True).first.click()
    wait()


def loadfile(buf):
    open_source()
    p.get_by_text("Tải lên", exact=True).last.click()
    wait()
    p.locator("input[type=file]").first.set_input_files(
        dict(name="sample.set", mimeType="application/octet-stream", buffer=buf)
    )
    wait(700)
    click("Đọc tệp")
    p.keyboard.press("Escape")
    wait(700)


def demo(seed):
    open_source()
    p.get_by_text("Mô phỏng", exact=True).first.click()
    p.get_by_label("Seed", exact=True).fill(str(seed))
    click("Tạo tín hiệu")
    p.keyboard.press("Escape")
    p.get_by_text(f"Seed {seed}", exact=True).first.wait_for()
    nav(1)
    changed(1)
    p.get_by_text("Bộ lọc & nhiễu", exact=True).first.click()
    pick("Không", "50 Hz")
    t = time.monotonic()
    click("Áp dụng")
    p.keyboard.press("Escape")
    p.get_by_text("Thêm nhiễu · RMSE").first.wait_for()
    print("noise", time.monotonic() - t)
    click("Xóa nhiễu")
    changed(1)
    nav(2)
    changed(2)
    t=time.monotonic()
    click("+2 s")
    p.get_by_text("2–6 s", exact=True).first.wait_for()
    print("Frame change (s, including test wait)",time.monotonic()-t)
    click("Phát")
    p.get_by_text("4–8 s", exact=True).first.wait_for()
    click("Tạm dừng")
    wait(2500)
    assert "4–8 s" in p.locator("body").inner_text()
    slider = p.get_by_role("slider").first
    slider.press("ArrowRight")
    wait(1500)
    p.get_by_text("6–10 s", exact=True).first.wait_for()
    number = p.get_by_label("Tua (s)", exact=True).first
    number.fill("56")
    number.press("Enter")
    p.get_by_text("56–60 s", exact=True).first.wait_for()
    click("−2 s")
    pick("1×", "5×")
    click("Phát")
    p.get_by_text("56–60 s", exact=True).first.wait_for()
    wait(1200)
    assert p.get_by_role("button", name="Phát", exact=True).count()
    for i in (3, 4, 5, 0):
        nav(i)
        changed(i)
    print("demo", seed, "OK", ram())


p.route(
    "**/*",
    lambda route: (
        route.continue_()
        if route.request.url.startswith(("http://127.0.0.1", "data:", "blob:"))
        else route.abort()
    ),
)
t = time.monotonic()
start()
print("cold", time.monotonic() - t)
for w, h in [] if os.getenv("QUICK") else [(1366, 768), (1920, 1080), (900, 820)]:
    p.set_viewport_size(dict(width=w, height=h))
    for i in range(6):
        if i or w != 1366:
            nav(i)
        audit(i, w)
nav(0)
if not os.getenv("UPLOAD_ONLY"):
    demo(43)
if not os.getenv("UPLOAD_ONLY"):
    demo(72)
loadfile(b"broken")
p.get_by_text("Không đọc được .set").first.wait_for()
snap("D-invalid")
x = simulate().x
buf = io.BytesIO()
savemat(buf, dict(data=x, nbchan=19, pnts=x.shape[1], srate=500, trials=1))
loadfile(buf.getvalue())
snap("D-reloaded")
changed(0)
print("upload restored", ram())
