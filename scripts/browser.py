from playwright.sync_api import sync_playwright
import sys, time

pw = sync_playwright().start()
browser = pw.chromium.launch(args=["--disable-dev-shm-usage"])
p = browser.new_page()
p.set_default_timeout(25000)
p.on(
    "console",
    lambda m: print(m.type, m.text[:140]) if m.type in ("error", "warning") else None,
)
p.on("pageerror", lambda e: print("ERROR", e))


def wait(ms=500):
    p.wait_for_timeout(ms)
    p.locator("[data-testid=stStatusWidget]").first.wait_for(state="hidden")
    assert not p.locator("[data-testid=stException]").count(), p.locator(
        "body"
    ).inner_text()


def click(name):
    p.get_by_role("button", name=name, exact=True).first.click()
    wait()


def snap(label):
    p.screenshot(path=f"evidence/{label}.png")


def nav(i):
    p.locator("section[data-testid=stSidebar] button[kind]").filter(
        has_text=[
            "Tổng quan",
            "Xử lý DSP",
            "Phổ & Topomap",
            "Phân loại AI",
            "So sánh",
            "Đánh giá",
        ][i]
    ).first.click()
    wait()


def start(w=1366, h=768):
    p.set_viewport_size(dict(width=w, height=h))
    p.goto("http://127.0.0.1:" + __import__("os").getenv("PORT", "8501"))
    p.locator(".js-plotly-plot").first.wait_for()
    wait()


if __name__ == "__main__":
    start()
    snap("A")
    print(p.locator("body").inner_text())
    for i in range(1, 6):
        nav(i)
    nav(0)
    p.get_by_text("Chọn bản ghi", exact=True).first.click()
    p.get_by_label("Seed", exact=True).fill("17")
    click("Tạo tín hiệu")
    assert "Seed 17" in p.locator("body").inner_text()
