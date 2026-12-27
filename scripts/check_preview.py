from browser import *


def toggle():
    p.get_by_text("AI Preview", exact=True).first.click()
    wait(850)


def select(label, choice):
    element = p.locator(".stSelectbox").filter(has_text=label).first
    element.locator("[data-baseweb=select]").click()
    p.get_by_role("option", name=choice, exact=True).click()
    wait(850)


def preview(w):
    nav(3)
    toggle()
    p.get_by_text("Preview · EEGNet", exact=True).first.wait_for()
    snap(f"review/AI-{w}")
    select("Model · Preview", "SVM")
    slider = p.get_by_role("slider").first
    for _ in range(8):
        slider.press("ArrowRight")
    p.get_by_text("Epoch bị loại, không có điểm.", exact=False).first.wait_for()
    snap(f"review/rejected-{w}")
    nav(5)
    p.locator(".js-plotly-plot").nth(1).wait_for()
    wait(700)
    assert "9 · 75.0%" in p.locator("body").inner_text()
    charts = p.locator(".js-plotly-plot").evaluate_all(
        "els=>els.map(e=>e.getBoundingClientRect().y)"
    )
    assert abs(charts[0] - charts[1]) < 3
    snap(f"review/dashboard-{w}")
    select("Model · phiên bản", "RF · Preview · minh họa · Preview")
    import ai, preview
    from analysis_ui import fmt

    table = preview.dashboard()
    expected = [fmt(v) for v in ai.metrics(table[table.model == "RF"])[0].values()]
    assert expected == p.locator("[data-testid=stMetricValue]").all_inner_texts()
    print(w, p.locator("[data-testid=stMetricValue]").all_inner_texts())
    toggle()
    p.get_by_text("Thí nghiệm DSP", exact=True).first.wait_for()
    assert p.locator(".js-plotly-plot").count() == 2
    assert "88/88" in p.locator("body").inner_text()
    nav(3)
    p.get_by_text("Không phân loại bệnh",exact=False).first.wait_for()
    assert p.get_by_role("button", name="Chạy phân loại").first.is_disabled()


for w, h in [(1366, 768), (1920, 1080), (900, 820)]:
    start(w, h)
    preview(w)
