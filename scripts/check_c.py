from browser import *

start()
for i, word in [(3, "Không phân loại bệnh"), (5, "Thí nghiệm DSP")]:
    nav(i)
    p.get_by_text(word).first.wait_for()
    wait(750)
    snap("C" + str(i))
    if i == 5:
        assert "88/88" in p.locator("body").inner_text()
    if i == 3:
        assert p.get_by_role("button", name="Chạy phân loại").first.is_disabled()
    print(i, "OK")
