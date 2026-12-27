from browser import *

start()
snap("review/home")
for i in range(1, 6):
    nav(i)
    if i in [2, 4]:
        p.locator("img[alt=Topomap]").nth(1 if i == 4 else 0).wait_for()
    wait(750)
    snap("review/ui" + str(i))
    if i == 2:
        click("+2 s")
        click("Phát")
        wait(2400)
        click("Tạm dừng")
        print(p.locator("body").inner_text()[300:800])
