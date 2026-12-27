"""Exercise upload errors and recovery with synthetic EEGLAB MAT/FDT files only."""
import io
import numpy as np
from scipy.io import savemat
from browser import start,p,click,wait,nav,snap

def send(x, linked=False, omit=False, derivative=False):
    p.get_by_text("Chọn bản ghi",exact=True).first.click()
    p.get_by_text("Tải lên",exact=True).last.click()
    wait()
    if derivative:
        p.get_by_text("Derivatives",exact=True).last.click()
        wait()
    stream=io.BytesIO()
    savemat(stream,dict(data="fixture.fdt" if linked else x,nbchan=len(x),
                         pnts=x.shape[1],srate=200,trials=1))
    def payload(name,buf):
        return dict(name=name,buffer=buf,mimeType="application/octet-stream")
    files=[payload("fixture.set",stream.getvalue())]
    if linked and not omit:
        files.append(payload("fixture.fdt",x.T.astype("<f4").tobytes()))
    p.locator("input[type=file]").first.set_input_files(files)
    wait(800)
    click("Đọc tệp")
    p.keyboard.press("Escape")
    wait(800)

start()
for signal,expected in [(np.empty((2,0)),"không rỗng"),(np.full((2,200),np.nan),"NaN/Inf")]:
    send(signal)
    assert expected in p.locator("body").inner_text()
    assert not p.locator(".js-plotly-plot").count()
    print("Rejected",expected)
x=np.random.default_rng(64).normal(size=(2,2000))
send(x,True,True)
assert "Thiếu .fdt" in p.locator("body").inner_text()
print("Missing .fdt rejected")
send(x,True,derivative=True)
assert "Derivatives" in p.locator(".status").inner_text()
nav(1)
p.get_by_text("Đã áp dụng · Giữ nguyên").first.wait_for()
wait()
assert p.locator(".js-plotly-plot").first.evaluate("e=>e.calcdata[0][0].y===document.querySelectorAll('.js-plotly-plot')[1].calcdata[0][0].y")
print("Linked FDT, derivatives, no second filter")
nav(0)
send(x[:,:100])
nav(2)
p.get_by_text("Chỉ có một khung xem",exact=False).first.wait_for()
assert p.get_by_role('button',name='Phát',exact=True).first.is_disabled()
wait()
snap("review/short")
print("0.5 s recording: playback disabled")
for i in [0,1,3,4,5,0]:nav(i)
print("Navigation recovered")
