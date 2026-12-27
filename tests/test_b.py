from dsp import *
from records import simulate
from dataclasses import replace
import pytest

t = np.arange(30000) / 500


def sin(f):
    return np.sin(2 * np.pi * f * t)


def test_B1_B2():
    sl = slice(1000, -1000)
    x = (sin(10) + sin(50))[None, :]
    c = replace(OFF, notch=50)
    z, y, fs, sos = process(x, 500, c)

    def amp(v, f):
        return abs(2 * np.mean(v[0, sl] * np.exp(2j * np.pi * f * t[sl])))

    for f, threshold in [(10, 1), (50, 30)]:
        loss = 20 * np.log10(amp(x, f) / amp(y, f))
        print(f, loss)
        assert loss >= threshold if f == 50 else abs(loss) < threshold
        assert (
            abs(amp(y, f) - abs(signal.freqz_sos(sos, worN=[f], fs=500)[1][0]) ** 2)
            < 0.0001
        )
    assert abs(signal.correlate(y[0, sl], x[0, sl]).argmax() - len(t[sl]) + 1) <= 1


@pytest.mark.parametrize(
    "c", [Config(q=0), Config(low=46), Config(high=250), Config(notch=300), Config()]
)
def test_B3(c):
    with pytest.raises(Problem):
        process(np.ones((1, 4)) if c == Config() else np.ones((1, 500)), 500, c)


def test_B4_B9():
    x = simulate().x
    before = x.copy()
    c = Config(noise="Gaussian")
    z, y, fs, _ = process(x, 500, c)
    assert np.array_equal(z, process(x, 500, c)[0]) and not np.array_equal(
        z, process(x, 500, replace(c, seed=1))[0]
    )
    assert np.array_equal(x, before) and np.array_equal(process(x, 500, OFF)[1], x)
    assert y.shape == (19, 15000) and abs(y.mean(axis=0)).max() < 1e-10


def test_B5():
    for freq, idx in [(6, 1), (10, 2)]:
        f, p = spectrum(sin(freq), 500)
        assert f[p.argmax()] == freq
        b, r, q = power(f, p)
        assert b.argmax() == idx and abs(r.sum() - 100) < 1
    assert np.isnan(power(f, p * 0)[2])
    f, times, v = stft(np.where(t < 30, sin(6), sin(10)), 500, 2, 0.5)
    assert list(f[v[:, [1, -2]].argmax(axis=0)]) == [6, 10]


def test_B6():
    x = np.zeros((1, 15000))
    x[0, 5500] = 200
    e = list(epochs(x, 250, 150))
    assert (
        len(e) == 29
        and e[-1][0] == 56
        and not e[10][2]
        and not list(epochs(x[:, :900], 250, 150))
    )


def test_B8():
    a = simulate()
    b = replace(a, x=2 * a.x[:, :7500])
    stop = min(a.sec, b.sec)
    assert stop == 15
    aa, bb = [power(*spectrum(r.x[:, : int(stop * r.fs)], r.fs))[0] for r in (a, b)]
    np.testing.assert_allclose(bb, 4 * aa)


def test_B_ui():
    from streamlit.testing.v1 import AppTest

    a = AppTest.from_file("scripts/app.py", default_timeout=30).run()
    a.button(key="nav1").click().run()
    a.selectbox[0].select("50 Hz")
    next(b for b in a.button if b.label == "Áp dụng").click().run()
    assert not a.exception and a.session_state.applied.noise == "50 Hz"
    next(b for b in a.button if b.label == "Xóa nhiễu").click().run()
    assert a.session_state.applied.noise == "Không"


def test_B7_seek():
    from streamlit.testing.v1 import AppTest

    a = AppTest.from_file("scripts/app.py", default_timeout=30).run()
    a.button(key="nav2").click().run()
    a.number_input(key="w_jump").set_value(56.0).run()
    assert not a.exception and a.session_state.time == 56
    next(b for b in a.button if b.label == "+2 s").click().run()
    assert a.session_state.time == 56 and not a.session_state.playing
