import numpy as np
import pytest
from dataclasses import replace
from scipy.io import savemat
from records import Problem, simulate, read_set, montage
import dsp


def test_single_car():
    with pytest.raises(Problem):
        dsp.process(np.ones((1, 500)), 500, replace(dsp.OFF, car=True))


@pytest.mark.parametrize(
    "change",
    [
        {"amp": -1},
        {"rate": -10},
        {"seed": -1},
        {"onset": -1},
        {"noise": "unknown"},
        {"limit": -1},
        {"q": np.nan},
        {"order": 2.5},
    ],
)
def test_invalid(change):
    with pytest.raises(Problem):
        dsp.process(np.ones((2, 500)), 500, replace(dsp.Config(), **change))


def test_set_contract(tmp_path):
    p = tmp_path / "r.set"
    for fields in [
        dict(nbchan=2.1),
        dict(data=np.ones((2, 10), complex) * 1j),
        dict(units="V"),
        dict(data=np.full((2, 10), np.inf)),
    ]:
        savemat(p, dict(nbchan=2, srate=500, pnts=10, data=np.ones((2, 10))) | fields)
        with pytest.raises(Problem):
            read_set(p)


def test_bounds():
    from plots import display_indices

    x = np.zeros(10103)
    x[-1] = 313
    assert x[display_indices(x)].max() == 313
    from spectral import shared_limits

    np.testing.assert_allclose(shared_limits([[[np.nan, 0]], [[0.3, 1.2]]]), [1.2])


def test_bandpass_reference():
    t = np.arange(60000) / 500
    c = replace(dsp.OFF, low=3, high=40)
    for f in [1, 3, 10, 40, 80]:
        x = np.sin(2 * np.pi * f * t)[None]
        before = x.copy()
        y = dsp.process(x, 500, c)[1]
        gain = abs(
            2 * np.mean(y[0, 2500:-2500] * np.exp(2j * np.pi * f * t[2500:-2500]))
        )
        # Bilinear transform of the analog Butterworth bandpass
        u, a, b = np.tan(np.pi * np.array([f, 3, 40]) / 500)
        target = 1 / (1 + ((u * u - a * b) / (u * (b - a))) ** 8)
        assert abs(gain - target) < 1e-6
        np.testing.assert_array_equal(x, before)


def test_decimation_and_threshold():
    t = np.arange(5000) / 500
    x = np.array([np.sin(2 * np.pi * f * t) for f in (10, 190)])
    y = dsp.resample(x, 500, 250)
    assert y.shape == (2, 2500) and np.max(abs(y[1, 100:-100])) < 0.005
    assert np.allclose(y[0, 100:-100], x[0, 200:-200:2], atol=0.003)
    x[:] = 0
    x[0, 2000] = 150
    assert all(ok for _, _, ok in dsp.epochs(x, 500, 150))
    x[0, 2000] += 1
    assert [i for i, _, ok in dsp.epochs(x, 500, 150) if not ok] == [2, 4]


def test_noise_and_car():
    x = simulate().x
    for mode in ["Gaussian", "Trôi nền", "50 Hz", "Chớp mắt"]:
        z, y, fs, _ = dsp.process(x, 500, replace(dsp.OFF, noise=mode, car=True))
        np.testing.assert_allclose(y, z - np.mean(z, axis=0))
        if mode == "Chớp mắt":
            assert np.argmax((z - x)[0]) == 500
        elif mode != "Gaussian":
            freq = np.fft.rfftfreq(len(z[0]), 1 / fs)
            assert freq[np.argmax(abs(np.fft.rfft((z - x)[0])))] == pytest.approx(
                50 if mode == "50 Hz" else 0.2
            )


def test_spectral_units():
    x = 20 * np.sin(2 * np.pi * 10 * np.arange(1500) / 375)
    f, p = dsp.spectrum(x, 375)
    b, r, q = dsp.power(f, p)
    assert b[2] == pytest.approx(200) and r[2] == pytest.approx(100)
    f, t, v = dsp.stft(x, 375, 2, 0.5)
    np.testing.assert_allclose(t, [1, 2, 3])
    np.testing.assert_allclose((10 ** (v / 10)).sum(axis=0) * 0.5, 200)
    for overlap in [-0.5, 1, 1.5]:
        with pytest.raises(Problem):
            dsp.stft(x, 375, 2, overlap)


def test_electrodes():
    r = simulate()
    reversed_r = replace(r, x=r.x[::-1], names=r.names[::-1])

    def coords(r):
        return np.array([ch["loc"][:3] for ch in montage(r)["chs"]])

    np.testing.assert_allclose(coords(r), coords(reversed_r)[::-1])
    assert coords(r)[0, 0] < 0 < coords(r)[1, 0]


def test_player_controls():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("scripts/app.py", default_timeout=30).run()
    app.button(key="nav2").click().run()
    app.selectbox(key="w_step").select(4).run()
    next(b for b in app.button if b.label == "+4 s").click().run()
    assert app.session_state.time == 4 and not app.exception
    app.number_input(key="w_jump").set_value(17.0).run()
    assert app.session_state.time == 17
    next(b for b in app.button if b.label == "Phát").click().run()
    app.button(key="nav0").click().run()
    assert not app.session_state.playing
    app.number_input[0].set_value(72)
    next(b for b in app.button if b.label == "Tạo tín hiệu").click().run()
    assert (
        not app.exception
        and app.session_state.time == 0
        and not app.session_state.cache
    )
    assert not app.session_state.images and app.session_state.spec_key is None


def test_tiny_record():
    from streamlit.testing.v1 import AppTest

    a = AppTest.from_file("scripts/app.py", default_timeout=30).run()
    a.session_state.rec = replace(
        simulate(), x=np.ones((1, 3)), names=["X"], source="Raw", uid=""
    )
    for i in (0, 1, 2, 4):
        a.button(key="nav" + str(i)).click().run()
        assert not a.exception
