import numpy as np, pytest
from scipy.io import savemat
from records import *
from streamlit.testing.v1 import AppTest


def fixture(p, x):
    savemat(
        p,
        dict(
            data=x, srate=500, pnts=100, nbchan=1, trials=1, chanlocs=dict(labels="Oz")
        ),
    )


def test_A1_A5():
    a = AppTest.from_file("scripts/app.py", default_timeout=30).run()
    assert not a.exception and a.session_state.rec.source == "Mô phỏng"
    a.session_state.results = {"old": 1}
    a.number_input[0].set_value(11)
    next(b for b in a.button if b.label == "Tạo tín hiệu").click().run()
    assert (
        not a.exception
        and not a.session_state.results
        and a.session_state.rec.uid == "11"
    )


def test_A3_A6(tmp_path):
    p = tmp_path / "a.set"
    for bad in (b"", b"bad"):
        p.write_bytes(bad)
        with pytest.raises(Problem):
            read_set(p)
    for name in ("../a.fdt", "a.fdt", "C:\\a.fdt"):
        fixture(p, name)
        with pytest.raises(Problem):
            read_set(p)
    x = np.sin(np.pi * np.arange(100) / 50) * 20
    fixture(p, x)
    assert read_set(p).x.max() == 20
    fixture(p, "a.fdt")
    x.astype("<f4").tofile(tmp_path / "a.fdt")
    assert read_set(p).x.max() == 20


def test_A4():
    for names, x in [(["A", "A"], np.ones((2, 3))), (["B"], np.array([[np.nan]]))]:
        with pytest.raises(Problem):
            Record(x, 500, names, "Raw")
    r = Record(np.zeros((1, 30)), 500, ["XX"], "Raw")
    assert r.flat and r.missing and montage(r) is None


@pytest.mark.skipif(not datasets(), reason="Thiếu EEG thật")
def test_A2():
    import mne

    p = next(iter(datasets().values()))[0]
    a = read_set(p)
    b = mne.io.read_raw_eeglab(p, preload=True)
    assert a.names == b.ch_names and a.fs == b.info["sfreq"]
    np.testing.assert_allclose(a.x, b.get_data() * 1e6)


def test_A5_sources_and_sessions(tmp_path):
    import io

    a = AppTest.from_file("scripts/app.py", default_timeout=30).run()
    b = AppTest.from_file("scripts/app.py", default_timeout=30).run()
    a.session_state.revealed = True
    assert not b.session_state.revealed
    r = []
    for mode, scale in [("Raw", 1), ("Derivatives", 2)]:
        p = (
            tmp_path
            / ("derivatives" if scale == 2 else "")
            / "sub-X"
            / "eeg"
            / "sub-X_task-eyes_eeg.set"
        )
        p.parent.mkdir(parents=True)
        fixture(p, np.arange(100) * scale)
        f = io.BytesIO(p.read_bytes())
        f.name = "a.set"
        r.append(upload([f], mode))
    assert (
        len(datasets(tmp_path)) == 2
        and r[0].token != r[1].token
        and r[0].x.max() * 2 == r[1].x.max()
    )


def test_A6_mne_synthetic(tmp_path):
    import mne

    p = tmp_path / "test.set"
    data = simulate().x[:, :1000]
    loc = np.empty(19, dtype=[("labels", "O")])
    loc["labels"] = CHANNELS
    savemat(
        p,
        dict(
            nbchan=19,
            pnts=1000,
            srate=500,
            trials=1,
            data=data,
            chanlocs=loc,
            xmin=0,
            xmax=1.998,
        ),
    )
    a = read_set(p)
    b = mne.io.read_raw_eeglab(p, preload=True, verbose=False)
    assert b.ch_names == a.names
    np.testing.assert_allclose(b.get_data() * 1e6, a.x)
