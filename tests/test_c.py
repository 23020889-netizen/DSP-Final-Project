import pytest, numpy as np, pandas as pd
from dataclasses import replace
from records import simulate, Problem
import ai
from streamlit.testing.v1 import AppTest


def manifest():
    return dict(
        name="EEGNet",
        version="v1",
        architecture="EEGNet",
        checkpoint="missing.pt",
        fold="1",
        source="Raw",
        fs=500,
        channels=simulate().names,
        unit="uV",
        classes=ai.LABELS,
        pipeline="sos-car-poly-v1",
        shape=[19, 1000],
        stride=500,
        normalize="none",
        output="probabilities",
        aggregation="mean",
        train=["a"],
        validation=["b"],
        test=["c"],
        dsp=dict(
            notch=50, q=30, low=0.5, high=45, order=4, car=True, rate=250, limit=150
        ),
    )


def test_C1():
    m = manifest()
    with pytest.raises(Problem):
        ai.validate(m)
    for patch in [
        dict(channels=["x"] * 19),
        dict(classes=["AD"] * 3),
        dict(name="LR", features=["x"], scaler=""),
    ]:
        with pytest.raises(Problem):
            ai.validate(m | patch)


def test_C2():
    m = manifest()
    assert ai.split_ok(m, "c")
    for patch in [
        dict(train=["c"]),
        dict(validation=["c"]),
        dict(fold=None),
        dict(train=[]),
    ]:
        assert not ai.split_ok(m | patch, "c")


def test_C3_C8():
    scores = ai.align([[0.1, 0.1, 0.8], [0.2, 0.4, 0.4]], ["CN", "FTD", "AD"])
    label, v = ai.aggregate([*scores, None])
    assert label == "AD"
    np.testing.assert_allclose(v, [0.6, 0.25, 0.15])
    assert ai.aggregate([None, None]) == (None, None)
    assert ai.aggregate(["AD", "FTD", "FTD", None]) == ("FTD", None)
    assert ai.aggregate(["AD", "FTD"]) == (None, None)


def test_C5(monkeypatch):
    m = manifest()
    r = simulate()
    with pytest.raises(Problem):
        ai.infer(m, r)
    monkeypatch.setattr(ai, "checkpoint", lambda m: None)
    inputs = []

    def run(x):
        inputs.append(x)
        return np.tile([0.4, 0.5, 0.1], (len(x), 1))

    monkeypatch.setattr(ai, "adapter", lambda m: run)
    r = replace(r, source="Raw", uid="c")
    out = ai.infer(m, r)
    ai.process(r.x, r.fs, ai.Config(noise="Gaussian", low=3))
    ai.infer(m, replace(r, x=r.x[::-1], names=r.names[::-1]))
    assert out["label"] == "FTD" and inputs[0].shape == (29, 19, 1000)
    np.testing.assert_array_equal(*inputs)


def test_C6():
    a = AppTest.from_file("scripts/app.py", default_timeout=30).run()
    a.session_state.rec = replace(simulate(), uid="secret-person", source="Raw")
    a.session_state.blind = True
    for i in [0, 3, 4, 5]:
        a.button(key="nav" + str(i)).click().run()
        assert not a.exception and "secret-person" not in str(a.get("html"))
        assert not any(b.label == "Mở nhãn thật" for b in a.button)
        assert not a.get("file_uploader")


def test_C7(tmp_path):
    df = pd.DataFrame(
        dict(
            id=["x", "y", "z"],
            model="LR",
            fold="1",
            true=ai.LABELS,
            pred=["AD", "AD", "CN"],
            experiment="E1",
            version="v",
            condition="c",
            source="Raw",
        )
    )
    scores, m, _ = ai.metrics(df)
    assert (
        m.sum() == 3
        and np.isclose(scores["Macro-F1"], (2 / 3 + 0 + 1) / 3)
        and np.isclose(scores["Balanced Accuracy"], 2 / 3)
    )
    assert np.isnan(ai.metrics(df[:2])[0]["Macro-F1"])
    path = tmp_path / "oof.csv"
    pd.concat([df, df]).to_csv(path, index=False)
    with pytest.raises(Problem):
        ai.oof(path)
    df.to_csv(path, index=False)
    (tmp_path / "splits.json").write_text(
        ai.json.dumps(
            [
                dict(
                    model="LR",
                    experiment="E1",
                    version="v",
                    condition="c",
                    fold="1",
                    train=["a"],
                    validation=[],
                    test=["x", "y", "z"],
                )
            ]
        )
    )
    assert len(ai.oof(path)) == 3


def test_C6_reveal(monkeypatch):
    import ai_ui
    from records import Record

    rec = replace(simulate(), uid="secret-person", source="Raw")
    df = pd.DataFrame(
        [
            dict(
                id=rec.uid,
                source="Raw",
                model="RF",
                version="v",
                condition="c",
                experiment="E1",
                true="AD",
                pred="FTD",
                fold="f",
            )
        ]
    )
    monkeypatch.setattr(ai_ui, "resources", lambda: ([], {}, df))
    a = AppTest.from_file("scripts/app.py", default_timeout=30).run()
    a.session_state.rec = rec
    a.session_state.blind = True
    a.button(key="nav3").click().run()
    assert not any(b.label == "Mở nhãn thật" for b in a.button)
    next(b for b in a.button if b.label == "Xem kết quả đã tính trước").click().run()
    assert not a.exception and not a.session_state.revealed
    next(b for b in a.button if b.label == "Mở nhãn thật").click().run()
    assert (
        not a.exception
        and a.session_state.revealed
        and any("Nhãn thật · AD" in e.value for e in a.markdown)
    )
    next(b for b in a.button if b.label == "Thoát Blind Demo").click().run()
    assert (
        not a.exception and not a.session_state.revealed and not a.session_state.results
    )
    a.button(key="nav5").click().run()
    assert not a.exception and a.metric[2].value == "0"


@pytest.mark.skipif(
    not (ai.ROOT / "reference.json").is_file(),
    reason="Thiếu reference.json theo epoch cho adapter manifest",
)
def test_C4():
    from records import read_set, datasets

    refs = ai.json.loads((ai.ROOT / "reference.json").read_text())
    models, _ = ai.catalog()
    assert refs
    for entry in refs:
        m = next(
            m
            for m in models
            if all(m[k] == entry[k] for k in ("name", "fold", "version"))
        )
        uid = entry["id"]
        r = read_set(datasets()[uid, m["source"]][0], m["source"], uid)
        out = ai.infer(m, r)
        assert out["label"] == entry["label"] and len(out["rows"]) == len(entry["rows"])
        for v, w in zip(out["rows"], entry["rows"]):
            if w is None or isinstance(w, str):
                assert v == w
            else:
                np.testing.assert_allclose(v, w, atol=1e-5, rtol=0)
