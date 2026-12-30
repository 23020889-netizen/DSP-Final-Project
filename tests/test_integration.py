from types import SimpleNamespace
import sys, json
import numpy as np
import pandas as pd
import pytest
from dataclasses import replace
from streamlit.testing.v1 import AppTest
import ai, preview
from bridge import team_config, team_process
from records import simulate, Problem
from test_c import manifest


def test_team_input_and_bad_outputs(monkeypatch):
    r = replace(simulate(), source="Raw", uid="c")
    cfg = team_config(
        manifest()
        | dict(
            channels=r.names[::-1], dsp=dict(rate=250, limit=150, params={"version": 1})
        )
    )
    wrong = {}

    def preprocess(x, fs, names, params):
        assert names == r.names[::-1] and fs == 500 and params == {"version": 1}
        y = x[:, ::2]
        return dict(data=y, fs=250, unit="uV", channels=names, start_s=0) | wrong

    monkeypatch.setitem(
        sys.modules, "team_bridge", SimpleNamespace(preprocess=preprocess)
    )
    np.testing.assert_equal(team_process(r, cfg)[1], r.x[:, ::2])
    for wrong in [
        dict(unit="V"),
        dict(fs=500),
        dict(start_s=1),
        dict(data=np.zeros((2, 3))),
        dict(channels=r.names),
    ]:
        with pytest.raises(Problem):
            team_process(r, cfg)


@pytest.mark.parametrize("name", ["LR", "RF", "SVM"])
def test_baseline_batch(monkeypatch, name):
    import joblib

    r = simulate()
    r = replace(r, source="Raw", uid="c", x=np.tile(r.x, 3))
    calls = []

    def extract(x, fs):
        calls.append(len(x))
        assert fs == 250 and x.dtype == np.float32 and x.shape[1:] == (19, 1000)
        return pd.DataFrame({"a": x.mean((1, 2))})

    monkeypatch.setitem(
        sys.modules, "project_features", SimpleNamespace(extract=extract)
    )
    m = manifest() | dict(
        name=name, features=["a"], scaler="pipeline", classes=["CN", "AD", "FTD"]
    )
    if name == "SVM":
        m.update(output="decision", aggregation="majority")
    model = SimpleNamespace(
        classes_=m["classes"],
        named_steps={"scaler": object()},
        predict_proba=lambda df: np.tile([0.2, 0.7, 0.1], (len(df), 1)),
        predict=lambda df: np.array(["FTD"] * len(df)),
    )
    monkeypatch.setattr(ai, "checkpoint", lambda m: None)
    monkeypatch.setattr(joblib, "load", lambda p: model)
    out = ai.infer(m, r)
    assert calls == [32, 32, 25] and len(out["rows"]) == 89
    if name == "SVM":
        assert out["label"] == "FTD" and out["scores"] is None
    else:
        np.testing.assert_allclose(out["scores"], [0.7, 0.1, 0.2])
    with pytest.raises(Problem):
        ai.infer(m | dict(features=["b"]), r)


def test_json_csv_equivalence(tmp_path):
    table = preview.dashboard().query("model=='LR'").copy()
    table["source"] = "Raw"
    split = [
        dict(
            model="LR",
            version="Preview",
            condition="minh họa",
            fold=k,
            experiment="Preview",
            test=list(part.id),
            train=["other"],
            validation=[],
        )
        for k, part in table.groupby("fold")
    ]
    (tmp_path / "splits.json").write_text(json.dumps(split))
    csv = tmp_path / "oof.csv"
    js = tmp_path / "oof.json"
    table.to_csv(csv, index=False)
    table.to_json(js, orient="records", double_precision=15)
    pd.testing.assert_frame_equal(ai.oof(csv), ai.oof(js))
    split.append(split[0])
    (tmp_path / "splits.json").write_text(json.dumps(split))
    with pytest.raises(Problem):
        ai.oof(js)


def test_ai_and_evaluation_pages_without_preview():
    a = AppTest.from_file("scripts/app.py", default_timeout=45).run()
    a.button(key="nav3").click().run()
    assert not a.exception and len(a.toggle) == 0 and not a.session_state.results
    a.button(key="nav5").click().run()
    assert not a.exception and len(a.toggle) == 0 and len(a.metric) >= 4
    assert a.metric[0].value == "68.18%"
    # Verify all 6 Word-report evaluation tabs render without error or warning
    tab_radio = a.radio[0]
    for opt in tab_radio.options:
        tab_radio.set_value(opt).run()
        assert not a.exception, f"Tab {opt} failed: {a.exception}"
        assert not a.warning, f"Tab {opt} warned: {[w.value for w in a.warning]}"


def test_real_loader_to_adapter(tmp_path, monkeypatch):
    from records import read_set
    from scipy.io import savemat

    r = simulate()
    p = tmp_path / "embedded.set"
    loc = np.empty(19, dtype=[("labels", "O")])
    loc["labels"] = r.names[::-1]
    savemat(
        p,
        dict(nbchan=19, pnts=30000, srate=500, data=r.x[::-1], chanlocs=loc, trials=1),
    )
    loaded = read_set(p, "Raw", "c")
    m = manifest()
    expected = ai.process(r.x, r.fs, ai.config(m))[1]

    def run(x):
        np.testing.assert_allclose(x[0], expected[:, :1000].astype("float32"))
        return np.tile([0.1, 0.2, 0.7], (len(x), 1))

    monkeypatch.setattr(ai, "adapter", lambda _: run)
    monkeypatch.setattr(ai, "checkpoint", lambda _: None)
    out = ai.infer(m, loaded)
    assert out["label"] == "CN" and len(out["rows"]) == 29


def test_cache_eviction():
    from dsp import cached_process, Config

    cache = {}
    r = simulate()
    x = cached_process(cache, r, Config())
    assert cached_process(cache, r, Config()) is x
    assert not np.array_equal(
        x[1], cached_process(cache, r, Config(noise="Gaussian"))[1]
    )
    cached_process(cache, simulate(2), Config())
    assert len(cache) == 2 and cached_process(cache, r, Config()) is not x


def test_oof_invalid_probabilities(tmp_path):
    data = preview.dashboard().query("model=='LR'").copy()
    data["source"] = "Raw"
    split = [
        dict(
            model="LR",
            version="Preview",
            condition="minh họa",
            fold=k,
            experiment="Preview",
            test=list(part.id),
            train=["other"],
            validation=[],
        )
        for k, part in data.groupby("fold")
    ]
    (tmp_path / "splits.json").write_text(json.dumps(split))
    path = tmp_path / "oof.json"
    data.loc[data.index[0], "AD"] = 1.5
    data.to_json(path, orient="records")
    with pytest.raises(Problem):
        ai.oof(path)
