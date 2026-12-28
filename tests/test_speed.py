"""Shortcuts that make the app faster must not change what it shows."""

import base64
import io
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

import research as group
import topography
from records import montage, simulate
from spectral import BANDS

NAMES = BANDS + ["Theta/Alpha"]


def pixels(encoded):
    picture = Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
    return np.asarray(picture).astype(int)


def values(peak, seed=0):
    v = np.random.default_rng(seed).random((6, 19))
    return v / v.max(axis=1, keepdims=True) * peak


def full(r, v, layout):
    """Draw everything again, in the layout of the reused figure."""
    canvas, maps = topography.draw(montage(r), v, [layout] * 6, NAMES, None)
    canvas.figure.set_layout_engine("none")
    for (im, _), row in zip(maps, v):
        im.set_clim(0, row.max())
    canvas.draw()
    return pixels(topography.png(canvas))


@pytest.mark.parametrize("peak, layout", [(60.0, 0.2), (0.7, 0.2), (0.012, 0.02)])
def test_reused_topomap_equals_a_full_drawing(peak, layout):
    r = simulate()
    topography.render(r, values(300.0, seed=1))  # another frame first
    v = values(peak)
    np.testing.assert_array_equal(pixels(topography.render(r, v)), full(r, v, layout))


def test_channel_order_does_not_change_the_map():
    r, v = simulate(), values(9.0)
    turned = replace(r, x=r.x[::-1], names=r.names[::-1])
    a, b = pixels(topography.render(r, v)), pixels(
        topography.render(turned, v[:, ::-1])
    )
    assert np.abs(a - b).max() <= 2  # rounding inside the interpolation


def test_topomap_with_a_multiplier_or_missing_band_is_drawn_in_full():
    r = simulate()
    for v in (values(1e-9), np.where(np.arange(6)[:, None] == 2, np.nan, values(5.0))):
        peaks = [max(1e-10, p) for p in v.max(axis=1)]
        canvas, _ = topography.draw(montage(r), v, peaks, NAMES, None)
        np.testing.assert_array_equal(
            pixels(topography.render(r, v)), pixels(topography.png(canvas))
        )


def test_features_are_extracted_once_per_record(monkeypatch):
    r = replace(simulate(), source="Derivatives", uid="x")
    protocol = ({"x": 29}, {"x": 0}, {"x": 0})
    calls = []
    for name in ("inputs", "extract_subject_features"):
        original = getattr(group, name)
        monkeypatch.setattr(
            group,
            name,
            lambda *a, _f=original, _n=name: calls.append(_n) or _f(*a),
        )
    models = [group.HBN, *group.BASELINES]
    first, errors = group.infer_group(r, models, protocol)
    assert not errors and calls == ["inputs", "extract_subject_features"]
    again, errors = group.infer_group(r, models, protocol)
    assert not errors and len(calls) == 2
    assert not first["LR"]["reused"] and again["LR"]["reused"]
    for name in models:
        np.testing.assert_array_equal(first[name]["scores"], again[name]["scores"])
    fresh, _ = group.infer_group(replace(r), models, protocol)
    assert len(calls) == 4
    np.testing.assert_array_equal(
        fresh[group.HBN]["scores"], first[group.HBN]["scores"]
    )


def test_baselines_first_then_hyperbrainnet():
    r = replace(simulate(), source="Derivatives", uid="x")
    protocol = ({"x": 29}, {"x": 0}, {"x": 0})
    group.infer_group(r, ["LR"], protocol)
    late, errors = group.infer_group(r, [group.HBN], protocol)
    direct, _ = group.infer_group(replace(r), [group.HBN], protocol)
    assert not errors
    np.testing.assert_array_equal(
        late[group.HBN]["scores"], direct[group.HBN]["scores"]
    )


def test_long_stft_keeps_average_power(monkeypatch):
    import analysis_ui

    shown = []
    monkeypatch.setattr(analysis_ui, "plot", lambda fig, *a: shown.append(fig.data[0]))
    f, t = np.arange(0, 60, 0.5), np.arange(1500) + 1.0
    power = np.random.default_rng(0).random((len(f), len(t))) + 0.1
    analysis_ui.heat((f, t, 10 * np.log10(power)), None, "k")
    chart, kept = shown[0], f <= 55
    assert chart.z.shape == (kept.sum(), 500)
    np.testing.assert_allclose(
        10 ** (np.asarray(chart.z, float) / 10),
        power[kept].reshape(kept.sum(), 500, 3).mean(2),
        rtol=1e-5,
    )
    np.testing.assert_allclose(chart.x, t.reshape(500, 3).mean(1))
    analysis_ui.heat((f, t[:600], 10 * np.log10(power[:, :600])), None, "k")
    assert shown[1].z.shape[1] == 600
