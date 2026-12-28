"""EDF uploads, on files written here from the EDF specification (no dataset needed)."""

from io import BytesIO

import numpy as np
import pytest

from records import CHANNELS, Problem, simulate, upload


def edf_bytes(x, labels, fs=500, units="uV", kind="", rates=None):
    """Write physical values (n_channels, n_samples) as 1-second EDF records."""
    n, seconds = len(labels), x.shape[1] // fs
    units = [units] * n if isinstance(units, str) else units
    rates = rates or [fs] * n
    peak = float(np.ceil(np.abs(x).max())) or 1.0
    main = [("0", 8), ("X X X X", 80), ("Startdate X X X X", 80), ("01.01.20", 8)]
    main += [
        ("00.00.00", 8),
        (256 * (n + 1), 8),
        (kind, 44),
        (seconds, 8),
        (1, 8),
        (n, 4),
    ]
    columns = [
        (labels, 16),
        ([""] * n, 80),
        (units, 8),
        ([-peak] * n, 8),
        ([peak] * n, 8),
    ]
    columns += [
        ([-32768] * n, 8),
        ([32767] * n, 8),
        ([""] * n, 80),
        (rates, 8),
        ([""] * n, 32),
    ]
    main += [(v, width) for values, width in columns for v in values]
    header = "".join(str(v).ljust(width)[:width] for v, width in main)
    digital = np.round((x + peak) / (2 * peak) * 65535 - 32768).astype("<i2")
    records = [
        digital[i, s * fs : s * fs + rates[i]] for s in range(seconds) for i in range(n)
    ]
    return header.encode("latin-1") + np.concatenate(records).tobytes()


def send(content, name="a.edf", source="Raw", extra=()):
    f = BytesIO(content)
    f.name = name
    return upload([f, *extra], source)


@pytest.fixture(scope="module")
def eeg():
    return simulate().x[:, :5000]


@pytest.mark.parametrize(
    "unit,scale", [("uV", 1), ("µV", 1), ("mV", 1e-3), ("V", 1e-6)]
)
def test_values_order_and_units(eeg, unit, scale):
    # The same stored numbers read as mV or V are 1e3 or 1e6 times larger in µV.
    content = edf_bytes(eeg, CHANNELS, units=unit)
    r = send(content)
    step = 2 * np.ceil(np.abs(eeg).max()) / 65535
    assert r.names == CHANNELS and r.fs == 500 and r.source == "Raw" and not r.note
    np.testing.assert_allclose(r.x * scale, eeg, atol=step)


def test_clinical_labels_and_other_channels(eeg):
    modern = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    labels = [f"EEG {modern.get(n, n).upper()}-REF" for n in CHANNELS]
    x = np.vstack([eeg[:1] * 3, eeg, eeg[:2]])
    r = send(edf_bytes(x, ["ECG I", *labels, "EEG A1-REF", "Fp1-F7"]))
    assert r.names == CHANNELS and not r.missing
    np.testing.assert_allclose(r.x, eeg, atol=0.01)
    assert "EEG T7-REF → T3" in r.note
    assert r.note.endswith("Bỏ qua: ECG I, EEG A1-REF, Fp1-F7")


def test_slower_extra_channel_does_not_change_the_eeg_rate(eeg):
    x = np.vstack([eeg, eeg[:1]])
    r = send(edf_bytes(x, [*CHANNELS, "SpO2"], rates=[500] * 19 + [10]))
    assert r.fs == 500 and r.x.shape == eeg.shape
    np.testing.assert_allclose(r.x, eeg, atol=0.01)


def test_rejected_files(eeg):
    good = edf_bytes(eeg, CHANNELS)
    fdt = BytesIO(b"")
    fdt.name = "a.fdt"
    cases = [
        (b"", {}, "Không đọc được"),
        (good[:700], {}, "Không đọc được"),
        (b"\xffBIOSEMI" + good[8:], {}, "định dạng EDF"),
        (edf_bytes(eeg, CHANNELS, kind="EDF+D"), {}, "liên tục"),
        (edf_bytes(eeg, CHANNELS, units="uv"), {}, "Đơn vị"),
        (edf_bytes(eeg, CHANNELS, units=""), {}, "Đơn vị"),
        (edf_bytes(eeg, CHANNELS, rates=[250] + [500] * 18), {}, "cùng tần số"),
        (edf_bytes(eeg[:2], ["Fp1-REF", "Fp1-A1"]), {}, "cùng một điện cực"),
        (edf_bytes(eeg[:2], ["Fp1-F7", "F7-T3"]), {}, "10–20"),
        (good, dict(extra=[fdt]), "đúng một"),
        (good, dict(name="a.bdf"), "sai loại"),
    ]
    for content, options, message in cases:
        with pytest.raises(Problem, match=message):
            send(content, **options)
