"""Boundary for trusted local modules. No user-supplied code or module paths."""

from dataclasses import dataclass
from importlib import import_module
import json
import numpy as np
from records import Problem


@dataclass(frozen=True)
class TeamConfig:
    version: str
    params: str
    channels: tuple
    source: str
    fs: float
    rate: float
    limit: float
    noise: str = "Không"


def team_config(m):
    d = m["dsp"]
    if (
        not isinstance(d, dict)
        or not isinstance(d.get("params"), dict)
        or d.get("rate") != 250
        or not isinstance(d.get("limit"), (int, float))
        or not 0 <= d["limit"] < np.inf
    ):
        raise Problem("Thiếu params, rate hoặc limit của pipeline nhóm.")
    return TeamConfig(
        str(m["version"]),
        json.dumps(d["params"], sort_keys=True, allow_nan=False),
        tuple(m["channels"]),
        m["source"],
        m["fs"],
        d["rate"],
        d["limit"],
    )


def team_process(r, c):
    if r.source != c.source or r.fs != c.fs or set(r.names) != set(c.channels):
        raise Problem("Bản ghi không khớp cấu hình nhóm.")
    # Preserve manifest order inside the bridge, display in the original order.
    order = [r.names.index(n) for n in c.channels]
    try:
        result = import_module("team_bridge").preprocess(
            r.x[order], r.fs, list(c.channels), json.loads(c.params)
        )
        y = np.asarray(result["data"])
        if (
            result["unit"] != "uV"
            or tuple(result["channels"]) != c.channels
            or result["fs"] != c.rate
            or result["start_s"] != 0
            or y.shape != (len(order), int(np.ceil(r.sec * c.rate - 1e-9)))
            or y.dtype.kind != "f"
            or not np.isfinite(y).all()
        ):
            raise Problem("Kiểm tra đơn vị, trục, độ dài và kênh của module DSP.")
        return r.x, y[np.argsort(order)], float(c.rate), None
    except Problem:
        raise
    except Exception as e:
        raise Problem(
            "Không thể chạy team_bridge.preprocess. Xem INTEGRATION.md."
        ) from e


def feature_table(x, schema):
    try:
        df = import_module("project_features").extract(x, 250)
        if (
            list(df.columns) != schema
            or len(df) != len(x)
            or not np.isfinite(df.to_numpy()).all()
        ):
            raise Problem("Sai shape, giá trị hoặc thứ tự đặc trưng.")
        return df
    except Problem:
        raise
    except Exception as e:
        raise Problem("Không thể trích đặc trưng bằng project_features.extract.") from e
