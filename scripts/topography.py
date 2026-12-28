import io, base64
import numpy as np
from records import montage, Problem
from spectral import BANDS
from matplotlib.figure import Figure


def render(r, values, limits=None, labels=None, unit=None):
    if np.shape(values) != (len(labels or BANDS + ["Theta/Alpha"]), len(r.names)):
        raise Problem("Sai số kênh hoặc băng tần Topomap.")
    import mne

    info = montage(r)
    if info is None:
        raise Problem("Thiếu tọa độ điện cực phù hợp để vẽ Topomap.")
    names = labels or BANDS + ["Theta/Alpha"]
    cols = 3 if len(names) == 6 else len(names)
    fig = Figure(figsize=(cols * 3.8, 3.3 * (len(names) // cols)), layout="constrained")
    for j, (name, v) in enumerate(zip(names, values)):
        ax = fig.add_subplot(len(names) // cols, cols, j + 1)
        ax.set_title(name, color="#17212B", fontsize=15)
        if not np.all(np.isfinite(v)):
            ax.text(0.5, 0.5, "Không xác định", ha="center")
            ax.axis("off")
            continue
        vmax = limits[j] if limits is not None else v.max()
        try:
            im, _ = mne.viz.plot_topomap(
                v,
                info,
                axes=ax,
                show=False,
                cmap="viridis",
                vlim=(0, max(1e-10, vmax)),
                contours=0,
                sensors=True,
            )
        except (ValueError, RuntimeError):
            raise Problem("Không nội suy được các vị trí điện cực.")
        bar = fig.colorbar(im, ax=ax, shrink=0.7)
        bar.ax.set_title(unit or ("µV²" if "/" not in name else "Tỷ số"))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=105)
    encoded = base64.b64encode(buf.getvalue()).decode()
    return encoded
