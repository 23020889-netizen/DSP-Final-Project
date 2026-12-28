from collections import OrderedDict
from threading import Lock
import io, base64
import numpy as np
from records import montage, simulate, Problem
from spectral import BANDS
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

BOARDS, LOCK = OrderedDict(), Lock()


def interpolate(ax, v, info, vmax, sensors=True):
    import mne

    try:
        return mne.viz.plot_topomap(
            v,
            info,
            axes=ax,
            show=False,
            cmap="viridis",
            vlim=(0, vmax),
            contours=0,
            sensors=sensors,
        )[0]
    except (ValueError, RuntimeError):
        raise Problem("Không nội suy được các vị trí điện cực.")


def draw(info, values, peaks, names, unit):
    cols = 3 if len(names) == 6 else len(names)
    fig = Figure(
        figsize=(cols * 3.8, 3.3 * (len(names) // cols)), layout="constrained", dpi=105
    )
    canvas = FigureCanvasAgg(fig)
    maps = []
    for j, (name, v) in enumerate(zip(names, values)):
        ax = fig.add_subplot(len(names) // cols, cols, j + 1)
        ax.set_title(name, color="#17212B", fontsize=15)
        if not np.all(np.isfinite(v)):
            ax.text(0.5, 0.5, "Không xác định", ha="center")
            ax.axis("off")
            continue
        im = interpolate(ax, v, info, peaks[j])
        bar = fig.colorbar(im, ax=ax, shrink=0.7)
        bar.ax.set_title(unit or ("µV²" if "/" not in name else "Tỷ số"))
        maps.append((im, bar.ax.yaxis))
    canvas.draw()
    return canvas, maps


class Board:
    """
    A drawn figure that is reused for the next values. Laying out and drawing everything takes about
    0.4 s, but between two frames only the colours and the numbers on the colour bars change.

    `digits` is the longest number the layout leaves room for, so maps keep their place while playing.
    """

    def __init__(self, info, names, unit, digits):
        values = np.random.default_rng(0).random((len(names), len(info["ch_names"])))
        peak = 2 * 10.0 ** (3 - digits)  # labelled 0.00 for 4 digits, 0.000 for 5, ...
        self.digits = digits
        self.canvas, maps = draw(info, values, [peak] * len(names), names, unit)
        self.canvas.figure.set_layout_engine("none")
        self.maps = [
            (im, sorted([*im.axes.lines, *im.axes.collections], key=order), numbers)
            for im, numbers in maps
        ]
        moving = [a for im, head, numbers in self.maps for a in (im, *head, numbers)]
        for artist in moving:
            artist.set_visible(False)
        self.canvas.draw()
        self.background = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        for artist in moving:
            artist.set_visible(True)
        self.scratch = Figure().add_subplot()

    def update(self, info, values, peaks):
        """Return the longest number needed. The picture is complete only if it fits."""
        for (im, _, _), v, peak in zip(self.maps, values, peaks):
            new = interpolate(self.scratch, v, info, peak, sensors=False)
            im.set_data(new.get_array())
            im.set_clim(0, peak)
            ax = self.scratch
            for artist in [*ax.images, *ax.lines, *ax.patches, *ax.collections]:
                artist.remove()
        longest = max(
            len(label.get_text())
            for *_, numbers in self.maps
            for label in numbers.get_ticklabels()
        )
        if any(bar.get_major_formatter().get_offset() for *_, bar in self.maps):
            longest = np.inf  # a multiplier such as 1e-10 moves the unit above it
        if longest <= self.digits:
            self.canvas.restore_region(self.background)
            for im, head, numbers in self.maps:
                for artist in (im, *head):
                    im.axes.draw_artist(artist)
                numbers.axes.draw_artist(numbers)
        return longest


def order(artist):
    return artist.get_zorder()


def board(info, names, unit, digits):
    key = (frozenset(info["ch_names"]), tuple(names), unit, digits)
    if key not in BOARDS:
        BOARDS[key] = Board(info, names, unit, digits)
        if len(BOARDS) > 6:
            BOARDS.popitem(last=False)
    BOARDS.move_to_end(key)
    return BOARDS[key]


def prepare():
    """Build the figure of the Topomap page ahead of time, for the 19 standard electrodes."""
    with LOCK:
        board(montage(simulate()), BANDS + ["Theta/Alpha"], None, 4)


def png(canvas):
    from PIL import Image

    buf = io.BytesIO()
    picture = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert("RGB")
    picture.save(buf, format="png", compress_level=3)
    return base64.b64encode(buf.getvalue()).decode()


def render(r, values, limits=None, labels=None, unit=None):
    names = labels or BANDS + ["Theta/Alpha"]
    if np.shape(values) != (len(names), len(r.names)):
        raise Problem("Sai số kênh hoặc băng tần Topomap.")
    info = montage(r)
    if info is None:
        raise Problem("Thiếu tọa độ điện cực phù hợp để vẽ Topomap.")
    top = limits if limits is not None else np.max(values, axis=1)
    peaks = [max(1e-10, v) for v in top]
    if not np.all(np.isfinite(values)):
        return png(draw(info, values, peaks, names, unit)[0])
    with LOCK:  # one figure is shared by every session
        current = board(info, names, unit, 4)
        needed = current.update(info, values, peaks)
        if current.digits < needed < np.inf:
            current = board(info, names, unit, needed)
            needed = current.update(info, values, peaks)
        if needed <= current.digits:
            return png(current.canvas)
    return png(draw(info, values, peaks, names, unit)[0])
