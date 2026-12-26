"""Shared look and GIF writer for the demos."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
GIFS = ROOT / "docs" / "gifs"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SILICON, OXIDE, FILM, HARDMASK = "#9aa7b5", "#cce3fd", "#f47230", "#4a4a4a"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "axes.titlesize": 10,
    "axes.titlelocation": "left", "axes.grid": True, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": MUTED,
    "ytick.color": MUTED, "lines.linewidth": 2, "legend.frameon": False,
    "figure.facecolor": "white",
})


def figure(title, ncols=2, size=(8.4, 3.9), **kw):
    fig, axes = plt.subplots(1, ncols, figsize=size, **kw)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold")
    return fig, axes


def picture(ax, title=""):
    """Turn an axis into a bare picture frame."""
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title)


def save_gif(fig, update, frames, name, fps=10, hold=12):
    """Render update(i) for each frame, pause on the last one, and write a GIF."""
    GIFS.mkdir(parents=True, exist_ok=True)
    order = list(range(frames)) + [frames - 1] * hold
    path = GIFS / f"{name}.gif"
    animation = FuncAnimation(fig, lambda i: update(i) or [], order, blit=False)
    animation.save(path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.2f} MB)")
